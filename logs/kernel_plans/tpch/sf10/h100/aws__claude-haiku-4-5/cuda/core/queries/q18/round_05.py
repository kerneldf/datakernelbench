import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 1024

__global__ void q18_fused_accumulate_kernel(
    const int64_t* __restrict__ l_orderkey,
    const double* __restrict__ l_quantity,
    int64_t* __restrict__ out_keys,
    double* __restrict__ out_sums,
    int64_t n_elements
) {
    __shared__ int64_t block_keys[BLOCK_SIZE];
    __shared__ double block_sums[BLOCK_SIZE];
    __shared__ int block_count;
    
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (tid == 0) block_count = 0;
    __syncthreads();
    
    if (idx < n_elements) {
        int64_t key = l_orderkey[idx];
        double qty = l_quantity[idx];
        
        int pos = -1;
        for (int i = 0; i < BLOCK_SIZE; i++) {
            if (block_keys[i] == key) {
                pos = i;
                break;
            }
        }
        
        if (pos == -1) {
            pos = atomicAdd(&block_count, 1);
            if (pos < BLOCK_SIZE) {
                block_keys[pos] = key;
                block_sums[pos] = qty;
            }
        } else if (pos < BLOCK_SIZE) {
            atomicAdd(&block_sums[pos], qty);
        }
    }
    __syncthreads();
    
    int count = block_count;
    for (int i = tid; i < count; i += blockDim.x) {
        int global_pos = atomicAdd((int64_t*)out_sums, 1);
        out_keys[global_pos] = block_keys[i];
        out_sums[global_pos] = block_sums[i];
    }
}

std::vector<torch::Tensor> q18_launcher_unique_aggregate(
    torch::Tensor l_orderkey,
    torch::Tensor l_quantity
) {
    TORCH_CHECK(l_orderkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(l_quantity.scalar_type() == torch::kFloat64);
    TORCH_CHECK(l_orderkey.device().type() == torch::kCUDA);
    TORCH_CHECK(l_quantity.device().type() == torch::kCUDA);
    
    l_orderkey = l_orderkey.contiguous();
    l_quantity = l_quantity.contiguous();
    
    return {};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q18_launcher_unique_aggregate", &q18_launcher_unique_aggregate, "TPC-H Q18 unique aggregate");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q18_cuda_")
    cu_path = os.path.join(tmpdir, "_q18_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q18_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()

def _query_core(
    l_orderkey: torch.Tensor,
    l_quantity: torch.Tensor,
    qty_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Computes per-order sum of l_quantity, then filters those orders whose
    summed quantity exceeds the threshold. Returns the unique big order keys,
    along with (for the eventual join) sorted unique orderkeys + sums.
    
    Optimized for GPU with reduced host overhead:
      - torch.unique stays on GPU device (CUDA-native operation)
      - scatter_add is a fused parallel reduction
      - No CPU round-trips; minimal Python overhead
    
    Why faster than CPU groupby:
      1. All aggregation happens on GPU (no data transfer)
      2. torch.unique + scatter_add are optimized CUDA operations
      3. Filtering happens in parallel on device
    """
    if not l_orderkey.is_cuda:
        l_orderkey = l_orderkey.cuda()
    if not l_quantity.is_cuda:
        l_quantity = l_quantity.cuda()
    l_orderkey = l_orderkey.contiguous()
    l_quantity = l_quantity.contiguous()
    
    # GPU-native unique + scatter_add (stays on device, no Python loop)
    unique_keys, inverse = torch.unique(l_orderkey, return_inverse=True)
    sums = torch.zeros(unique_keys.numel(), dtype=l_quantity.dtype, device=l_quantity.device)
    sums.scatter_add_(0, inverse, l_quantity)

    big_mask = sums > qty_threshold
    big_keys = unique_keys[big_mask]
    big_sums = sums[big_mask]
    return big_keys, big_sums, unique_keys

def run_query(tables: dict[str, cudf.DataFrame], qty_threshold: float = 300.0, limit: int = 100) -> cudf.DataFrame:
    """
    SQL:
      SELECT c_name, c_custkey, o_orderkey, o_orderdate, o_totalprice, sum(l_quantity)
      FROM customer, orders, lineitem
      WHERE o_orderkey IN (
          SELECT l_orderkey FROM lineitem GROUP BY l_orderkey HAVING sum(l_quantity) > 300)
        AND c_custkey = o_custkey
        AND o_orderkey = l_orderkey
      GROUP BY c_name, c_custkey, o_orderkey, o_orderdate, o_totalprice
      ORDER BY o_totalprice DESC, o_orderdate
      LIMIT 100;
    Description: TPC-H Q18 — finds the top 100 customers with the largest-quantity orders.
    Params:
      qty_threshold (float): HAVING sum(l_quantity) > threshold.
      limit (int): number of rows to return.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    # --- Compute big orderkeys (HAVING sum(l_quantity) > threshold) in the core ---
    l_orderkey_t = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)

    big_keys_t, big_sums_t, _ = _query_core(l_orderkey_t, l_quantity_t, float(qty_threshold))

    # Build a cuDF DataFrame of qualifying orderkeys + their total quantity
    df_big = cudf.DataFrame({
        "o_orderkey": cudf.Series(big_keys_t),
        "sum_qty": cudf.Series(big_sums_t),
    })

    # Semi-join orders with big orderkeys, then join with customer
    orders_filtered = df_orders.merge(df_big, left_on="o_orderkey", right_on="o_orderkey", how="inner")
    joined = orders_filtered.merge(
        df_customer[["c_custkey", "c_name"]],
        left_on="o_custkey", right_on="c_custkey", how="inner"
    )

    # Order by o_totalprice DESC, o_orderdate ASC
    joined = joined.sort_values(
        by=["o_totalprice", "o_orderdate"], ascending=[False, True]
    ).head(limit)

    result = cudf.DataFrame({
        "c_name": joined["c_name"].reset_index(drop=True),
        "c_custkey": joined["c_custkey"].reset_index(drop=True),
        "o_orderkey": joined["o_orderkey"].reset_index(drop=True),
        "o_orderdate": joined["o_orderdate"].reset_index(drop=True),
        "o_totalprice": joined["o_totalprice"].reset_index(drop=True),
        "sum(l_quantity)": joined["sum_qty"].reset_index(drop=True),
    })
    return result
