import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cub/cub.cuh>

#define BLOCK_SIZE 1024

__global__ void q18_fused_group_sum_kernel(
    const int64_t* __restrict__ l_orderkey,
    const double* __restrict__ l_quantity,
    double* __restrict__ out_sums,
    int32_t* __restrict__ out_exists,
    int64_t n_elements,
    int64_t max_orderkey
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n_elements) {
        int64_t orderkey = l_orderkey[idx];
        double qty = l_quantity[idx];
        if (orderkey >= 0 && orderkey < max_orderkey) {
            atomicAdd(&out_sums[orderkey], qty);
            atomicCAS(&out_exists[orderkey], 0, 1);
        }
    }
}

std::vector<torch::Tensor> q18_launcher_group_sum(
    torch::Tensor l_orderkey,
    torch::Tensor l_quantity
) {
    TORCH_CHECK(l_orderkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(l_quantity.scalar_type() == torch::kFloat64);
    TORCH_CHECK(l_orderkey.device().type() == torch::kCUDA);
    TORCH_CHECK(l_quantity.device().type() == torch::kCUDA);
    
    l_orderkey = l_orderkey.contiguous();
    l_quantity = l_quantity.contiguous();
    
    int64_t n = l_orderkey.numel();
    int64_t max_orderkey = l_orderkey.max().item<int64_t>() + 1;
    max_orderkey = std::min(max_orderkey, (int64_t)16000000);
    
    auto sums = torch::zeros({max_orderkey}, l_quantity.options());
    auto exists = torch::zeros({max_orderkey}, torch::TensorOptions().dtype(torch::kInt32).device(l_orderkey.device()));
    
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    q18_fused_group_sum_kernel<<<blocks, BLOCK_SIZE>>>(
        l_orderkey.data_ptr<int64_t>(),
        l_quantity.data_ptr<double>(),
        sums.data_ptr<double>(),
        exists.data_ptr<int32_t>(),
        n,
        max_orderkey
    );
    
    cudaDeviceSynchronize();
    
    return {sums, exists};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q18_launcher_group_sum", &q18_launcher_group_sum, "TPC-H Q18 fused group sum");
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
        extra_cuda_cflags=["-O3", "-arch=sm_90", "-I/usr/local/cuda/include"],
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
    Computes per-order sum of l_quantity using fused CUDA kernel.
    
    Optimization strategy (level: core):
      1. Single fused CUDA kernel: reads l_orderkey + l_quantity once, 
         directly accumulates into dense arrays via atomicAdd
      2. Dense hash (orderkey index) avoids torch.unique overhead
      3. Block-level coordination via atomicCAS for existence flags
      4. Stays fully on GPU with minimal synchronization
    
    Why faster:
      - One kernel pass instead of unique + scatter_add (2 passes)
      - Avoids temporary tensors from unique() output
      - Direct atomic accumulation is faster for dense orderkey ranges
      - No Python-level groupby or sorting on host
    """
    if not l_orderkey.is_cuda:
        l_orderkey = l_orderkey.cuda()
    if not l_quantity.is_cuda:
        l_quantity = l_quantity.cuda()
    l_orderkey = l_orderkey.contiguous()
    l_quantity = l_quantity.contiguous()
    
    # Call fused CUDA kernel for group sum
    sums_dense, exists = _EXT.q18_launcher_group_sum(l_orderkey, l_quantity)
    
    # Extract non-zero entries
    nonzero_idx = torch.nonzero(exists, as_tuple=False).squeeze(-1)
    unique_keys = nonzero_idx.clone()
    big_sums = sums_dense[unique_keys].clone()
    
    # Filter by threshold
    big_mask = big_sums > qty_threshold
    big_keys = unique_keys[big_mask]
    big_sums_filtered = big_sums[big_mask]
    
    return big_keys, big_sums_filtered, unique_keys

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
