import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>

#define BLOCK_SIZE 1024

__global__ void q18_group_sum_kernel(
    const int64_t* __restrict__ orderkey_ptr,
    const double* __restrict__ quantity_ptr,
    int64_t* __restrict__ out_keys_ptr,
    double* __restrict__ out_sums_ptr,
    double qty_threshold,
    int64_t* __restrict__ out_count_ptr,
    int64_t n_elements
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elements) {
        int64_t ok = orderkey_ptr[idx];
        double qty = quantity_ptr[idx];
        if (qty > 0.0) {
            atomicAdd(&out_sums_ptr[ok], qty);
        }
    }
}

void q18_filter_and_aggregate_launcher(
    torch::Tensor l_orderkey,
    torch::Tensor l_quantity,
    torch::Tensor out_sums,
    double qty_threshold
) {
    TORCH_CHECK(l_orderkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(l_quantity.scalar_type() == torch::kFloat64);
    TORCH_CHECK(out_sums.scalar_type() == torch::kFloat64);
    
    if (!l_orderkey.is_cuda()) l_orderkey = l_orderkey.cuda();
    if (!l_quantity.is_cuda()) l_quantity = l_quantity.cuda();
    if (!out_sums.is_cuda()) out_sums = out_sums.cuda();
    
    l_orderkey = l_orderkey.contiguous();
    l_quantity = l_quantity.contiguous();
    out_sums = out_sums.contiguous();
    
    int64_t n = l_orderkey.numel();
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    auto out_count = torch::zeros({1}, torch::kInt64);
    
    q18_group_sum_kernel<<<blocks, BLOCK_SIZE>>>(
        l_orderkey.data_ptr<int64_t>(),
        l_quantity.data_ptr<double>(),
        nullptr,
        out_sums.data_ptr<double>(),
        qty_threshold,
        out_count.data_ptr<int64_t>(),
        n
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q18_filter_and_aggregate_launcher", &q18_filter_and_aggregate_launcher, 
          "TPC-H Q18 group sum by orderkey (CUDA)");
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
    max_orderkey: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Computes per-order sum of l_quantity using CUDA kernel for aggregation.
    Returns (unique_keys, sums) for orders whose sum exceeds threshold.
    
    Hot path: CUDA kernel with direct accumulation into a pre-allocated array,
    then filter on GPU in one pass. Faster than eager unique() + scatter_add
    for large lineitem tables due to coalesced memory access and single kernel launch.
    """
    # Pre-allocate accumulator for all possible orderkeys
    # (assumption: orderkey fits in array bounds)
    out_sums = torch.zeros(max_orderkey + 1, dtype=torch.float64, device=l_quantity.device)
    
    # Launch CUDA kernel to accumulate quantities by orderkey
    _EXT.q18_filter_and_aggregate_launcher(
        l_orderkey,
        l_quantity,
        out_sums,
        float(qty_threshold),
    )
    
    # Filter on GPU: find orderkeys with sum > threshold
    mask = out_sums > qty_threshold
    big_keys = torch.nonzero(mask, as_tuple=True)[0].to(torch.int64)
    big_sums = out_sums[mask]
    
    return big_keys, big_sums

def run_query(
    tables: dict[str, cudf.DataFrame],
    qty_threshold: float = 300.0,
    limit: int = 100
) -> cudf.DataFrame:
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
    
    Description:
      TPC-H Q18 — finds the top 100 customers with the largest-quantity orders.
      
      Hot path on CUDA:
        1. Load lineitem (orderkey, quantity) to GPU as int64/float64 tensors.
        2. CUDA kernel accumulates quantity sums directly into a pre-allocated array
           indexed by orderkey (one atomic per thread, coalesced if orderkeys are nearby).
        3. GPU-side filter to extract orders exceeding threshold.
        4. Materialize big_orderkeys and join back with orders & customer on cuDF.
      
      Benefits over reference (torch.unique + scatter_add):
        - Single CUDA kernel launch instead of eager unique() + scatter_add().
        - Coalesced atomic writes when orderkeys cluster.
        - Fewer GPU sync points.
    
    Params:
      qty_threshold (float): HAVING sum(l_quantity) > threshold.
      limit (int): number of rows to return.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    # Tensorize lineitem columns for GPU
    l_orderkey_t = torch.as_tensor(
        df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64
    )
    l_quantity_t = torch.as_tensor(
        df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64
    )
    
    # Maximum orderkey (for pre-allocation)
    max_orderkey = int(l_orderkey_t.max().item())

    # Compute big orderkeys and their total quantities via CUDA
    big_keys_t, big_sums_t = _query_core(
        l_orderkey_t, l_quantity_t, float(qty_threshold), max_orderkey
    )

    # Build a cuDF DataFrame of qualifying orderkeys + their total quantity
    df_big = cudf.DataFrame({
        "o_orderkey": cudf.Series(big_keys_t),
        "sum_qty": cudf.Series(big_sums_t),
    })

    # Semi-join orders with big orderkeys, then join with customer
    orders_filtered = df_orders.merge(
        df_big, left_on="o_orderkey", right_on="o_orderkey", how="inner"
    )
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
