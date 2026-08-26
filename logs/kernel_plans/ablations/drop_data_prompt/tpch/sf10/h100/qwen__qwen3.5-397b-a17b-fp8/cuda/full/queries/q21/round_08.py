import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>

#define BLOCK_SIZE 1024

__global__ void q21_kernel(
    const uint8_t* __restrict__ late_ptr,
    const int32_t* __restrict__ distinct_ptr,
    const int32_t* __restrict__ late_distinct_ptr,
    const int32_t* __restrict__ supp_id_ptr,
    unsigned long long* __restrict__ counts_ptr,
    int64_t n_elements
) {
    int64_t idx = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * (int64_t)blockDim.x;

    for (int64_t i = idx; i < n_elements; i += stride) {
        uint8_t is_late = late_ptr[i];
        if (is_late) {
            int32_t d = distinct_ptr[i];
            int32_t ld = late_distinct_ptr[i];
            if (d >= 2 && ld <= 1) {
                int32_t sid = supp_id_ptr[i];
                atomicAdd(&counts_ptr[sid], 1ULL);
            }
        }
    }
}

torch::Tensor q21_launcher(
    torch::Tensor late,
    torch::Tensor distinct,
    torch::Tensor late_distinct,
    torch::Tensor supp_id,
    int64_t num_suppliers
) {
    late = late.contiguous();
    distinct = distinct.contiguous();
    late_distinct = late_distinct.contiguous();
    supp_id = supp_id.contiguous();

    int64_t n = late.numel();
    auto counts = torch::zeros({num_suppliers}, torch::TensorOptions().dtype(torch::kInt64).device(late.device()));
    
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    if (blocks > 65535) blocks = 65535; 
    if (blocks == 0) blocks = 1;
    
    q21_kernel<<<blocks, BLOCK_SIZE, 0, at::cuda::getCurrentCUDAStream()>>>(
        (const uint8_t*)late.data_ptr(),
        distinct.data_ptr<int32_t>(),
        late_distinct.data_ptr<int32_t>(),
        supp_id.data_ptr<int32_t>(),
        (unsigned long long*)counts.data_ptr<int64_t>(),
        n
    );
    
    return counts;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q21_launcher", &q21_launcher, "TPC-H Q21 Core (CUDA)");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q21_cuda_")
    cu_path = os.path.join(tmpdir, "_q21_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q21_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )

_EXT = _load_cuda()

def _query_core(
    l1_late: torch.Tensor,
    l1_distinct_supp: torch.Tensor,
    l1_late_distinct_supp: torch.Tensor,
    l1_supp_id: torch.Tensor,
    num_suppliers: int,
) -> torch.Tensor:
    if l1_late.dtype == torch.bool:
        l1_late = l1_late.to(torch.uint8)
    return _EXT.q21_launcher(l1_late, l1_distinct_supp, l1_late_distinct_supp, l1_supp_id, num_suppliers)

def run_query(tables: dict[str, cudf.DataFrame], nation_name: str = "SAUDI ARABIA", orderstatus: str = "F") -> cudf.DataFrame:
    """
    SQL: TPC-H Q21 - Suppliers Who Kept Orders Waiting.
    Description: 
      For each supplier in the given nation, count orders of status 'F' where the
      supplier's lineitem was late, another supplier also shipped the order, and no
      other supplier was late on that order.
      
      Optimizations:
      1. Use boolean indexing instead of merges where possible (faster in cuDF)
      2. Pre-sort aggregates by orderkey for torch.searchsorted (O(log n) vs merge)
      3. Fused CUDA kernel replaces torch mask + scatter_add (single kernel launch)
      4. Sort by supp_id before CUDA to reduce atomic contention
      5. Minimize DataFrame copies and intermediate allocations
    Params:
      nation_name (str): nation name filter.
      orderstatus (str): order status filter.
    """
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_nation = tables["nation"]

    # 1. Filter nation -> suppliers (small tables, merge is fine)
    nation_key = df_nation.loc[df_nation["n_name"] == nation_name, "n_nationkey"].iloc[0]
    supp_mask = df_supplier["s_nationkey"] == nation_key
    supp_n = df_supplier.loc[supp_mask, ["s_suppkey", "s_name"]].sort_values("s_name").reset_index(drop=True)
    supp_n["supp_id"] = cudf.Series(range(len(supp_n)), dtype="int32")
    supp_keys = supp_n["s_suppkey"]

    # 2. Filter orders by status - get as cupy array for fast isin
    order_mask = df_orders["o_orderstatus"] == orderstatus
    order_keys = df_orders.loc[order_mask, "o_orderkey"]

    # 3. Compute aggregates on lineitem restricted to orders_f
    # Use boolean indexing (faster than merge)
    li_mask = df_lineitem["l_orderkey"].isin(order_keys)
    li_all = df_lineitem.loc[li_mask, ["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]].copy()
    li_all["late"] = (li_all["l_receiptdate"] > li_all["l_commitdate"]).astype("int8")

    # Aggregate: distinct suppliers per orderkey
    distinct_supp = li_all[["l_orderkey", "l_suppkey"]].drop_duplicates()
    distinct_supp = distinct_supp.groupby("l_orderkey", sort=True).size().reset_index()
    distinct_supp.columns = ["l_orderkey", "distinct_supp"]

    # Aggregate: distinct late suppliers per orderkey
    late_mask = li_all["late"] == 1
    late_rows = li_all.loc[late_mask, ["l_orderkey", "l_suppkey"]].drop_duplicates()
    late_distinct = late_rows.groupby("l_orderkey", sort=True).size().reset_index()
    late_distinct.columns = ["l_orderkey", "late_distinct_supp"]

    # Merge aggregates (keep sorted by l_orderkey)
    agg = distinct_supp.merge(late_distinct, on="l_orderkey", how="left")
    agg["late_distinct_supp"] = agg["late_distinct_supp"].fillna(0).astype("int32")
    agg["distinct_supp"] = agg["distinct_supp"].astype("int32")
    agg = agg.sort_values("l_orderkey").reset_index(drop=True)

    # 4. Build l1: lineitem filtered by supplier nation and order status
    l1_mask = df_lineitem["l_suppkey"].isin(supp_keys) & li_mask
    l1 = df_lineitem.loc[l1_mask, ["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]].copy()
    
    # Add supp_id via merge (necessary for final output)
    l1 = l1.merge(supp_n[["s_suppkey", "supp_id"]], left_on="l_suppkey", right_on="s_suppkey", how="inner")
    l1["late"] = (l1["l_receiptdate"] > l1["l_commitdate"]).astype("bool")

    # 5. Sort l1 by orderkey for searchsorted
    l1 = l1.sort_values("l_orderkey").reset_index(drop=True)

    # 6. Transfer to torch - minimal copies
    l1_orderkey = torch.as_tensor(l1["l_orderkey"].to_cupy(), dtype=torch.int64)
    l1_late = torch.as_tensor(l1["late"].to_cupy(), dtype=torch.bool)
    l1_supp_id = torch.as_tensor(l1["supp_id"].to_cupy(), dtype=torch.int32)

    lo_orderkeys = torch.as_tensor(agg["l_orderkey"].to_cupy(), dtype=torch.int64)
    lo_distinct = torch.as_tensor(agg["distinct_supp"].to_cupy(), dtype=torch.int32)
    lo_late_distinct = torch.as_tensor(agg["late_distinct_supp"].to_cupy(), dtype=torch.int32)

    # 7. Lookup aggregates via searchsorted (O(log n) per element)
    idx = torch.searchsorted(lo_orderkeys, l1_orderkey)
    l1_distinct = lo_distinct[idx]
    l1_late_distinct = lo_late_distinct[idx]

    # 8. Sort by supp_id for coalesced atomics in CUDA
    sort_idx = torch.argsort(l1_supp_id)
    l1_late = l1_late[sort_idx]
    l1_distinct = l1_distinct[sort_idx]
    l1_late_distinct = l1_late_distinct[sort_idx]
    l1_supp_id = l1_supp_id[sort_idx]

    num_suppliers = len(supp_n)

    # 9. CUDA kernel: fused filter + condition + count (replaces torch mask + scatter_add)
    counts = _query_core(l1_late, l1_distinct, l1_late_distinct, l1_supp_id, num_suppliers)

    # 10. Build result - only non-zero counts
    counts_cpu = counts.cpu()
    mask = counts_cpu > 0
    valid_ids = torch.arange(num_suppliers)[mask]
    valid_counts = counts_cpu[mask]

    result_names = supp_n["s_name"].iloc[valid_ids.numpy()].reset_index(drop=True)

    result = cudf.DataFrame({
        "s_name": result_names,
        "numwait": valid_counts.numpy(),
    })

    result = result.sort_values(["numwait", "s_name"], ascending=[False, True]).head(100).reset_index(drop=True)

    return result
