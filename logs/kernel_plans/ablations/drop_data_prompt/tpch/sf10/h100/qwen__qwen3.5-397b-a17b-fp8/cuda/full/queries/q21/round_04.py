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
    TORCH_CHECK(late.is_cuda(), "late must be CUDA");
    TORCH_CHECK(distinct.is_cuda(), "distinct must be CUDA");
    TORCH_CHECK(late_distinct.is_cuda(), "late_distinct must be CUDA");
    TORCH_CHECK(supp_id.is_cuda(), "supp_id must be CUDA");
    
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
    
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "CUDA kernel launch error");
    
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
      1. Single cuDF merge for lineitem+orders+supplier (reduces passes)
      2. Compute aggregates using groupby with agg (single pass per aggregate)
      3. Use torch.searchsorted for O(log n) lookup instead of cuDF merge
      4. Sort by supp_id before CUDA to reduce atomic contention
      5. Fused CUDA kernel for filter+condition+count
    Params:
      nation_name (str): nation name filter.
      orderstatus (str): order status filter.
    """
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_nation = tables["nation"]

    # 1. Filter nation and get supplier keys
    nation_key = df_nation.loc[df_nation["n_name"] == nation_name, "n_nationkey"].iloc[0]
    
    # 2. Get filtered suppliers with dense IDs
    supp_n = df_supplier.loc[df_supplier["s_nationkey"] == nation_key, ["s_suppkey", "s_name"]]
    supp_n = supp_n.sort_values("s_name").reset_index(drop=True)
    supp_n["supp_id"] = cudf.Series(range(len(supp_n)), dtype="int32")
    supp_keys = set(supp_n["s_suppkey"].to_arrow().to_pylist())
    
    # 3. Get order keys with status F
    order_keys_f = set(df_orders.loc[df_orders["o_orderstatus"] == orderstatus, "o_orderkey"].to_arrow().to_pylist())
    
    # 4. Single pass: filter lineitem and compute needed fields
    # Filter lineitem to only rows with matching supplier and order
    li = df_lineitem[["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]]
    
    # Use isin for filtering (faster than merge for this case)
    li = li[li["l_suppkey"].isin(supp_keys)]
    li = li[li["l_orderkey"].isin(order_keys_f)]
    
    # Compute late flag
    li["late"] = (li["l_receiptdate"] > li["l_commitdate"]).astype("int8")
    
    # Add supp_id via merge (needed for final output)
    li = li.merge(supp_n[["s_suppkey", "supp_id"]], left_on="l_suppkey", right_on="s_suppkey", how="inner")
    
    # 5. Compute aggregates on ALL lineitems for these orders (not just li)
    # Need all lineitems for orders_f to compute distinct counts correctly
    li_all = df_lineitem[["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]]
    li_all = li_all[li_all["l_orderkey"].isin(order_keys_f)]
    li_all["late"] = (li_all["l_receiptdate"] > li_all["l_commitdate"]).astype("int8")
    
    # Aggregate: distinct suppliers per orderkey
    agg1 = li_all.groupby("l_orderkey", sort=True)["l_suppkey"].nunique().reset_index()
    agg1.columns = ["l_orderkey", "distinct_supp"]
    
    # Aggregate: distinct late suppliers per orderkey
    li_late = li_all[li_all["late"] == 1]
    agg2 = li_late.groupby("l_orderkey", sort=True)["l_suppkey"].nunique().reset_index()
    agg2.columns = ["l_orderkey", "late_distinct_supp"]
    
    # Merge aggregates
    agg = agg1.merge(agg2, on="l_orderkey", how="left")
    agg["late_distinct_supp"] = agg["late_distinct_supp"].fillna(0).astype("int32")
    agg["distinct_supp"] = agg["distinct_supp"].astype("int32")
    agg = agg.sort_values("l_orderkey").reset_index(drop=True)
    
    # 6. Prepare l1 data (the candidate rows from li)
    li = li.sort_values("l_orderkey").reset_index(drop=True)
    li["late"] = li["late"].astype("bool")
    
    # Transfer to torch
    l1_orderkey = torch.as_tensor(li["l_orderkey"].to_cupy(), dtype=torch.int64)
    l1_late = torch.as_tensor(li["late"].to_cupy(), dtype=torch.bool)
    l1_supp_id = torch.as_tensor(li["supp_id"].to_cupy(), dtype=torch.int32)
    
    lo_orderkeys = torch.as_tensor(agg["l_orderkey"].to_cupy(), dtype=torch.int64)
    lo_distinct = torch.as_tensor(agg["distinct_supp"].to_cupy(), dtype=torch.int32)
    lo_late_distinct = torch.as_tensor(agg["late_distinct_supp"].to_cupy(), dtype=torch.int32)
    
    # 7. Lookup aggregates via searchsorted
    idx = torch.searchsorted(lo_orderkeys, l1_orderkey)
    l1_distinct = lo_distinct[idx]
    l1_late_distinct = lo_late_distinct[idx]
    
    # 8. Sort by supp_id for coalesced atomics
    sort_idx = torch.argsort(l1_supp_id)
    l1_late = l1_late[sort_idx]
    l1_distinct = l1_distinct[sort_idx]
    l1_late_distinct = l1_late_distinct[sort_idx]
    l1_supp_id = l1_supp_id[sort_idx]
    
    num_suppliers = len(supp_n)
    
    # 9. CUDA kernel
    counts = _query_core(l1_late, l1_distinct, l1_late_distinct, l1_supp_id, num_suppliers)
    
    # 10. Build result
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
