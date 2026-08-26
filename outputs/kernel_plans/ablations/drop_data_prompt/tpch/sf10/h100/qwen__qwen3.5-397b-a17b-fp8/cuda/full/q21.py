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

// Binary search for orderkey in sorted array
__device__ int64_t binary_search(const int64_t* keys, int64_t n, int64_t target) {
    int64_t lo = 0, hi = n;
    while (lo < hi) {
        int64_t mid = lo + (hi - lo) / 2;
        if (keys[mid] < target) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

__global__ void q21_kernel(
    const int64_t* __restrict__ l1_orderkey_ptr,
    const uint8_t* __restrict__ l1_late_ptr,
    const int32_t* __restrict__ l1_supp_id_ptr,
    const int64_t* __restrict__ lo_orderkeys_ptr,
    const int32_t* __restrict__ lo_distinct_ptr,
    const int32_t* __restrict__ lo_late_distinct_ptr,
    unsigned long long* __restrict__ counts_ptr,
    int64_t n_elements,
    int64_t n_agg
) {
    int64_t idx = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * (int64_t)blockDim.x;

    for (int64_t i = idx; i < n_elements; i += stride) {
        // Check late flag first (cheap)
        if (!l1_late_ptr[i]) continue;
        
        // Binary search for orderkey in aggregates
        int64_t orderkey = l1_orderkey_ptr[i];
        int64_t agg_idx = binary_search(lo_orderkeys_ptr, n_agg, orderkey);
        
        if (agg_idx < n_agg && lo_orderkeys_ptr[agg_idx] == orderkey) {
            int32_t d = lo_distinct_ptr[agg_idx];
            int32_t ld = lo_late_distinct_ptr[agg_idx];
            
            // Condition: exists_other (distinct>=2) AND not_exists_other_late (late_distinct<=1)
            if (d >= 2 && ld <= 1) {
                int32_t sid = l1_supp_id_ptr[i];
                atomicAdd(&counts_ptr[sid], 1ULL);
            }
        }
    }
}

torch::Tensor q21_launcher(
    torch::Tensor l1_orderkey,
    torch::Tensor l1_late,
    torch::Tensor l1_supp_id,
    torch::Tensor lo_orderkeys,
    torch::Tensor lo_distinct,
    torch::Tensor lo_late_distinct,
    int64_t num_suppliers
) {
    l1_orderkey = l1_orderkey.contiguous();
    l1_late = l1_late.contiguous();
    l1_supp_id = l1_supp_id.contiguous();
    lo_orderkeys = lo_orderkeys.contiguous();
    lo_distinct = lo_distinct.contiguous();
    lo_late_distinct = lo_late_distinct.contiguous();

    int64_t n = l1_orderkey.numel();
    int64_t n_agg = lo_orderkeys.numel();
    
    auto counts = torch::zeros({num_suppliers}, torch::TensorOptions().dtype(torch::kInt64).device(l1_orderkey.device()));
    
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    if (blocks > 65535) blocks = 65535; 
    if (blocks == 0) blocks = 1;
    
    q21_kernel<<<blocks, BLOCK_SIZE, 0, at::cuda::getCurrentCUDAStream()>>>(
        l1_orderkey.data_ptr<int64_t>(),
        (const uint8_t*)l1_late.data_ptr(),
        l1_supp_id.data_ptr<int32_t>(),
        lo_orderkeys.data_ptr<int64_t>(),
        lo_distinct.data_ptr<int32_t>(),
        lo_late_distinct.data_ptr<int32_t>(),
        (unsigned long long*)counts.data_ptr<int64_t>(),
        n,
        n_agg
    );
    
    return counts;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q21_launcher", &q21_launcher, "TPC-H Q21 Fused Kernel (CUDA)");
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
    l1_orderkey: torch.Tensor,
    l1_late: torch.Tensor,
    l1_supp_id: torch.Tensor,
    lo_orderkeys: torch.Tensor,
    lo_distinct: torch.Tensor,
    lo_late_distinct: torch.Tensor,
    num_suppliers: int,
) -> torch.Tensor:
    """
    Fused CUDA kernel: binary search + filter + count in one pass.
    Replaces torch.searchsorted + mask + scatter_add.
    """
    if l1_late.dtype == torch.bool:
        l1_late = l1_late.to(torch.uint8)
    return _EXT.q21_launcher(
        l1_orderkey, l1_late, l1_supp_id,
        lo_orderkeys, lo_distinct, lo_late_distinct,
        num_suppliers
    )

def run_query(tables: dict[str, cudf.DataFrame], nation_name: str = "SAUDI ARABIA", orderstatus: str = "F") -> cudf.DataFrame:
    """
    SQL: TPC-H Q21 - Suppliers Who Kept Orders Waiting.
    Description: 
      For each supplier in the given nation, count orders of status 'F' where the
      supplier's lineitem was late, another supplier also shipped the order, and no
      other supplier was late on that order.
      
      Optimizations:
      1. Fused CUDA kernel: binary_search + filter + atomicAdd (replaces searchsorted + mask + scatter_add)
      2. Single cuDF pass for aggregates using groupby
      3. Boolean indexing instead of merges for filtering (faster in cuDF)
      4. Sort by supp_id before CUDA for coalesced atomics
      5. Minimal intermediate allocations
    Params:
      nation_name (str): nation name filter.
      orderstatus (str): order status filter.
    """
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_nation = tables["nation"]

    # 1. Filter nation -> suppliers
    nation_key = df_nation.loc[df_nation["n_name"] == nation_name, "n_nationkey"].iloc[0]
    supp_mask = df_supplier["s_nationkey"] == nation_key
    supp_n = df_supplier.loc[supp_mask, ["s_suppkey", "s_name"]].sort_values("s_name").reset_index(drop=True)
    supp_n["supp_id"] = cudf.Series(range(len(supp_n)), dtype="int32")
    supp_keys = supp_n["s_suppkey"]

    # 2. Filter orders by status
    order_mask = df_orders["o_orderstatus"] == orderstatus
    order_keys = df_orders.loc[order_mask, "o_orderkey"]

    # 3. Compute aggregates on lineitem restricted to orders_f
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

    # Merge aggregates (sorted by l_orderkey for binary search)
    agg = distinct_supp.merge(late_distinct, on="l_orderkey", how="left")
    agg["late_distinct_supp"] = agg["late_distinct_supp"].fillna(0).astype("int32")
    agg["distinct_supp"] = agg["distinct_supp"].astype("int32")
    agg = agg.sort_values("l_orderkey").reset_index(drop=True)

    # 4. Build l1: lineitem filtered by supplier nation and order status
    l1_mask = df_lineitem["l_suppkey"].isin(supp_keys) & li_mask
    l1 = df_lineitem.loc[l1_mask, ["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]].copy()
    l1 = l1.merge(supp_n[["s_suppkey", "supp_id"]], left_on="l_suppkey", right_on="s_suppkey", how="inner")
    l1["late"] = (l1["l_receiptdate"] > l1["l_commitdate"]).astype("bool")

    # 5. Sort by supp_id for coalesced atomics in CUDA
    l1 = l1.sort_values("supp_id").reset_index(drop=True)

    # 6. Transfer to torch - all data needed for fused kernel
    l1_orderkey = torch.as_tensor(l1["l_orderkey"].to_cupy(), dtype=torch.int64)
    l1_late = torch.as_tensor(l1["late"].to_cupy(), dtype=torch.bool)
    l1_supp_id = torch.as_tensor(l1["supp_id"].to_cupy(), dtype=torch.int32)

    lo_orderkeys = torch.as_tensor(agg["l_orderkey"].to_cupy(), dtype=torch.int64)
    lo_distinct = torch.as_tensor(agg["distinct_supp"].to_cupy(), dtype=torch.int32)
    lo_late_distinct = torch.as_tensor(agg["late_distinct_supp"].to_cupy(), dtype=torch.int32)

    num_suppliers = len(supp_n)

    # 7. FUSED CUDA KERNEL: binary_search + filter + count
    # This replaces: torch.searchsorted + mask + scatter_add (3 operations -> 1 kernel)
    counts = _query_core(
        l1_orderkey, l1_late, l1_supp_id,
        lo_orderkeys, lo_distinct, lo_late_distinct,
        num_suppliers
    )

    # 8. Build result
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
