import os
import tempfile
import torch
import cudf
import pandas as pd
import numpy as np
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <iostream>

#define BLOCK_SIZE 256

// Binary search for key in sorted array
__device__ int64_t binary_search(const int64_t* arr, int64_t n, int64_t key) {
    int64_t left = 0;
    int64_t right = n - 1;
    while (left <= right) {
        int64_t mid = left + (right - left) / 2;
        if (arr[mid] == key) {
            return mid;
        } else if (arr[mid] < key) {
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }
    return -1;
}

__global__ void q21_kernel(
    const int64_t* __restrict__ l1_orderkey,
    const int64_t* __restrict__ l1_supp_id,
    const uint8_t* __restrict__ l1_late,
    const int64_t* __restrict__ agg_orderkeys,
    const int64_t* __restrict__ agg_distinct,
    const int64_t* __restrict__ agg_late_distinct,
    int64_t n_l1,
    int64_t n_agg,
    int64_t num_suppliers,
    unsigned long long int* __restrict__ out_counts
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_l1) return;

    int64_t orderkey = l1_orderkey[idx];
    int64_t supp_id = l1_supp_id[idx];
    bool late = l1_late[idx] != 0;

    // Lookup aggregates via binary search
    int64_t agg_idx = binary_search(agg_orderkeys, n_agg, orderkey);
    
    if (agg_idx == -1) return; 

    int64_t distinct_supp = agg_distinct[agg_idx];
    int64_t late_distinct_supp = agg_late_distinct[agg_idx];

    // Logic:
    // exists_other = distinct_supp >= 2
    // not_exists_other_late = late_distinct_supp <= 1
    // mask = late & exists_other & not_exists_other_late & (supp_id >= 0)
    
    if (late && (distinct_supp >= 2) && (late_distinct_supp <= 1) && (supp_id >= 0)) {
        atomicAdd(&out_counts[supp_id], 1ULL);
    }
}

torch::Tensor q21_launcher(
    torch::Tensor l1_orderkey,
    torch::Tensor l1_supp_id,
    torch::Tensor l1_late,
    torch::Tensor agg_orderkeys,
    torch::Tensor agg_distinct,
    torch::Tensor agg_late_distinct,
    int64_t num_suppliers
) {
    // Ensure CUDA and contiguous
    auto opt = l1_orderkey.options().device(torch::kCUDA);
    l1_orderkey = l1_orderkey.to(opt).contiguous();
    l1_supp_id = l1_supp_id.to(opt).contiguous();
    l1_late = l1_late.to(opt).contiguous();
    agg_orderkeys = agg_orderkeys.to(opt).contiguous();
    agg_distinct = agg_distinct.to(opt).contiguous();
    agg_late_distinct = agg_late_distinct.to(opt).contiguous();

    // Ensure all integer tensors are int64
    l1_orderkey = l1_orderkey.to(torch::kInt64);
    l1_supp_id = l1_supp_id.to(torch::kInt64);
    agg_orderkeys = agg_orderkeys.to(torch::kInt64);
    agg_distinct = agg_distinct.to(torch::kInt64);
    agg_late_distinct = agg_late_distinct.to(torch::kInt64);
    l1_late = l1_late.to(torch::kUInt8);

    int64_t n_l1 = l1_orderkey.numel();
    int64_t n_agg = agg_orderkeys.numel();

    auto out_counts = torch::zeros({num_suppliers}, l1_orderkey.options().dtype(torch::kInt64));

    int blocks = (n_l1 + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    q21_kernel<<<blocks, BLOCK_SIZE>>>(
        l1_orderkey.data_ptr<int64_t>(),
        l1_supp_id.data_ptr<int64_t>(),
        l1_late.data_ptr<uint8_t>(),
        agg_orderkeys.data_ptr<int64_t>(),
        agg_distinct.data_ptr<int64_t>(),
        agg_late_distinct.data_ptr<int64_t>(),
        n_l1,
        n_agg,
        num_suppliers,
        reinterpret_cast<unsigned long long int*>(out_counts.data_ptr<int64_t>())
    );

    cudaDeviceSynchronize();
    return out_counts;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q21_launcher", &q21_launcher, "TPC-H Q21 Core (CUDA)");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q21_cuda_")
    cu_path = os.path.join(tmpdir, "_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    
    # H100 is sm_90
    return load(
        name="q21_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()

def _query_core(
    l1_orderkey: torch.Tensor,
    l1_suppkey: torch.Tensor,
    l1_late: torch.Tensor,
    supp_ids: torch.Tensor,
    lo_orderkeys: torch.Tensor,
    lo_distinct_supp: torch.Tensor,
    lo_late_distinct_supp: torch.Tensor,
    num_suppliers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    CUDA-accelerated core logic for Q21.
    Fuses binary search lookup, filter logic, and counting into a single kernel.
    """
    # Ensure l1_late is uint8 for CUDA kernel
    if l1_late.dtype == torch.bool:
        l1_late = l1_late.to(torch.uint8)
        
    counts = _EXT.q21_launcher(
        l1_orderkey,
        supp_ids,
        l1_late,
        lo_orderkeys,
        lo_distinct_supp,
        lo_late_distinct_supp,
        num_suppliers
    )
    
    return torch.arange(num_suppliers, device=counts.device), counts

def run_query(tables: dict[str, cudf.DataFrame], nation_name: str = "SAUDI ARABIA", orderstatus: str = "F") -> cudf.DataFrame:
    """
    SQL: TPC-H Q21 - Suppliers Who Kept Orders Waiting.
    Description: 
      For each supplier in the given nation, count orders of status 'F' where the
      supplier's lineitem was late, another supplier also shipped the order, and no
      other supplier was late on that order.
      Optimized with CUDA kernel for fused lookup, filter, and count (reduces memory passes).
    Params:
      tables (dict[str, cudf.DataFrame]): Input tables.
      nation_name (str): Nation name filter.
      orderstatus (str): Order status filter.
    """
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_nation = tables["nation"]

    # Filter nation -> supplier
    nation_f = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supp_n = df_supplier.merge(nation_f, left_on="s_nationkey", right_on="n_nationkey")
    supp_n = supp_n[["s_suppkey", "s_name"]].sort_values("s_name").reset_index(drop=True)
    supp_n["supp_id"] = cudf.Series(range(len(supp_n)), dtype="int32")

    # Filter orders by status
    orders_f = df_orders[df_orders["o_orderstatus"] == orderstatus][["o_orderkey"]]

    # --- Compute per-orderkey aggregates over FULL lineitem (restricted to orders_f) ---
    li_all = df_lineitem[["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]].merge(
        orders_f, left_on="l_orderkey", right_on="o_orderkey"
    )
    li_all["late"] = (li_all["l_receiptdate"] > li_all["l_commitdate"]).astype("int8")

    # distinct suppliers per orderkey
    distinct_supp = (
        li_all[["l_orderkey", "l_suppkey"]]
        .drop_duplicates()
        .groupby("l_orderkey")
        .size()
        .reset_index()
    )
    distinct_supp.columns = ["l_orderkey", "distinct_supp"]

    # distinct late suppliers per orderkey
    late_rows = li_all[li_all["late"] == 1][["l_orderkey", "l_suppkey"]].drop_duplicates()
    late_distinct = late_rows.groupby("l_orderkey").size().reset_index()
    late_distinct.columns = ["l_orderkey", "late_distinct_supp"]

    agg = distinct_supp.merge(late_distinct, on="l_orderkey", how="left")
    agg["late_distinct_supp"] = agg["late_distinct_supp"].fillna(0).astype("int64")
    agg["distinct_supp"] = agg["distinct_supp"].astype("int64")
    agg = agg.sort_values("l_orderkey").reset_index(drop=True)

    # --- Build l1 rows: supplier join + orders filter ---
    l1 = df_lineitem[["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]].merge(
        supp_n, left_on="l_suppkey", right_on="s_suppkey"
    )
    l1 = l1.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")
    l1["late"] = (l1["l_receiptdate"] > l1["l_commitdate"]).astype("bool")

    # Convert to tensors - use int64 for all integer tensors
    l1_orderkey_t = torch.as_tensor(l1["l_orderkey"].to_cupy(), dtype=torch.int64)
    l1_suppkey_t = torch.as_tensor(l1["l_suppkey"].to_cupy(), dtype=torch.int64)
    l1_late_t = torch.as_tensor(l1["late"].to_cupy(), dtype=torch.uint8)
    supp_ids_t = torch.as_tensor(l1["supp_id"].to_cupy(), dtype=torch.int64)

    lo_orderkeys_t = torch.as_tensor(agg["l_orderkey"].to_cupy(), dtype=torch.int64)
    lo_distinct_supp_t = torch.as_tensor(agg["distinct_supp"].to_cupy(), dtype=torch.int64)
    lo_late_distinct_supp_t = torch.as_tensor(agg["late_distinct_supp"].to_cupy(), dtype=torch.int64)

    num_suppliers = len(supp_n)

    supp_idx_t, counts_t = _query_core(
        l1_orderkey_t,
        l1_suppkey_t,
        l1_late_t,
        supp_ids_t,
        lo_orderkeys_t,
        lo_distinct_supp_t,
        lo_late_distinct_supp_t,
        num_suppliers,
    )

    # Post-process: filter > 0, sort, limit
    counts_cpu = counts_t.cpu().numpy()
    mask = counts_cpu > 0
    valid_indices = np.where(mask)[0]
    
    if len(valid_indices) == 0:
        return cudf.DataFrame({"s_name": [], "numwait": []}).astype({"s_name": "object", "numwait": "int64"})

    result_data = {
        "s_name": supp_n["s_name"].iloc[valid_indices].reset_index(drop=True),
        "numwait": counts_cpu[mask],
    }
    result = cudf.DataFrame(result_data)
    result = result.sort_values(["numwait", "s_name"], ascending=[False, True]).head(100).reset_index(drop=True)
    return result
