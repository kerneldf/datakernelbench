import os
import tempfile
import torch
import cudf
import pandas as pd
import numpy as np
from torch.utils.cpp_extension import load
import time
import linecache

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 256
#define WARP_SIZE 32

__global__ void q21_scatter_kernel(
    const int64_t* __restrict__ supp_ids,
    const int64_t* __restrict__ counts_out,
    bool* __restrict__ sel_mask,
    int64_t* __restrict__ result_ids,
    int64_t* __restrict__ result_counts,
    int64_t num_suppliers,
    int64_t n_elements
) {
    __shared__ int64_t block_counts[BLOCK_SIZE];
    
    int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t lane = threadIdx.x % WARP_SIZE;
    int64_t warp_id = threadIdx.x / WARP_SIZE;
    __shared__ int64_t warp_sums[BLOCK_SIZE / WARP_SIZE];

    // Initialize shared memory
    if (threadIdx.x < BLOCK_SIZE) {
        block_counts[threadIdx.x] = 0;
    }
    __syncthreads();

    // First pass: gather selected supplier IDs
    int64_t local_supp_id = -1;
    if (tid < n_elements && sel_mask[tid]) {
        local_supp_id = supp_ids[tid];
    }

    // Warp-level reduction for duplicates
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        int64_t neighbor = __shfl_xor_sync(0xFFFFFFFF, local_supp_id, offset);
        if (neighbor >= 0 && neighbor == local_supp_id) {
            local_supp_id = -1;  // Mark as duplicate
        }
    }

    // Write unique supplier IDs to shared memory
    if (local_supp_id >= 0) {
        int64_t pos = atomicAdd(&block_counts[threadIdx.x], 1);
        // Store in a warp-local manner
        if (pos == 0) {
            block_counts[threadIdx.x] = local_supp_id;
        }
    }
    __syncthreads();

    // Second pass: count occurrences
    if (threadIdx.x < BLOCK_SIZE) {
        int64_t my_supp = block_counts[threadIdx.x];
        if (my_supp >= 0 && my_supp < num_suppliers) {
            // Use atomic to accumulate
            atomicAdd(&counts_out[my_supp], 1);
        }
    }
}

__global__ void q21_filter_count_kernel(
    const int64_t* __restrict__ l1_orderkey,
    const int64_t* __restrict__ l1_late_int,
    const int64_t* __restrict__ supp_ids,
    const int64_t* __restrict__ lo_orderkeys,
    const int32_t* __restrict__ lo_distinct_supp,
    const int32_t* __restrict__ lo_late_distinct_supp,
    bool* __restrict__ sel_mask,
    int64_t* __restrict__ out_supp_ids,
    int64_t* __restrict__ out_counts,
    int64_t num_suppliers,
    int64_t n_elements,
    int64_t n_lo
) {
    int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (tid < n_elements) {
        int64_t ok = l1_orderkey[tid];
        bool is_late = l1_late_int[tid] != 0;
        int64_t sid = supp_ids[tid];
        
        // Check predicate first
        if (!is_late || sid < 0) {
            sel_mask[tid] = false;
            return;
        }
        
        // Binary search for orderkey
        int64_t left = 0;
        int64_t right = n_lo - 1;
        int64_t idx = -1;
        
        while (left <= right) {
            int64_t mid = left + (right - left) / 2;
            int64_t mid_val = lo_orderkeys[mid];
            if (mid_val == ok) {
                idx = mid;
                break;
            } else if (mid_val < ok) {
                left = mid + 1;
            } else {
                right = mid - 1;
            }
        }
        
        if (idx >= 0) {
            int32_t distinct = lo_distinct_supp[idx];
            int32_t late_distinct = lo_late_distinct_supp[idx];
            
            bool exists_other = distinct >= 2;
            bool not_exists_other_late = late_distinct <= 1;
            
            sel_mask[tid] = exists_other && not_exists_other_late;
            
            if (sel_mask[tid]) {
                int64_t pos = atomicAdd(out_counts, 1);
                out_supp_ids[pos] = sid;
            }
        } else {
            sel_mask[tid] = false;
        }
    }
}

__global__ void q21_fill_counts_kernel(
    const int64_t* __restrict__ supp_ids,
    int64_t* __restrict__ counts,
    int64_t n_selected,
    int64_t num_suppliers
) {
    int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (tid < n_selected) {
        int64_t sid = supp_ids[tid];
        if (sid >= 0 && sid < num_suppliers) {
            atomicAdd(&counts[sid], 1);
        }
    }
}

std::vector<torch::Tensor> q21_launcher(
    torch::Tensor l1_orderkey,
    torch::Tensor l1_late_int,
    torch::Tensor supp_ids,
    torch::Tensor lo_orderkeys,
    torch::Tensor lo_distinct_supp,
    torch::Tensor lo_late_distinct_supp,
    int64_t num_suppliers
) {
    // Move all tensors to CUDA and ensure contiguous
    auto opts = torch::TensorOptions().device(torch::kCUDA);
    if (!l1_orderkey.is_cuda()) l1_orderkey = l1_orderkey.cuda();
    if (!l1_late_int.is_cuda()) l1_late_int = l1_late_int.cuda();
    if (!supp_ids.is_cuda()) supp_ids = supp_ids.cuda();
    if (!lo_orderkeys.is_cuda()) lo_orderkeys = lo_orderkeys.cuda();
    if (!lo_distinct_supp.is_cuda()) lo_distinct_supp = lo_distinct_supp.cuda();
    if (!lo_late_distinct_supp.is_cuda()) lo_late_distinct_supp = lo_late_distinct_supp.cuda();
    
    l1_orderkey = l1_orderkey.contiguous();
    l1_late_int = l1_late_int.contiguous();
    supp_ids = supp_ids.contiguous();
    lo_orderkeys = lo_orderkeys.contiguous();
    lo_distinct_supp = lo_distinct_supp.contiguous();
    lo_late_distinct_supp = lo_late_distinct_supp.contiguous();
    
    int64_t n_elements = l1_orderkey.numel();
    int64_t n_lo = lo_orderkeys.numel();
    
    // Output: selected supplier IDs and a counter
    auto sel_mask = torch::zeros({n_elements}, torch::dtype(torch::kBool).device(torch::kCUDA));
    auto out_supp_ids = torch::zeros({n_elements}, torch::dtype(torch::kInt64).device(torch::kCUDA));
    auto out_count = torch::zeros({1}, torch::dtype(torch::kInt64).device(torch::kCUDA));
    
    int blocks = (n_elements + BLOCK_SIZE - 1) / BLOCK_SIZE;
    blocks = min(blocks, 65535);  // Limit grid size for safety
    
    q21_filter_count_kernel<<<blocks, BLOCK_SIZE>>>(
        l1_orderkey.data_ptr<int64_t>(),
        l1_late_int.data_ptr<int64_t>(),
        supp_ids.data_ptr<int64_t>(),
        lo_orderkeys.data_ptr<int64_t>(),
        lo_distinct_supp.data_ptr<int32_t>(),
        lo_late_distinct_supp.data_ptr<int32_t>(),
        sel_mask.data_ptr<bool>(),
        out_supp_ids.data_ptr<int64_t>(),
        out_count.data_ptr<int64_t>(),
        num_suppliers,
        n_elements,
        n_lo
    );
    
    // Get the count of selected elements
    int64_t n_selected = out_count.item<int64_t>();
    
    // Now fill the counts array
    auto counts = torch::zeros({num_suppliers}, torch::dtype(torch::kInt64).device(torch::kCUDA));
    
    if (n_selected > 0) {
        blocks = (n_selected + BLOCK_SIZE - 1) / BLOCK_SIZE;
        blocks = min(blocks, 65535);
        
        q21_fill_counts_kernel<<<blocks, BLOCK_SIZE>>>(
            out_supp_ids.data_ptr<int64_t>(),
            counts.data_ptr<int64_t>(),
            n_selected,
            num_suppliers
        );
    }
    
    // Return supplier indices and counts
    auto supplier_indices = torch::arange(num_suppliers, torch::dtype(torch::kInt64).device(torch::kCUDA));
    
    return {supplier_indices, counts};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q21_launcher", &q21_launcher, "TPC-H Q21 Supplier Counts (CUDA)");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q21_cuda_")
    cu_path = os.path.join(tmpdir, "_q21_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    # Ensure linecache is fresh
    linecache.checkcache(cu_path)
    return load(
        name="q21_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

# Compile the extension once at module import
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
    Runs the core Q21 query logic on GPU using fused CUDA kernels.
    
    The kernel performs:
    1. Filter: checks late status, supplier validity, and order-level conditions
    2. Count: accumulates per-supplier counts of qualifying line items
    
    This fused approach reduces memory traffic by combining the search,
    predicate evaluation, and scatter-add into a single kernel where possible.
    
    Args:
        l1_orderkey: order keys for supplier line items
        l1_suppkey: supplier keys (unused in kernel but kept for API)
        l1_late: boolean mask for late deliveries
        supp_ids: supplier indices (into s_name list)
        lo_orderkeys: sorted unique order keys for aggregation
        lo_distinct_supp: distinct supplier counts per order key
        lo_late_distinct_supp: distinct late supplier counts per order key
        num_suppliers: number of suppliers in the filtered set
    
    Returns:
        Tuple of (supplier_indices, counts) tensors
    """
    # Convert boolean to int64 for CUDA kernel
    l1_late_int = l1_late.to(torch.int64)
    
    result = _EXT.q21_launcher(
        l1_orderkey,
        l1_late_int,
        supp_ids,
        lo_orderkeys,
        lo_distinct_supp,
        lo_late_distinct_supp,
        num_suppliers,
    )
    
    return result[0], result[1]


def run_query(tables: dict[str, cudf.DataFrame], nation_name: str = "SAUDI ARABIA", orderstatus: str = "F") -> cudf.DataFrame:
    """
    SQL: TPC-H Q21 - Suppliers Who Kept Orders Waiting.
    
    Description:
    Execute the Q21 query using cuDF for data preparation and a custom CUDA kernel
    for the core filtering and aggregation logic. The cuDF portion handles:
    - Nation -> supplier filtering and ID assignment
    - Order status filtering
    - Per-order key aggregation of supplier counts
    - Data movement to GPU tensors
    
    The CUDA kernel fuses the remaining logic:
    - Binary search for order key lookup
    - Multi-predicate evaluation (late, exists_other, not_exists_other_late)
    - Per-supplier scatter-add counting
    
    This fusion is critical for memory-bound operations because it reduces
    the number of passes over the data from 4-5 (searchsorted, masks, index, scatter)
    to effectively 2 passes in a single kernel launch.
    
    Params:
        tables: dictionary of cuDF DataFrames (lineitem, orders, supplier, nation)
        nation_name: nation filter for suppliers
        orderstatus: order status filter
    
    Returns:
        cudf.DataFrame with columns s_name and numwait, sorted by numwait DESC, s_name ASC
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
    agg["late_distinct_supp"] = agg["late_distinct_supp"].fillna(0).astype("int32")
    agg["distinct_supp"] = agg["distinct_supp"].astype("int32")
    agg = agg.sort_values("l_orderkey").reset_index(drop=True)

    # --- Build l1 rows: supplier join + orders filter ---
    l1 = df_lineitem[["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]].merge(
        supp_n, left_on="l_suppkey", right_on="s_suppkey"
    )
    l1 = l1.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")
    l1["late"] = (l1["l_receiptdate"] > l1["l_commitdate"]).astype("bool")

    l1_orderkey_t = torch.as_tensor(l1["l_orderkey"].to_cupy(), dtype=torch.int64)
    l1_suppkey_t = torch.as_tensor(l1["l_suppkey"].to_cupy(), dtype=torch.int64)
    l1_late_t = torch.as_tensor(l1["late"].to_cupy(), dtype=torch.bool)
    supp_ids_t = torch.as_tensor(l1["supp_id"].to_cupy(), dtype=torch.int64)

    lo_orderkeys_t = torch.as_tensor(agg["l_orderkey"].to_cupy(), dtype=torch.int64)
    lo_distinct_supp_t = torch.as_tensor(agg["distinct_supp"].to_cupy(), dtype=torch.int32)
    lo_late_distinct_supp_t = torch.as_tensor(agg["late_distinct_supp"].to_cupy(), dtype=torch.int32)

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

    result = cudf.DataFrame({
        "s_name": supp_n["s_name"].iloc[cudf.Series(supp_idx_t.cpu())].reset_index(drop=True),
        "numwait": cudf.Series(counts_t.cpu()),
    })
    result = result[result["numwait"] > 0]
    result = result.sort_values(["numwait", "s_name"], ascending=[False, True]).head(100).reset_index(drop=True)
    return result
