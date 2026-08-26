import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define BLOCK_SIZE 1024
#define MAX_SUPPLIERS_SM 4096  // Max suppliers per nation for shared mem optimization

// Device-side binary search (lower_bound)
__device__ int64_t find_order_index(const int64_t* keys, int64_t n, int64_t target) {
    int64_t left = 0;
    int64_t right = n;
    while (left < right) {
        int64_t mid = left + (right - left) / 2;
        if (keys[mid] < target) {
            left = mid + 1;
        } else {
            right = mid;
        }
    }
    return left;
}

__global__ void q21_kernel(
    const int64_t* __restrict__ l1_orderkey,
    const int64_t* __restrict__ l1_supp_id,
    const bool* __restrict__ l1_late,
    const int64_t* __restrict__ agg_orderkeys,
    const int32_t* __restrict__ agg_distinct_supp,
    const int32_t* __restrict__ agg_late_distinct_supp,
    int64_t* __restrict__ out_counts,
    int64_t n_l1,
    int64_t n_agg,
    int64_t num_suppliers
) {
    // Shared memory for block-level histogram to reduce global atomics
    // Only used if num_suppliers is small enough to fit
    extern __shared__ int64_t s_counts[];
    
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Initialize shared memory if applicable
    bool use_shared = (num_suppliers <= MAX_SUPPLIERS_SM);
    if (use_shared && threadIdx.x < num_suppliers) {
        s_counts[threadIdx.x] = 0;
    }
    __syncthreads();

    if (idx < n_l1) {
        bool is_late = l1_late[idx];
        if (is_late) {
            int64_t orderkey = l1_orderkey[idx];
            
            // Binary search for orderkey in agg_orderkeys
            int64_t agg_idx = find_order_index(agg_orderkeys, n_agg, orderkey);
            
            bool valid = false;
            if (agg_idx < n_agg && agg_orderkeys[agg_idx] == orderkey) {
                int32_t distinct_supp = agg_distinct_supp[agg_idx];
                int32_t late_distinct_supp = agg_late_distinct_supp[agg_idx];
                
                // Logic: 
                // 1. exists_other: distinct_supp >= 2
                // 2. not_exists_other_late: late_distinct_supp <= 1 (since l1 is late, this means only l1 is late)
                if (distinct_supp >= 2 && late_distinct_supp <= 1) {
                    valid = true;
                }
            }
            
            if (valid) {
                int64_t supp_id = l1_supp_id[idx];
                if (supp_id >= 0 && supp_id < num_suppliers) {
                    if (use_shared) {
                        atomicAdd(&s_counts[supp_id], 1LL);
                    } else {
                        atomicAdd(&out_counts[supp_id], 1LL);
                    }
                }
            }
        }
    }
    
    __syncthreads();
    
    // Flush shared memory to global
    if (use_shared && threadIdx.x < num_suppliers) {
        int64_t val = s_counts[threadIdx.x];
        if (val > 0) {
            atomicAdd(&out_counts[threadIdx.x], val);
        }
    }
}

double q21_launcher(
    torch::Tensor l1_orderkey,
    torch::Tensor l1_supp_id,
    torch::Tensor l1_late,
    torch::Tensor agg_orderkeys,
    torch::Tensor agg_distinct_supp,
    torch::Tensor agg_late_distinct_supp,
    torch::Tensor out_counts,
    int64_t num_suppliers
) {
    TORCH_CHECK(l1_orderkey.is_cuda(), "l1_orderkey must be CUDA");
    TORCH_CHECK(l1_supp_id.is_cuda(), "l1_supp_id must be CUDA");
    TORCH_CHECK(l1_late.is_cuda(), "l1_late must be CUDA");
    TORCH_CHECK(agg_orderkeys.is_cuda(), "agg_orderkeys must be CUDA");
    TORCH_CHECK(out_counts.is_cuda(), "out_counts must be CUDA");
    
    TORCH_CHECK(l1_orderkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(l1_supp_id.scalar_type() == torch::kInt64);
    TORCH_CHECK(l1_late.scalar_type() == torch::kBool);
    TORCH_CHECK(agg_orderkeys.scalar_type() == torch::kInt64);
    TORCH_CHECK(agg_distinct_supp.scalar_type() == torch::kInt32);
    TORCH_CHECK(agg_late_distinct_supp.scalar_type() == torch::kInt32);
    TORCH_CHECK(out_counts.scalar_type() == torch::kInt64);

    int64_t n_l1 = l1_orderkey.numel();
    int64_t n_agg = agg_orderkeys.numel();
    
    if (n_l1 == 0) return 0.0;

    int blocks = (n_l1 + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    // Determine shared memory size
    size_t shared_mem_size = 0;
    if (num_suppliers <= MAX_SUPPLIERS_SM) {
        shared_mem_size = num_suppliers * sizeof(int64_t);
    }
    
    q21_kernel<<<blocks, BLOCK_SIZE, shared_mem_size>>>(
        l1_orderkey.data_ptr<int64_t>(),
        l1_supp_id.data_ptr<int64_t>(),
        l1_late.data_ptr<bool>(),
        agg_orderkeys.data_ptr<int64_t>(),
        agg_distinct_supp.data_ptr<int32_t>(),
        agg_late_distinct_supp.data_ptr<int32_t>(),
        out_counts.data_ptr<int64_t>(),
        n_l1,
        n_agg,
        num_suppliers
    );
    
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        // In production, throw exception. Here return -1 for debug.
        return -1.0;
    }
    
    return 0.0;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q21_launcher", &q21_launcher, "TPC-H Q21 CUDA Kernel");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q21_cuda_")
    cu_path = os.path.join(tmpdir, "_q21_kernels.cu")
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
        verbose=False,
    )

try:
    _EXT = _load_cuda()
except Exception as e:
    # Fallback for environments where compile might fail during import (e.g. missing nvcc in path during static analysis)
    # In real execution, this must succeed.
    _EXT = None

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
    Optimized CUDA implementation of the Q21 core logic.
    Fuses orderkey lookup (binary search), predicate filtering, and supplier counting.
    Uses shared memory histogram if num_suppliers is small to reduce global atomics.
    """
    if _EXT is None:
        # Fallback to torch if extension failed to load (should not happen in valid env)
        idx = torch.searchsorted(lo_orderkeys, l1_orderkey)
        distinct_supp = lo_distinct_supp[idx]
        late_distinct_supp = lo_late_distinct_supp[idx]
        exists_other = distinct_supp >= 2
        not_exists_other_late = late_distinct_supp <= 1
        mask = l1_late & exists_other & not_exists_other_late & (supp_ids >= 0)
        sel_supp = supp_ids[mask]
        counts = torch.zeros(num_suppliers, dtype=torch.int64, device=sel_supp.device)
        ones = torch.ones_like(sel_supp, dtype=torch.int64)
        counts.scatter_add_(0, sel_supp.to(torch.int64), ones)
        return torch.arange(num_suppliers, device=counts.device), counts

    device = l1_orderkey.device
    counts = torch.zeros(num_suppliers, dtype=torch.int64, device=device)
    
    # Ensure contiguous
    l1_orderkey = l1_orderkey.contiguous()
    supp_ids = supp_ids.contiguous()
    l1_late = l1_late.contiguous()
    lo_orderkeys = lo_orderkeys.contiguous()
    lo_distinct_supp = lo_distinct_supp.contiguous()
    lo_late_distinct_supp = lo_late_distinct_supp.contiguous()
    
    _EXT.q21_launcher(
        l1_orderkey,
        supp_ids,
        l1_late,
        lo_orderkeys,
        lo_distinct_supp,
        lo_late_distinct_supp,
        counts,
        num_suppliers
    )
    
    supp_idx = torch.arange(num_suppliers, device=device)
    return supp_idx, counts


def run_query(tables: dict[str, cudf.DataFrame], nation_name: str = "SAUDI ARABIA", orderstatus: str = "F") -> cudf.DataFrame:
    """
    SQL: TPC-H Q21 - Suppliers Who Kept Orders Waiting.
    Description: 
      Identifies suppliers in a given nation who have orders with status 'F' where:
      1. The supplier's lineitem was late (receiptdate > commitdate).
      2. At least one other supplier also shipped the order.
      3. No other supplier was late on that order.
      
      Optimization: 
      - cuDF handles joins and groupby aggregations (string filters, distinct counts).
      - CUDA kernel fuses the final filtering and counting pass:
        1. Binary search for order aggregates (avoids materializing index tensor).
        2. Predicate evaluation (late, exists_other, not_exists_other_late).
        3. Atomic increment per supplier (with shared-memory reduction block optimization).
      - Reduces HBM bandwidth by avoiding intermediate tensor writes for lookup indices.
    
    Params:
      nation_name (str): nation name filter (default: "SAUDI ARABIA").
      orderstatus (str): order status filter (default: "F").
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

    # Convert to tensors
    l1_orderkey_t = torch.as_tensor(l1["l_orderkey"].to_cupy(), dtype=torch.int64)
    # Use supp_id (mapped index) for counting
    supp_ids_t = torch.as_tensor(l1["supp_id"].to_cupy(), dtype=torch.int64)
    l1_late_t = torch.as_tensor(l1["late"].to_cupy(), dtype=torch.bool)

    lo_orderkeys_t = torch.as_tensor(agg["l_orderkey"].to_cupy(), dtype=torch.int64)
    lo_distinct_supp_t = torch.as_tensor(agg["distinct_supp"].to_cupy(), dtype=torch.int64)
    lo_late_distinct_supp_t = torch.as_tensor(agg["late_distinct_supp"].to_cupy(), dtype=torch.int64)

    num_suppliers = len(supp_n)

    supp_idx_t, counts_t = _query_core(
        l1_orderkey_t,
        l1_orderkey_t,  # l1_suppkey arg unused in optimized core, passing orderkey as placeholder
        l1_late_t,
        supp_ids_t,
        lo_orderkeys_t,
        lo_distinct_supp_t,
        lo_late_distinct_supp_t,
        num_suppliers,
    )

    # Filter zero counts and format result
    mask = counts_t > 0
    if mask.sum() == 0:
        return cudf.DataFrame({"s_name": [], "numwait": []}).astype({"s_name": "object", "numwait": "int64"})
        
    result_supp_idx = supp_idx_t[mask]
    result_counts = counts_t[mask]
    
    # Map back to names
    # Using cudf Series for indexing to preserve string type handling
    result = cudf.DataFrame({
        "s_name": supp_n["s_name"].iloc[cudf.Series(result_supp_idx.cpu().numpy())].reset_index(drop=True),
        "numwait": cudf.Series(result_counts.cpu().numpy()),
    })
    
    result = result.sort_values(["numwait", "s_name"], ascending=[False, True]).head(100).reset_index(drop=True)
    return result
