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

// Simplified kernel: only does filtering and counting
// All lookups done on host side (PyTorch searchsorted is fast)
__global__ void q21_count_kernel(
    const bool* __restrict__ l1_late,
    const int32_t* __restrict__ distinct_supp,
    const int32_t* __restrict__ late_distinct_supp,
    const int64_t* __restrict__ supp_ids,
    int64_t* __restrict__ out_counts,
    int64_t n_rows,
    int64_t num_suppliers
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n_rows) {
        // Check if this row qualifies
        bool is_late = l1_late[idx];
        if (is_late) {
            int32_t d_supp = distinct_supp[idx];
            int32_t ld_supp = late_distinct_supp[idx];
            
            // EXISTS: another supplier exists (distinct_supp >= 2)
            // NOT EXISTS: no other late supplier (late_distinct_supp <= 1, and l1 is late)
            if (d_supp >= 2 && ld_supp <= 1) {
                int64_t supp_id = supp_ids[idx];
                if (supp_id >= 0 && supp_id < num_suppliers) {
                    atomicAdd(&out_counts[supp_id], 1LL);
                }
            }
        }
    }
}

// Optimized version with shared memory reduction for small num_suppliers
__global__ void q21_count_kernel_shared(
    const bool* __restrict__ l1_late,
    const int32_t* __restrict__ distinct_supp,
    const int32_t* __restrict__ late_distinct_supp,
    const int64_t* __restrict__ supp_ids,
    int64_t* __restrict__ out_counts,
    int64_t n_rows,
    int64_t num_suppliers
) {
    extern __shared__ int64_t s_counts[];
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Initialize shared memory
    if (threadIdx.x < num_suppliers) {
        s_counts[threadIdx.x] = 0;
    }
    __syncthreads();
    
    if (idx < n_rows) {
        bool is_late = l1_late[idx];
        if (is_late) {
            int32_t d_supp = distinct_supp[idx];
            int32_t ld_supp = late_distinct_supp[idx];
            
            if (d_supp >= 2 && ld_supp <= 1) {
                int64_t supp_id = supp_ids[idx];
                if (supp_id >= 0 && supp_id < num_suppliers) {
                    atomicAdd(&s_counts[supp_id], 1LL);
                }
            }
        }
    }
    
    __syncthreads();
    
    // Flush to global memory
    if (threadIdx.x < num_suppliers) {
        int64_t val = s_counts[threadIdx.x];
        if (val > 0) {
            atomicAdd(&out_counts[threadIdx.x], val);
        }
    }
}

double q21_launcher(
    torch::Tensor l1_late,
    torch::Tensor distinct_supp,
    torch::Tensor late_distinct_supp,
    torch::Tensor supp_ids,
    torch::Tensor out_counts,
    int64_t num_suppliers
) {
    TORCH_CHECK(l1_late.is_cuda(), "l1_late must be CUDA");
    TORCH_CHECK(distinct_supp.is_cuda(), "distinct_supp must be CUDA");
    TORCH_CHECK(late_distinct_supp.is_cuda(), "late_distinct_supp must be CUDA");
    TORCH_CHECK(supp_ids.is_cuda(), "supp_ids must be CUDA");
    TORCH_CHECK(out_counts.is_cuda(), "out_counts must be CUDA");
    
    TORCH_CHECK(l1_late.scalar_type() == torch::kBool);
    TORCH_CHECK(distinct_supp.scalar_type() == torch::kInt32);
    TORCH_CHECK(late_distinct_supp.scalar_type() == torch::kInt32);
    TORCH_CHECK(supp_ids.scalar_type() == torch::kInt64);
    TORCH_CHECK(out_counts.scalar_type() == torch::kInt64);

    int64_t n_rows = l1_late.numel();
    
    if (n_rows == 0) return 0.0;

    int blocks = (n_rows + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    // Use shared memory optimization for small num_suppliers
    // Shared mem limit is typically 48KB-164KB, 4096 suppliers * 8 bytes = 32KB
    bool use_shared = (num_suppliers <= 4096);
    size_t shared_mem_size = use_shared ? (num_suppliers * sizeof(int64_t)) : 0;
    
    if (use_shared) {
        q21_count_kernel_shared<<<blocks, BLOCK_SIZE, shared_mem_size>>>(
            l1_late.data_ptr<bool>(),
            distinct_supp.data_ptr<int32_t>(),
            late_distinct_supp.data_ptr<int32_t>(),
            supp_ids.data_ptr<int64_t>(),
            out_counts.data_ptr<int64_t>(),
            n_rows,
            num_suppliers
        );
    } else {
        q21_count_kernel<<<blocks, BLOCK_SIZE>>>(
            l1_late.data_ptr<bool>(),
            distinct_supp.data_ptr<int32_t>(),
            late_distinct_supp.data_ptr<int32_t>(),
            supp_ids.data_ptr<int64_t>(),
            out_counts.data_ptr<int64_t>(),
            n_rows,
            num_suppliers
        );
    }
    
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return -1.0;
    }
    
    return 0.0;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q21_launcher", &q21_launcher, "TPC-H Q21 CUDA Counting Kernel");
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
        extra_cuda_cflags=["-O3", "-arch=sm_90", "--use_fast_math"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )

try:
    _EXT = _load_cuda()
except Exception:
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
    Optimized CUDA implementation of Q21 core logic.
    
    Strategy:
    - Use PyTorch's optimized searchsorted for orderkey lookup (already fast)
    - CUDA kernel fuses: predicate filtering + supplier counting
    - Shared memory reduction for small supplier counts to reduce global atomics
    - Avoids binary search in CUDA (PyTorch searchsorted is faster)
    """
    device = l1_orderkey.device
    
    # Use PyTorch searchsorted (highly optimized)
    idx = torch.searchsorted(lo_orderkeys, l1_orderkey)
    idx = idx.clamp(max=len(lo_orderkeys) - 1)
    
    # Gather looked-up values
    distinct_supp = lo_distinct_supp[idx]
    late_distinct_supp = lo_late_distinct_supp[idx]
    
    # Validate lookup (handle out-of-bounds)
    valid_lookup = (idx < len(lo_orderkeys)) & (lo_orderkeys[idx] == l1_orderkey)
    
    if _EXT is None:
        # Fallback to pure PyTorch
        exists_other = distinct_supp >= 2
        not_exists_other_late = late_distinct_supp <= 1
        mask = l1_late & exists_other & not_exists_other_late & (supp_ids >= 0) & valid_lookup
        sel_supp = supp_ids[mask]
        counts = torch.zeros(num_suppliers, dtype=torch.int64, device=device)
        ones = torch.ones_like(sel_supp, dtype=torch.int64)
        counts.scatter_add_(0, sel_supp.to(torch.int64), ones)
        return torch.arange(num_suppliers, device=device), counts
    
    # Prepare tensors for CUDA kernel
    counts = torch.zeros(num_suppliers, dtype=torch.int64, device=device)
    
    # Ensure contiguous and correct dtypes
    l1_late = l1_late.contiguous()
    distinct_supp = distinct_supp.contiguous().to(torch.int32)
    late_distinct_supp = late_distinct_supp.contiguous().to(torch.int32)
    supp_ids = supp_ids.contiguous()
    
    # Apply valid_lookup mask by zeroing out invalid rows
    # This avoids branching in CUDA kernel
    l1_late = l1_late & valid_lookup
    
    _EXT.q21_launcher(
        l1_late,
        distinct_supp,
        late_distinct_supp,
        supp_ids,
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
      - PyTorch searchsorted for orderkey lookup (highly optimized).
      - CUDA kernel fuses predicate filtering + supplier counting in one pass.
      - Shared memory reduction reduces global atomic contention for small supplier sets.
      - Avoids intermediate tensor materialization for filtered rows.
    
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
    supp_ids_t = torch.as_tensor(l1["supp_id"].to_cupy(), dtype=torch.int64)
    l1_late_t = torch.as_tensor(l1["late"].to_cupy(), dtype=torch.bool)

    lo_orderkeys_t = torch.as_tensor(agg["l_orderkey"].to_cupy(), dtype=torch.int64)
    lo_distinct_supp_t = torch.as_tensor(agg["distinct_supp"].to_cupy(), dtype=torch.int64)
    lo_late_distinct_supp_t = torch.as_tensor(agg["late_distinct_supp"].to_cupy(), dtype=torch.int64)

    num_suppliers = len(supp_n)

    supp_idx_t, counts_t = _query_core(
        l1_orderkey_t,
        l1_orderkey_t,  # l1_suppkey unused in optimized core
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
    result = cudf.DataFrame({
        "s_name": supp_n["s_name"].iloc[cudf.Series(result_supp_idx.cpu().numpy())].reset_index(drop=True),
        "numwait": cudf.Series(result_counts.cpu().numpy()),
    })
    
    result = result.sort_values(["numwait", "s_name"], ascending=[False, True]).head(100).reset_index(drop=True)
    return result
