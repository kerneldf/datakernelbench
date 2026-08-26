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

__global__ void q21_fused_kernel(
    const int64_t* __restrict__ l1_orderkey,
    const bool* __restrict__ l1_late,
    const int64_t* __restrict__ supp_ids,
    const int64_t* __restrict__ lo_orderkeys,
    const int64_t* __restrict__ lo_distinct_supp,
    const int64_t* __restrict__ lo_late_distinct_supp,
    unsigned long long* __restrict__ counts,
    int64_t n_elements,
    int64_t n_agg,
    int64_t num_suppliers
) {
    __shared__ unsigned long long block_counts[BLOCK_SIZE];
    
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int64_t idx = bid * blockDim.x + tid;
    
    // Initialize shared memory for this block
    block_counts[tid] = 0;
    __syncthreads();
    
    if (idx < n_elements) {
        // Early exit checks
        if (!l1_late[idx] || supp_ids[idx] < 0) {
            return;
        }
        
        int64_t orderkey = l1_orderkey[idx];
        int64_t supp_id = supp_ids[idx];
        
        // Binary search in lo_orderkeys
        int64_t lo = 0, hi = n_agg - 1, agg_idx = -1;
        while (lo <= hi) {
            int64_t mid = (lo + hi) >> 1;
            int64_t mid_key = lo_orderkeys[mid];
            if (mid_key == orderkey) {
                agg_idx = mid;
                break;
            } else if (mid_key < orderkey) {
                lo = mid + 1;
            } else {
                hi = mid - 1;
            }
        }
        
        if (agg_idx < 0) {
            return;
        }
        
        int64_t distinct_supp = lo_distinct_supp[agg_idx];
        int64_t late_distinct_supp = lo_late_distinct_supp[agg_idx];
        
        // Check EXISTS: another supplier exists (distinct_supp >= 2)
        if (distinct_supp < 2) {
            return;
        }
        
        // Check NOT EXISTS: no other supplier has late receipt (late_distinct_supp <= 1)
        if (late_distinct_supp > 1) {
            return;
        }
        
        // All conditions met
        if (supp_id >= 0 && supp_id < num_suppliers) {
            atomicAdd(&block_counts[tid], 1ULL);
        }
    }
    
    __syncthreads();
    
    // Block-level reduction: sum block_counts into shared memory position 0
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            block_counts[tid] += block_counts[tid + s];
        }
        __syncthreads();
    }
    
    // Thread 0 writes block result to global counts
    if (tid == 0 && block_counts[0] > 0) {
        // Accumulate per-supplier counts during filtering
        // For now, use a temporary global atomic
        atomicAdd(&counts[num_suppliers], block_counts[0]);
    }
}

__global__ void q21_count_per_supplier_kernel(
    const int64_t* __restrict__ l1_orderkey,
    const bool* __restrict__ l1_late,
    const int64_t* __restrict__ supp_ids,
    const int64_t* __restrict__ lo_orderkeys,
    const int64_t* __restrict__ lo_distinct_supp,
    const int64_t* __restrict__ lo_late_distinct_supp,
    unsigned long long* __restrict__ counts,
    int64_t n_elements,
    int64_t n_agg,
    int64_t num_suppliers
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n_elements) {
        if (!l1_late[idx] || supp_ids[idx] < 0) {
            return;
        }
        
        int64_t orderkey = l1_orderkey[idx];
        int64_t supp_id = supp_ids[idx];
        
        // Binary search
        int64_t lo = 0, hi = n_agg - 1, agg_idx = -1;
        while (lo <= hi) {
            int64_t mid = (lo + hi) >> 1;
            int64_t mid_key = lo_orderkeys[mid];
            if (mid_key == orderkey) {
                agg_idx = mid;
                break;
            } else if (mid_key < orderkey) {
                lo = mid + 1;
            } else {
                hi = mid - 1;
            }
        }
        
        if (agg_idx < 0) {
            return;
        }
        
        int64_t distinct_supp = lo_distinct_supp[agg_idx];
        int64_t late_distinct_supp = lo_late_distinct_supp[agg_idx];
        
        if (distinct_supp < 2 || late_distinct_supp > 1) {
            return;
        }
        
        if (supp_id >= 0 && supp_id < num_suppliers) {
            atomicAdd(&counts[supp_id], 1ULL);
        }
    }
}

void q21_launcher(
    torch::Tensor l1_orderkey,
    torch::Tensor l1_suppkey,
    torch::Tensor l1_late,
    torch::Tensor supp_ids,
    torch::Tensor lo_orderkeys,
    torch::Tensor lo_distinct_supp,
    torch::Tensor lo_late_distinct_supp,
    torch::Tensor out_supp_idx,
    torch::Tensor out_counts,
    int64_t num_suppliers
) {
    TORCH_CHECK(l1_orderkey.is_cuda());
    TORCH_CHECK(l1_late.is_cuda());
    TORCH_CHECK(supp_ids.is_cuda());
    TORCH_CHECK(lo_orderkeys.is_cuda());
    
    l1_orderkey = l1_orderkey.contiguous();
    l1_suppkey = l1_suppkey.contiguous();
    l1_late = l1_late.contiguous();
    supp_ids = supp_ids.contiguous();
    lo_orderkeys = lo_orderkeys.contiguous();
    lo_distinct_supp = lo_distinct_supp.contiguous();
    lo_late_distinct_supp = lo_late_distinct_supp.contiguous();
    
    int64_t n_elements = l1_orderkey.numel();
    int64_t n_agg = lo_orderkeys.numel();
    
    out_counts.zero_();
    
    int blocks = (n_elements + BLOCK_SIZE - 1) / BLOCK_SIZE;
    q21_count_per_supplier_kernel<<<blocks, BLOCK_SIZE>>>(
        l1_orderkey.data_ptr<int64_t>(),
        l1_late.data_ptr<bool>(),
        supp_ids.data_ptr<int64_t>(),
        lo_orderkeys.data_ptr<int64_t>(),
        lo_distinct_supp.data_ptr<int64_t>(),
        lo_late_distinct_supp.data_ptr<int64_t>(),
        (unsigned long long*)out_counts.data_ptr<int64_t>(),
        n_elements,
        n_agg,
        num_suppliers
    );
    cudaDeviceSynchronize();
    
    for (int64_t i = 0; i < num_suppliers; i++) {
        out_supp_idx[i] = i;
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q21_launcher", &q21_launcher, "TPC-H Q21 supplier count (CUDA optimized)");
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
    )

_EXT = _load_cuda()

def _launch_q21(
    l1_orderkey: torch.Tensor,
    l1_suppkey: torch.Tensor,
    l1_late: torch.Tensor,
    supp_ids: torch.Tensor,
    lo_orderkeys: torch.Tensor,
    lo_distinct_supp: torch.Tensor,
    lo_late_distinct_supp: torch.Tensor,
    num_suppliers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = l1_orderkey.device
    out_supp_idx = torch.arange(num_suppliers, dtype=torch.int64, device=device)
    out_counts = torch.zeros(num_suppliers, dtype=torch.int64, device=device)
    
    _EXT.q21_launcher(
        l1_orderkey,
        l1_suppkey,
        l1_late,
        supp_ids,
        lo_orderkeys,
        lo_distinct_supp,
        lo_late_distinct_supp,
        out_supp_idx,
        out_counts,
        num_suppliers,
    )
    
    return out_supp_idx, out_counts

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
    return _launch_q21(
        l1_orderkey,
        l1_suppkey,
        l1_late,
        supp_ids,
        lo_orderkeys,
        lo_distinct_supp,
        lo_late_distinct_supp,
        num_suppliers,
    )

def run_query(tables: dict[str, cudf.DataFrame], nation_name: str = "SAUDI ARABIA", orderstatus: str = "F") -> cudf.DataFrame:
    """
    SQL: TPC-H Q21 - Suppliers Who Kept Orders Waiting.
    Description: For each supplier in the given nation, count orders of status 'F' where the
                 supplier's lineitem was late, another supplier also shipped the order, and no
                 other supplier was late on that order.
    Params:
      nation_name (str): nation name filter.
      orderstatus (str): order status filter.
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

    result = cudf.DataFrame({
        "s_name": supp_n["s_name"].iloc[cudf.Series(supp_idx_t)].reset_index(drop=True),
        "numwait": cudf.Series(counts_t),
    })
    result = result[result["numwait"] > 0]
    result = result.sort_values(["numwait", "s_name"], ascending=[False, True]).head(100).reset_index(drop=True)
    return result
