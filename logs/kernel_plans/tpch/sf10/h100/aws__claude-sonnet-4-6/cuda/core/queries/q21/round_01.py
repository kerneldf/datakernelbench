import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <stdio.h>

#define BLOCK_SIZE 1024

// Kernel 1: For each l1 row, do searchsorted (binary search) into lo_orderkeys,
// then apply all predicates and write a per-row supplier index (-1 if masked out).
// This fuses: binary search + predicate evaluation + output compaction prep.
__global__ void q21_filter_kernel(
    const int64_t* __restrict__ l1_orderkey,
    const int64_t* __restrict__ l1_late,         // bool as int8, cast to int64 for simplicity
    const int64_t* __restrict__ supp_ids,
    const int64_t* __restrict__ lo_orderkeys,
    const int64_t* __restrict__ lo_distinct_supp,
    const int64_t* __restrict__ lo_late_distinct_supp,
    int64_t n_l1,
    int64_t n_lo,
    int64_t* __restrict__ out_supp_ids  // -1 if filtered, else supp_id
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_l1) return;

    int64_t ok = l1_orderkey[idx];
    int64_t late = l1_late[idx];
    int64_t sid = supp_ids[idx];

    // Fast early exit
    if (!late || sid < 0) {
        out_supp_ids[idx] = -1;
        return;
    }

    // Binary search for ok in lo_orderkeys
    int64_t lo = 0, hi = n_lo - 1, pos = -1;
    while (lo <= hi) {
        int64_t mid = (lo + hi) >> 1;
        int64_t val = lo_orderkeys[mid];
        if (val == ok) { pos = mid; break; }
        else if (val < ok) lo = mid + 1;
        else hi = mid - 1;
    }

    if (pos < 0) {
        out_supp_ids[idx] = -1;
        return;
    }

    int64_t ds = lo_distinct_supp[pos];
    int64_t lds = lo_late_distinct_supp[pos];

    // EXISTS: another supplier for this order
    bool exists_other = (ds >= 2);
    // NOT EXISTS: no other late supplier (l1 is late, so only l1 can be the late one -> lds <= 1)
    bool not_exists_other_late = (lds <= 1);

    if (exists_other && not_exists_other_late) {
        out_supp_ids[idx] = sid;
    } else {
        out_supp_ids[idx] = -1;
    }
}

// Kernel 2: scatter-add counts per supplier using block-level batching.
// We use atomicAdd on int64 counts array. For TPC-H scale 10, num_suppliers ~407 for
// Saudi Arabia, so the counts array is tiny. We do one atomicAdd per qualifying row.
// Since selectivity is low after all filters, this is fine.
__global__ void q21_count_kernel(
    const int64_t* __restrict__ filtered_supp_ids,
    int64_t n_l1,
    int64_t* __restrict__ counts,
    int64_t num_suppliers
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_l1) return;

    int64_t sid = filtered_supp_ids[idx];
    if (sid >= 0 && sid < num_suppliers) {
        atomicAdd((unsigned long long*)&counts[sid], 1ULL);
    }
}

// Combined launcher: runs both kernels, returns counts tensor
torch::Tensor q21_launcher(
    torch::Tensor l1_orderkey,
    torch::Tensor l1_late,
    torch::Tensor supp_ids,
    torch::Tensor lo_orderkeys,
    torch::Tensor lo_distinct_supp,
    torch::Tensor lo_late_distinct_supp,
    int64_t num_suppliers
) {
    TORCH_CHECK(l1_orderkey.is_cuda(), "l1_orderkey must be CUDA");
    TORCH_CHECK(l1_orderkey.scalar_type() == torch::kInt64, "l1_orderkey must be int64");
    TORCH_CHECK(l1_late.scalar_type() == torch::kInt64, "l1_late must be int64");
    TORCH_CHECK(supp_ids.scalar_type() == torch::kInt64, "supp_ids must be int64");

    l1_orderkey = l1_orderkey.contiguous();
    l1_late = l1_late.contiguous();
    supp_ids = supp_ids.contiguous();
    lo_orderkeys = lo_orderkeys.contiguous();
    lo_distinct_supp = lo_distinct_supp.contiguous();
    lo_late_distinct_supp = lo_late_distinct_supp.contiguous();

    int64_t n_l1 = l1_orderkey.numel();
    int64_t n_lo = lo_orderkeys.numel();

    // Temp buffer for per-row filtered supplier ids
    auto filtered_supp_ids = torch::empty({n_l1}, torch::TensorOptions().dtype(torch::kInt64).device(l1_orderkey.device()));

    // Kernel 1: filter
    int blocks1 = (int)((n_l1 + BLOCK_SIZE - 1) / BLOCK_SIZE);
    q21_filter_kernel<<<blocks1, BLOCK_SIZE>>>(
        l1_orderkey.data_ptr<int64_t>(),
        l1_late.data_ptr<int64_t>(),
        supp_ids.data_ptr<int64_t>(),
        lo_orderkeys.data_ptr<int64_t>(),
        lo_distinct_supp.data_ptr<int64_t>(),
        lo_late_distinct_supp.data_ptr<int64_t>(),
        n_l1, n_lo,
        filtered_supp_ids.data_ptr<int64_t>()
    );

    // Kernel 2: count
    auto counts = torch::zeros({num_suppliers}, torch::TensorOptions().dtype(torch::kInt64).device(l1_orderkey.device()));
    int blocks2 = (int)((n_l1 + BLOCK_SIZE - 1) / BLOCK_SIZE);
    q21_count_kernel<<<blocks2, BLOCK_SIZE>>>(
        filtered_supp_ids.data_ptr<int64_t>(),
        n_l1,
        counts.data_ptr<int64_t>(),
        num_suppliers
    );

    return counts;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q21_launcher", &q21_launcher, "TPC-H Q21 fused filter+count (CUDA)");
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


def _query_core(
    l1_orderkey: torch.Tensor,
    l1_suppkey: torch.Tensor,
    l1_late: torch.Tensor,  # bool: receiptdate > commitdate
    supp_ids: torch.Tensor,  # per-l1 row: supplier index (into s_name list) or -1
    # Aggregated per-orderkey stats from full lineitem (l2/l3 semantics)
    lo_orderkeys: torch.Tensor,        # unique orderkeys sorted
    lo_distinct_supp: torch.Tensor,    # number of distinct suppliers per orderkey
    lo_late_distinct_supp: torch.Tensor,  # number of distinct suppliers with late receipt per orderkey
    num_suppliers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Fused CUDA hot path for TPC-H Q21.

    What runs where:
    - CUDA kernel 1 (q21_filter_kernel): for each l1 row, binary-searches lo_orderkeys,
      evaluates all predicates (late, exists_other, not_exists_other_late, supp_ids>=0),
      writes filtered supplier id or -1. One fused pass over l1 data.
    - CUDA kernel 2 (q21_count_kernel): scatter-adds 1 into counts[sid] for each
      qualifying row. Selectivity after Q21 filters is very low, so per-row atomics
      to a tiny counts array (few hundred entries) is fast.

    Why faster than reference:
    - Fuses binary search + predicate evaluation into one kernel (no torch.searchsorted
      + multiple index ops as separate kernels).
    - Avoids creating large intermediate boolean/index tensors on HBM.
    - l1_late passed as int64 to avoid extra bool->int casting overhead in kernels.
    - Both kernels are memory-bandwidth-bound; coalesced 1D access pattern.
    """
    # Convert bool to int64 for CUDA kernel
    l1_late_i64 = l1_late.to(torch.int64)
    supp_ids_i64 = supp_ids.to(torch.int64)
    lo_distinct_supp_i64 = lo_distinct_supp.to(torch.int64)
    lo_late_distinct_supp_i64 = lo_late_distinct_supp.to(torch.int64)

    counts = _EXT.q21_launcher(
        l1_orderkey,
        l1_late_i64,
        supp_ids_i64,
        lo_orderkeys,
        lo_distinct_supp_i64,
        lo_late_distinct_supp_i64,
        int(num_suppliers),
    )

    return torch.arange(num_suppliers, device=counts.device), counts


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
