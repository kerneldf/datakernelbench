import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cstdint>

#define BLOCK_SIZE 1024

// Kernel 1: For each lineitem row (in the "l1" set: supplier in nation + orders_f),
// look up per-orderkey stats via binary search, apply the Q21 predicate, and
// scatter-add 1 to the supplier's count.
// 
// Predicate:
//   l1_late[i] == 1
//   AND distinct_supp[orderkey] >= 2
//   AND late_distinct_supp[orderkey] <= 1
//   AND supp_id[i] >= 0
//
// Uses block-level reduction into shared memory, then one atomicAdd per block per supplier.
// Since num_suppliers is small (~few hundred for one nation), this is safe.

__device__ int64_t binary_search_sorted(
    const int64_t* __restrict__ arr,
    int64_t val,
    int64_t n
) {
    int64_t lo = 0, hi = n - 1;
    while (lo <= hi) {
        int64_t mid = (lo + hi) >> 1;
        int64_t v = arr[mid];
        if (v == val) return mid;
        else if (v < val) lo = mid + 1;
        else hi = mid - 1;
    }
    return -1; // not found
}

__global__ void q21_scatter_counts(
    const int64_t* __restrict__ l1_orderkey,
    const int8_t*  __restrict__ l1_late,
    const int32_t* __restrict__ l1_suppid,
    const int64_t* __restrict__ lo_orderkeys,
    const int32_t* __restrict__ lo_distinct_supp,
    const int32_t* __restrict__ lo_late_distinct_supp,
    int64_t  n_l1,
    int64_t  n_lo,
    int64_t  num_suppliers,
    int64_t* __restrict__ counts   // size = num_suppliers
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;

    int32_t my_supp = -1;
    if (idx < n_l1) {
        int8_t late = l1_late[idx];
        int32_t sid = l1_suppid[idx];
        if (late == 1 && sid >= 0) {
            int64_t ok = l1_orderkey[idx];
            int64_t pos = binary_search_sorted(lo_orderkeys, ok, n_lo);
            if (pos >= 0) {
                int32_t ds  = lo_distinct_supp[pos];
                int32_t lds = lo_late_distinct_supp[pos];
                if (ds >= 2 && lds <= 1) {
                    my_supp = sid;
                }
            }
        }
    }

    // We can't easily do a block reduction for a variable target index,
    // so use atomicAdd directly (num_suppliers is small, contention is low)
    if (my_supp >= 0 && my_supp < (int32_t)num_suppliers) {
        atomicAdd((unsigned long long*)&counts[my_supp], (unsigned long long)1);
    }
}

// Kernel 2: Fused per-orderkey aggregation kernel.
// Given full lineitem (orders_f filtered) rows with (orderkey, suppkey, late flag),
// compute per-orderkey:
//   - distinct_supp count
//   - late_distinct_supp count
// This is done in two passes:
//   Pass 1: sort by orderkey (done on CPU via cuDF), then scan to count.
//
// Actually, we'll do the aggregation on the GPU using atomic ops into a hash table
// for distinct counting, but since orderkeys can be large we use a sorted approach.
//
// For the full pipeline, we keep cuDF for the aggregation steps (they're efficient)
// and only move the hot predicate loop to CUDA.
// 
// So this file only contains q21_scatter_counts.

torch::Tensor q21_launcher(
    torch::Tensor l1_orderkey,         // int64, sorted (same as lo_orderkeys domain)
    torch::Tensor l1_late,             // int8
    torch::Tensor l1_suppid,           // int32
    torch::Tensor lo_orderkeys,        // int64, sorted unique
    torch::Tensor lo_distinct_supp,    // int32
    torch::Tensor lo_late_distinct_supp, // int32
    int64_t num_suppliers
) {
    TORCH_CHECK(l1_orderkey.is_cuda(), "l1_orderkey must be CUDA");
    TORCH_CHECK(lo_orderkeys.is_cuda(), "lo_orderkeys must be CUDA");
    TORCH_CHECK(num_suppliers > 0, "num_suppliers must be > 0");

    l1_orderkey          = l1_orderkey.contiguous();
    l1_late              = l1_late.contiguous();
    l1_suppid            = l1_suppid.contiguous();
    lo_orderkeys         = lo_orderkeys.contiguous();
    lo_distinct_supp     = lo_distinct_supp.contiguous();
    lo_late_distinct_supp = lo_late_distinct_supp.contiguous();

    int64_t n_l1 = l1_orderkey.numel();
    int64_t n_lo = lo_orderkeys.numel();

    auto counts = torch::zeros({num_suppliers}, 
        torch::TensorOptions().dtype(torch::kInt64).device(l1_orderkey.device()));

    if (n_l1 == 0) return counts;

    int blocks = (int)((n_l1 + BLOCK_SIZE - 1) / BLOCK_SIZE);

    q21_scatter_counts<<<blocks, BLOCK_SIZE>>>(
        l1_orderkey.data_ptr<int64_t>(),
        l1_late.data_ptr<int8_t>(),
        l1_suppid.data_ptr<int32_t>(),
        lo_orderkeys.data_ptr<int64_t>(),
        lo_distinct_supp.data_ptr<int32_t>(),
        lo_late_distinct_supp.data_ptr<int32_t>(),
        n_l1,
        n_lo,
        num_suppliers,
        counts.data_ptr<int64_t>()
    );

    return counts;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q21_launcher", &q21_launcher, "TPC-H Q21 scatter counts (CUDA)");
}
'''


def _load_cuda() -> object:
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
    l1_suppkey: torch.Tensor,
    l1_late: torch.Tensor,
    supp_ids: torch.Tensor,
    lo_orderkeys: torch.Tensor,
    lo_distinct_supp: torch.Tensor,
    lo_late_distinct_supp: torch.Tensor,
    num_suppliers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Hot path: for each l1 row apply Q21 predicate via binary search into sorted
    per-orderkey stats, then scatter-add 1 to the matching supplier's count.
    Runs entirely in CUDA (one kernel launch).
    Returns (supplier_indices_0..N-1, counts_per_supplier).
    """
    # Convert late bool -> int8 for CUDA kernel
    l1_late_i8 = l1_late.to(torch.int8)
    supp_ids_i32 = supp_ids.to(torch.int32)
    lo_dist_i32 = lo_distinct_supp.to(torch.int32)
    lo_late_i32 = lo_late_distinct_supp.to(torch.int32)

    counts = _EXT.q21_launcher(
        l1_orderkey,
        l1_late_i8,
        supp_ids_i32,
        lo_orderkeys,
        lo_dist_i32,
        lo_late_i32,
        int(num_suppliers),
    )
    return torch.arange(num_suppliers, device=counts.device, dtype=torch.int64), counts


def run_query(
    tables: dict[str, cudf.DataFrame],
    nation_name: str = "SAUDI ARABIA",
    orderstatus: str = "F",
) -> cudf.DataFrame:
    """
    SQL: TPC-H Q21 — Suppliers Who Kept Orders Waiting.

    SELECT s_name, count(*) AS numwait
    FROM supplier, lineitem l1, orders, nation
    WHERE s_suppkey = l1.l_suppkey
      AND o_orderkey = l1.l_orderkey
      AND o_orderstatus = 'F'
      AND l1.l_receiptdate > l1.l_commitdate
      AND EXISTS (
            SELECT * FROM lineitem l2
            WHERE l2.l_orderkey = l1.l_orderkey
              AND l2.l_suppkey <> l1.l_suppkey)
      AND NOT EXISTS (
            SELECT * FROM lineitem l3
            WHERE l3.l_orderkey = l1.l_orderkey
              AND l3.l_suppkey <> l1.l_suppkey
              AND l3.l_receiptdate > l3.l_commitdate)
      AND s_nationkey = n_nationkey
      AND n_name = 'SAUDI ARABIA'
    GROUP BY s_name
    ORDER BY numwait DESC, s_name
    LIMIT 100;

    Description:
      - cuDF handles joins (supplier->nation, lineitem->orders, distinct-supp aggregation).
      - The hot predicate loop (EXISTS / NOT EXISTS logic via per-orderkey stats +
        per-l1-row scatter) is a fused CUDA kernel: one pass over l1 rows, binary
        search into sorted orderkey stats, atomicAdd to supplier count.
      - Avoids multiple cuDF groupby passes on the predicate; the CUDA kernel is
        memory-bound (few FLOPs per byte) and benefits from coalesced reads +
        H100's 3.35 TB/s HBM3 bandwidth.

    Params:
      nation_name (str): Nation name filter (default 'SAUDI ARABIA').
      orderstatus (str): Order status filter (default 'F').
    """
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders   = tables["orders"]
    df_nation   = tables["nation"]

    # ── 1. Nation → supplier mapping ──────────────────────────────────────────
    nation_f = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supp_n = df_supplier.merge(nation_f, left_on="s_nationkey", right_on="n_nationkey")
    supp_n = supp_n[["s_suppkey", "s_name"]].sort_values("s_name").reset_index(drop=True)
    num_suppliers = len(supp_n)
    supp_n["supp_id"] = cudf.Series(range(num_suppliers), dtype="int32")

    # ── 2. Orders filter ──────────────────────────────────────────────────────
    orders_f = df_orders[df_orders["o_orderstatus"] == orderstatus][["o_orderkey"]]

    # ── 3. Per-orderkey aggregates (cuDF, over full lineitem ∩ orders_f) ──────
    # Keep only the columns we need
    li_cols = df_lineitem[["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]]
    li_all = li_cols.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")

    # distinct suppliers per orderkey
    distinct_supp = (
        li_all[["l_orderkey", "l_suppkey"]]
        .drop_duplicates()
        .groupby("l_orderkey", sort=True)
        .size()
        .reset_index()
    )
    distinct_supp.columns = ["l_orderkey", "distinct_supp"]

    # distinct late suppliers per orderkey
    li_all_late_mask = li_all["l_receiptdate"] > li_all["l_commitdate"]
    late_rows = li_all[li_all_late_mask][["l_orderkey", "l_suppkey"]].drop_duplicates()
    late_distinct = (
        late_rows.groupby("l_orderkey", sort=True)
        .size()
        .reset_index()
    )
    late_distinct.columns = ["l_orderkey", "late_distinct_supp"]

    agg = distinct_supp.merge(late_distinct, on="l_orderkey", how="left")
    agg["late_distinct_supp"] = agg["late_distinct_supp"].fillna(0).astype("int32")
    agg["distinct_supp"] = agg["distinct_supp"].astype("int32")
    agg = agg.sort_values("l_orderkey").reset_index(drop=True)

    # ── 4. l1 rows: supplier ∩ orders_f ───────────────────────────────────────
    l1 = li_cols.merge(supp_n, left_on="l_suppkey", right_on="s_suppkey")
    l1 = l1.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")
    l1["late"] = (l1["l_receiptdate"] > l1["l_commitdate"]).astype("bool")

    # ── 5. To GPU tensors ─────────────────────────────────────────────────────
    l1_orderkey_t = torch.as_tensor(l1["l_orderkey"].to_cupy(), dtype=torch.int64)
    l1_suppkey_t  = torch.as_tensor(l1["l_suppkey"].to_cupy(),  dtype=torch.int64)
    l1_late_t     = torch.as_tensor(l1["late"].to_cupy(),       dtype=torch.bool)
    supp_ids_t    = torch.as_tensor(l1["supp_id"].to_cupy(),    dtype=torch.int64)

    lo_orderkeys_t        = torch.as_tensor(agg["l_orderkey"].to_cupy(),          dtype=torch.int64)
    lo_distinct_supp_t    = torch.as_tensor(agg["distinct_supp"].to_cupy(),       dtype=torch.int64)
    lo_late_distinct_supp_t = torch.as_tensor(agg["late_distinct_supp"].to_cupy(), dtype=torch.int64)

    # ── 6. CUDA hot path ──────────────────────────────────────────────────────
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

    # ── 7. Build result DataFrame ─────────────────────────────────────────────
    counts_series = cudf.Series(counts_t)
    # supp_idx_t is 0..num_suppliers-1, so supp_n is already aligned
    result = cudf.DataFrame({
        "s_name":   supp_n["s_name"].reset_index(drop=True),
        "numwait":  counts_series,
    })
    result = result[result["numwait"] > 0]
    result = (
        result
        .sort_values(["numwait", "s_name"], ascending=[False, True])
        .head(100)
        .reset_index(drop=True)
    )
    return result
