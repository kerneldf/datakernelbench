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

#define BLOCK_SIZE 512

// ─────────────────────────────────────────────────────────────────────────────
// Kernel: fused Q21 predicate + scatter-count
//
// Each thread handles one l1 row:
//   1. Check l1_late
//   2. Binary-search l1_orderkey in sorted lo_orderkeys
//   3. Check distinct_supp >= 2 AND late_distinct_supp <= 1
//   4. If all pass, atomicAdd to counts[supp_id]
//
// num_suppliers is small (≤ a few hundred per nation), so atomicAdd contention
// is low even without a block-level reduction for variable targets.
//
// For the binary search we use the sorted lo_orderkeys array (already unique).
// ─────────────────────────────────────────────────────────────────────────────

__device__ __forceinline__ int64_t bsearch64(
    const int64_t* __restrict__ arr, int64_t val, int64_t n)
{
    int64_t lo = 0, hi = n - 1;
    while (lo <= hi) {
        int64_t mid = (lo + hi) >> 1;
        int64_t v = arr[mid];
        if (v == val)  return mid;
        if (v < val)   lo = mid + 1;
        else           hi = mid - 1;
    }
    return -1LL;
}

__global__ void q21_kernel(
    const int64_t* __restrict__ l1_orderkey,
    const int8_t*  __restrict__ l1_late,
    const int32_t* __restrict__ l1_suppid,
    const int64_t* __restrict__ lo_orderkeys,
    const int32_t* __restrict__ lo_dist_supp,
    const int32_t* __restrict__ lo_late_dist_supp,
    int64_t  n_l1,
    int64_t  n_lo,
    int64_t  num_suppliers,
    int64_t* __restrict__ counts
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_l1) return;

    if (l1_late[idx] != 1) return;
    int32_t sid = l1_suppid[idx];
    if (sid < 0 || sid >= (int32_t)num_suppliers) return;

    int64_t ok  = l1_orderkey[idx];
    int64_t pos = bsearch64(lo_orderkeys, ok, n_lo);
    if (pos < 0) return;

    int32_t ds  = lo_dist_supp[pos];
    int32_t lds = lo_late_dist_supp[pos];
    if (ds >= 2 && lds <= 1) {
        atomicAdd((unsigned long long*)&counts[sid], 1ULL);
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Kernel: compute per-orderkey distinct-supplier counts in one pass
// Input: l_orderkey_sorted, l_suppkey_sorted (both sorted by orderkey, then
//        suppkey within orderkey), already deduplicated.
//        Segment boundaries known via adjacent-difference on orderkey.
//
// Actually we expose a simpler interface: given sorted (ok, sk) pairs
// (already deduped), produce per-orderkey distinct count via run-length scan.
// Done on CPU via cuDF — this kernel focuses on the hot scatter path.
// ─────────────────────────────────────────────────────────────────────────────

torch::Tensor q21_launcher(
    torch::Tensor l1_orderkey,
    torch::Tensor l1_late,
    torch::Tensor l1_suppid,
    torch::Tensor lo_orderkeys,
    torch::Tensor lo_dist_supp,
    torch::Tensor lo_late_dist_supp,
    int64_t num_suppliers
) {
    TORCH_CHECK(l1_orderkey.is_cuda());
    l1_orderkey       = l1_orderkey.contiguous();
    l1_late           = l1_late.contiguous();
    l1_suppid         = l1_suppid.contiguous();
    lo_orderkeys      = lo_orderkeys.contiguous();
    lo_dist_supp      = lo_dist_supp.contiguous();
    lo_late_dist_supp = lo_late_dist_supp.contiguous();

    int64_t n_l1 = l1_orderkey.numel();
    int64_t n_lo = lo_orderkeys.numel();

    auto counts = torch::zeros({num_suppliers},
        torch::TensorOptions().dtype(torch::kInt64).device(l1_orderkey.device()));

    if (n_l1 == 0 || n_lo == 0) return counts;

    int blocks = (int)((n_l1 + BLOCK_SIZE - 1) / BLOCK_SIZE);
    q21_kernel<<<blocks, BLOCK_SIZE>>>(
        l1_orderkey.data_ptr<int64_t>(),
        l1_late.data_ptr<int8_t>(),
        l1_suppid.data_ptr<int32_t>(),
        lo_orderkeys.data_ptr<int64_t>(),
        lo_dist_supp.data_ptr<int32_t>(),
        lo_late_dist_supp.data_ptr<int32_t>(),
        n_l1, n_lo, num_suppliers,
        counts.data_ptr<int64_t>()
    );
    return counts;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q21_launcher", &q21_launcher, "TPC-H Q21 fused CUDA kernel");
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


def run_query(
    tables: dict[str, cudf.DataFrame],
    nation_name: str = "SAUDI ARABIA",
    orderstatus: str = "F",
) -> cudf.DataFrame:
    """
    SQL: TPC-H Q21 – Suppliers Who Kept Orders Waiting.

    SELECT s_name, count(*) AS numwait
    FROM supplier, lineitem l1, orders, nation
    WHERE s_suppkey = l1.l_suppkey
      AND o_orderkey = l1.l_orderkey
      AND o_orderstatus = 'F'
      AND l1.l_receiptdate > l1.l_commitdate
      AND EXISTS (SELECT * FROM lineitem l2
                  WHERE l2.l_orderkey = l1.l_orderkey
                    AND l2.l_suppkey <> l1.l_suppkey)
      AND NOT EXISTS (SELECT * FROM lineitem l3
                      WHERE l3.l_orderkey = l1.l_orderkey
                        AND l3.l_suppkey <> l1.l_suppkey
                        AND l3.l_receiptdate > l3.l_commitdate)
      AND s_nationkey = n_nationkey
      AND n_name = 'SAUDI ARABIA'
    GROUP BY s_name ORDER BY numwait DESC, s_name LIMIT 100;

    Description:
      cuDF handles all joins and per-orderkey distinct-supplier aggregations
      (small intermediate tables, GPU hash join/groupby).  The hot path —
      iterating over ~millions of l1 rows, binary-searching per-orderkey
      stats, and scatter-counting per supplier — is fused into a single CUDA
      kernel.  This avoids multiple cuDF passes and intermediate allocations
      on the largest table.  Memory-bound scan on H100 (3.35 TB/s HBM3).

    Params:
      nation_name: nation name filter (default 'SAUDI ARABIA').
      orderstatus: order status filter (default 'F').
    """
    df_supplier = tables["supplier"]
    df_lineitem  = tables["lineitem"]
    df_orders    = tables["orders"]
    df_nation    = tables["nation"]

    # ── 1. Nation → supplier (small) ─────────────────────────────────────────
    nation_f = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supp_n = (
        df_supplier
        .merge(nation_f, left_on="s_nationkey", right_on="n_nationkey")
        [["s_suppkey", "s_name"]]
        .sort_values("s_name")
        .reset_index(drop=True)
    )
    num_suppliers = len(supp_n)
    supp_n["supp_id"] = cudf.Series(range(num_suppliers), dtype="int32")

    # ── 2. Orders filter ──────────────────────────────────────────────────────
    orders_f = df_orders[df_orders["o_orderstatus"] == orderstatus][["o_orderkey"]]

    # ── 3. Lineitem restricted to orders_f (once, reused) ────────────────────
    li_needed = df_lineitem[["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]]
    li_all = li_needed.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")

    # ── 4. Per-orderkey distinct-supplier count ───────────────────────────────
    ok_sk_dedup = li_all[["l_orderkey", "l_suppkey"]].drop_duplicates()
    distinct_supp = (
        ok_sk_dedup
        .groupby("l_orderkey", sort=True)
        .size()
        .reset_index()
    )
    distinct_supp.columns = ["l_orderkey", "distinct_supp"]

    # ── 5. Per-orderkey distinct-LATE-supplier count ──────────────────────────
    late_mask = li_all["l_receiptdate"] > li_all["l_commitdate"]
    late_ok_sk_dedup = li_all[late_mask][["l_orderkey", "l_suppkey"]].drop_duplicates()
    late_distinct = (
        late_ok_sk_dedup
        .groupby("l_orderkey", sort=True)
        .size()
        .reset_index()
    )
    late_distinct.columns = ["l_orderkey", "late_distinct_supp"]

    agg = (
        distinct_supp
        .merge(late_distinct, on="l_orderkey", how="left")
    )
    agg["late_distinct_supp"] = agg["late_distinct_supp"].fillna(0).astype("int32")
    agg["distinct_supp"]      = agg["distinct_supp"].astype("int32")
    agg = agg.sort_values("l_orderkey").reset_index(drop=True)

    # ── 6. l1 rows: supplier in nation ∩ orders_f ────────────────────────────
    l1 = (
        li_needed
        .merge(supp_n, left_on="l_suppkey", right_on="s_suppkey")
        .merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")
    )
    l1["late"] = (l1["l_receiptdate"] > l1["l_commitdate"]).astype("int8")

    # ── 7. GPU tensors ────────────────────────────────────────────────────────
    l1_ok_t   = torch.as_tensor(l1["l_orderkey"].to_cupy(), dtype=torch.int64)
    l1_late_t = torch.as_tensor(l1["late"].to_cupy(),       dtype=torch.int8)
    l1_sid_t  = torch.as_tensor(l1["supp_id"].to_cupy(),    dtype=torch.int32)

    lo_ok_t   = torch.as_tensor(agg["l_orderkey"].to_cupy(),          dtype=torch.int64)
    lo_ds_t   = torch.as_tensor(agg["distinct_supp"].to_cupy(),       dtype=torch.int32)
    lo_lds_t  = torch.as_tensor(agg["late_distinct_supp"].to_cupy(),  dtype=torch.int32)

    # ── 8. CUDA hot path ──────────────────────────────────────────────────────
    counts_t = _EXT.q21_launcher(
        l1_ok_t, l1_late_t, l1_sid_t,
        lo_ok_t, lo_ds_t, lo_lds_t,
        int(num_suppliers),
    )

    # ── 9. Build output ───────────────────────────────────────────────────────
    result = cudf.DataFrame({
        "s_name":  supp_n["s_name"].reset_index(drop=True),
        "numwait": cudf.Series(counts_t),
    })
    result = (
        result[result["numwait"] > 0]
        .sort_values(["numwait", "s_name"], ascending=[False, True])
        .head(100)
        .reset_index(drop=True)
    )
    return result
