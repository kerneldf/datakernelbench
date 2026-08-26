import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd

# Strategy: avoid Triton hash-table / atomic_cas entirely. The reference's hot path
# is the unique+scatter over (Nps + Nli) pairs. Replace with:
#   - cuDF groupby on filtered lineitem (partkey, suppkey) → sum(quantity)
#   - cuDF merge with filtered_partsupp; final keep predicate via Triton fused kernel
#     over the merged ps rows (memory-bound elementwise filter).
# The Triton kernel does: keep = sum_qty > 0 AND avail > 0.5*sum_qty, then compacts
# qualifying suppkeys with a per-block prefix-sum + atomic base.

_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 3, 4]
    ],
    key=["n_rows"],
)
@triton.jit
def _filter_compact_kernel(
    avail_ptr,       # int64
    sum_qty_ptr,     # float64 (NaN where no lineitem match)
    suppkey_ptr,     # int64
    has_match_ptr,   # int8: 1 if sum_qty came from a real groupby row, 0 otherwise
    out_suppkey_ptr,
    out_count_ptr,
    n_rows,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_rows

    has = tl.load(has_match_ptr + offs, mask=mask, other=0)
    sum_qty = tl.load(sum_qty_ptr + offs, mask=mask, other=0.0)
    avail = tl.load(avail_ptr + offs, mask=mask, other=0)
    avail_f = avail.to(tl.float64)

    keep = mask & (has != 0) & (sum_qty > 0.0) & (avail_f > 0.5 * sum_qty)
    sk = tl.load(suppkey_ptr + offs, mask=keep, other=0)

    keep_i = keep.to(tl.int32)
    n_keep = tl.sum(keep_i)
    base = tl.atomic_add(out_count_ptr, n_keep)
    pos = tl.cumsum(keep_i, 0) - keep_i
    write_idx = base + pos
    tl.store(out_suppkey_ptr + write_idx, sk, mask=keep)
'''


def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q20_triton_")
    path = os.path.join(tmpdir, "_q20_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q20_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def run_query(
    tables: dict[str, cudf.DataFrame],
    name_prefix: str = "forest",
    nation_name: str = "CANADA",
    shipdate_lo: str = "1994-01-01",
    shipdate_hi: str = "1995-01-01",
) -> cudf.DataFrame:
    """
    SQL: TPC-H Q20 — suppliers in <nation_name> with excess inventory of parts whose
         name starts with <name_prefix> during [shipdate_lo, shipdate_hi).

    Description:
      * cuDF (heavy lifting; libcudf is excellent at hash-groupby + hash-join):
          - Filter `part` by p_name prefix.
          - Inner-join `partsupp` with filtered part → ps rows of interest.
          - Filter `lineitem` by shipdate (int32 epoch days), groupby (l_partkey,l_suppkey)
            summing l_quantity.
          - Left-merge ps rows with the lineitem agg → per-ps (avail, sum_qty, has_match).
          - Filter supplier by nation.
      * Triton fused GPU path (memory-bound):
          - Single pass over the per-ps merged rows: compute keep = has_match &
            sum_qty>0 & avail>0.5*sum_qty, then compact suppkeys with per-block
            prefix-sum + atomic base into a single output buffer.
        This replaces the reference's Torch unique-on-2D + scatter_add + isin chain,
        which materialises a large pair tensor and a sort.

    Params:
        name_prefix (str): prefix filter for p_name (LIKE '<prefix>%').
        nation_name (str): nation filter for supplier's nation.
        shipdate_lo (str): inclusive lower bound on l_shipdate (YYYY-MM-DD).
        shipdate_hi (str): exclusive upper bound on l_shipdate (YYYY-MM-DD).
    """
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]
    df_partsupp = tables["partsupp"]
    df_part = tables["part"]
    df_lineitem = tables["lineitem"]

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # ----- Part filter (cuDF strings) -----
    part_mask = df_part["p_name"].str.startswith(name_prefix)
    filtered_part = df_part[part_mask][["p_partkey"]]

    # ----- partsupp ⋈ filtered_part -----
    filtered_partsupp = df_partsupp.merge(
        filtered_part, left_on="ps_partkey", right_on="p_partkey", how="inner"
    )[["ps_partkey", "ps_suppkey", "ps_availqty"]].reset_index(drop=True)

    # ----- supplier ⋈ nation -----
    nation_filtered = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supplier_in_nation = df_supplier.merge(
        nation_filtered, left_on="s_nationkey", right_on="n_nationkey", how="inner"
    ).reset_index(drop=True)

    n_ps = len(filtered_partsupp)
    if n_ps == 0 or len(supplier_in_nation) == 0:
        return supplier_in_nation.iloc[0:0][["s_name", "s_address"]].reset_index(drop=True)

    # ----- lineitem shipdate filter + groupby (cuDF) -----
    l_shipdate_days = (df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")
    li_mask = (l_shipdate_days >= shipdate_lo_days) & (l_shipdate_days < shipdate_hi_days)
    fl = df_lineitem[li_mask][["l_partkey", "l_suppkey", "l_quantity"]]

    if len(fl) == 0:
        return supplier_in_nation.iloc[0:0][["s_name", "s_address"]].reset_index(drop=True)

    li_agg = (
        fl.groupby(["l_partkey", "l_suppkey"], sort=False, as_index=False)
          .agg({"l_quantity": "sum"})
    )
    li_agg = li_agg.rename(
        columns={"l_partkey": "ps_partkey", "l_suppkey": "ps_suppkey",
                 "l_quantity": "sum_qty"}
    )
    # Mark presence so we can distinguish "no lineitem rows" from "sum=0".
    li_agg["has_match"] = cudf.Series([1] * len(li_agg), dtype="int8")

    # Left-join ps with the agg
    ps_merged = filtered_partsupp.merge(
        li_agg, on=["ps_partkey", "ps_suppkey"], how="left"
    )
    # Fill NaNs for rows with no match
    ps_merged["sum_qty"] = ps_merged["sum_qty"].fillna(0.0).astype("float64")
    ps_merged["has_match"] = ps_merged["has_match"].fillna(0).astype("int8")

    n_rows = len(ps_merged)
    if n_rows == 0:
        return supplier_in_nation.iloc[0:0][["s_name", "s_address"]].reset_index(drop=True)

    avail_t = torch.as_tensor(ps_merged["ps_availqty"].to_cupy(), dtype=torch.int64)
    sum_qty_t = torch.as_tensor(ps_merged["sum_qty"].to_cupy(), dtype=torch.float64)
    suppkey_t = torch.as_tensor(ps_merged["ps_suppkey"].to_cupy(), dtype=torch.int64)
    has_match_t = torch.as_tensor(ps_merged["has_match"].to_cupy(), dtype=torch.int8)

    device = avail_t.device
    out_suppkey = torch.empty(n_rows, dtype=torch.int64, device=device)
    out_count = torch.zeros(1, dtype=torch.int64, device=device)

    grid = lambda meta: (triton.cdiv(n_rows, meta["BLOCK_SIZE"]),)
    _K._filter_compact_kernel[grid](
        avail_t, sum_qty_t, suppkey_t, has_match_t,
        out_suppkey, out_count, n_rows,
    )
    n_qual = int(out_count.item())
    if n_qual == 0:
        return supplier_in_nation.iloc[0:0][["s_name", "s_address"]].reset_index(drop=True)

    qual_supp = out_suppkey[:n_qual]
    unique_qual = torch.unique(qual_supp)

    s_suppkey = torch.as_tensor(supplier_in_nation["s_suppkey"].to_cupy(), dtype=torch.int64)
    supp_mask = torch.isin(s_suppkey, unique_qual)
    selected_idx = torch.nonzero(supp_mask, as_tuple=False).squeeze(-1)

    if selected_idx.numel() == 0:
        return supplier_in_nation.iloc[0:0][["s_name", "s_address"]].reset_index(drop=True)

    sel_cudf = cudf.Series(selected_idx)
    result = supplier_in_nation.iloc[sel_cudf.to_pandas().tolist()][["s_name", "s_address"]]
    result = result.sort_values("s_name").reset_index(drop=True)
    return result
