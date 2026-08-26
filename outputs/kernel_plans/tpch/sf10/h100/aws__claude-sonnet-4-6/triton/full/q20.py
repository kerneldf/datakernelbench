import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Triton kernel source
# ---------------------------------------------------------------------------
_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.jit
def _ps_threshold_kernel(
    ps_availqty_ptr,   # int64[n]
    sum_qty_ptr,       # float64[n]  – already aligned to ps rows
    out_mask_ptr,      # int8[n]
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    For each partsupp row i: out_mask[i] = (sum_qty[i] > 0) & (availqty[i] > 0.5*sum_qty[i]).
    Single fused pass: load two columns, compare, store mask byte.
    Memory-bound; no atomics needed.
    """
    pid  = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    availqty = tl.load(ps_availqty_ptr + offs, mask=mask, other=0).to(tl.float64)
    sum_qty  = tl.load(sum_qty_ptr      + offs, mask=mask, other=0.0)

    qualifies = mask & (sum_qty > 0.0) & (availqty > sum_qty * 0.5)
    out = tl.where(qualifies,
                   tl.full([BLOCK_SIZE], 1, dtype=tl.int8),
                   tl.zeros([BLOCK_SIZE], dtype=tl.int8))
    tl.store(out_mask_ptr + offs, out, mask=mask)
'''


def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q20_triton_")
    path   = os.path.join(tmpdir, "_q20_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q20_kernels", path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()

_BLOCK_PS = 4096


def run_query(
    tables: dict[str, cudf.DataFrame],
    name_prefix: str = "forest",
    nation_name: str = "CANADA",
    shipdate_lo: str = "1994-01-01",
    shipdate_hi: str = "1995-01-01",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT s_name, s_address
        FROM supplier, nation
        WHERE s_suppkey IN (
            SELECT ps_suppkey FROM partsupp
            WHERE ps_partkey IN (
                SELECT p_partkey FROM part WHERE p_name LIKE 'forest%')
            AND ps_availqty > (
                SELECT 0.5 * sum(l_quantity) FROM lineitem
                WHERE l_partkey = ps_partkey AND l_suppkey = ps_suppkey
                  AND l_shipdate >= DATE '1994-01-01'
                  AND l_shipdate < DATE '1995-01-01'))
        AND s_nationkey = n_nationkey AND n_name = 'CANADA'
        ORDER BY s_name;

    Description:
        TPC-H Q20.
        cuDF handles: string prefix filter, joins, groupby-sum on lineitem
        (native GPU kernels, fastest path for 60M-row aggregation), and
        final sort/gather.
        Triton (_ps_threshold_kernel): single fused pass over the aligned
        partsupp rows — loads availqty + sum_qty, applies the 0.5× threshold
        predicate, stores an int8 mask. Replaces a cuDF boolean-expression
        + filter step with one coalesced read-compare-write kernel, saving
        one extra HBM pass over the partsupp-sized arrays.

    Params:
        tables:      TPC-H tables as cudf.DataFrames.
        name_prefix: Prefix for part name LIKE filter.
        nation_name: Nation name for supplier filter.
        shipdate_lo: Inclusive lower bound on l_shipdate (YYYY-MM-DD).
        shipdate_hi: Exclusive upper bound on l_shipdate (YYYY-MM-DD).
    """
    df_supplier = tables["supplier"]
    df_nation   = tables["nation"]
    df_partsupp = tables["partsupp"]
    df_part     = tables["part"]
    df_lineitem = tables["lineitem"]

    # --- date bounds as epoch days ---
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # --- part filter: p_name LIKE 'prefix%' ---
    part_mask     = df_part["p_name"].str.startswith(name_prefix)
    filtered_part = df_part[part_mask][["p_partkey"]]

    # --- partsupp: keep rows whose partkey is in filtered_part ---
    filtered_partsupp = df_partsupp.merge(
        filtered_part, left_on="ps_partkey", right_on="p_partkey", how="inner"
    )[["ps_partkey", "ps_suppkey", "ps_availqty"]]

    # --- lineitem: filter by shipdate using int epoch days ---
    l_sd = (df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")
    li_mask        = (l_sd >= shipdate_lo_days) & (l_sd < shipdate_hi_days)
    filtered_li    = df_lineitem[li_mask][["l_partkey", "l_suppkey", "l_quantity"]]

    # --- groupby sum(l_quantity) per (partkey, suppkey) – cuDF native ---
    li_agg = (
        filtered_li
        .groupby(["l_partkey", "l_suppkey"], sort=False)
        .agg({"l_quantity": "sum"})
        .reset_index()
    )
    li_agg.columns = ["ps_partkey", "ps_suppkey", "sum_qty"]

    # --- join agg back onto filtered_partsupp ---
    ps_with_sum = filtered_partsupp.merge(
        li_agg, on=["ps_partkey", "ps_suppkey"], how="left"
    )
    # fill missing sums with 0 (no lineitem rows → sum_qty = 0 → won't qualify)
    ps_with_sum["sum_qty"] = ps_with_sum["sum_qty"].fillna(0.0)

    # --- Triton: fused threshold filter ---
    n_ps = len(ps_with_sum)
    if n_ps == 0:
        # no candidates
        nation_filtered    = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
        supplier_in_nation = df_supplier.merge(
            nation_filtered, left_on="s_nationkey", right_on="n_nationkey", how="inner"
        )
        return supplier_in_nation[["s_name", "s_address"]].iloc[:0].reset_index(drop=True)

    availqty_t = torch.as_tensor(
        ps_with_sum["ps_availqty"].to_cupy(), dtype=torch.int64
    )
    sum_qty_t  = torch.as_tensor(
        ps_with_sum["sum_qty"].to_cupy(), dtype=torch.float64
    )
    out_mask_t = torch.empty(n_ps, dtype=torch.int8, device=availqty_t.device)

    grid = (triton.cdiv(n_ps, _BLOCK_PS),)
    _K._ps_threshold_kernel[grid](
        availqty_t, sum_qty_t, out_mask_t, n_ps,
        BLOCK_SIZE=_BLOCK_PS,
    )

    # --- gather qualifying ps_suppkey ---
    qual_mask_cudf = cudf.Series(out_mask_t).astype("bool")
    qualifying_suppkeys = ps_with_sum["ps_suppkey"][qual_mask_cudf].unique()

    # --- supplier × nation filter ---
    nation_filtered    = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supplier_in_nation = df_supplier.merge(
        nation_filtered, left_on="s_nationkey", right_on="n_nationkey", how="inner"
    )

    # --- filter suppliers whose suppkey is in qualifying set ---
    result = supplier_in_nation[
        supplier_in_nation["s_suppkey"].isin(qualifying_suppkeys)
    ][["s_name", "s_address"]]

    result = result.sort_values("s_name").reset_index(drop=True)
    return result
