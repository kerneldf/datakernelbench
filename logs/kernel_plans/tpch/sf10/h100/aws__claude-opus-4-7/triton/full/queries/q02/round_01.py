import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd

_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
)
@triton.jit
def _ps_min_kernel(
    partkey_ptr,
    suppkey_ptr,
    cost_ptr,
    supp_eu_mask_ptr,   # int8 lookup by suppkey
    n_suppkeys,
    min_cost_ptr,       # float64, length = max_partkey + 1, init to +inf
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    sk = tl.load(suppkey_ptr + offs, mask=mask, other=0)
    valid_sk = mask & (sk >= 0) & (sk < n_suppkeys)
    is_eu = tl.load(supp_eu_mask_ptr + sk, mask=valid_sk, other=0).to(tl.int32)
    keep = valid_sk & (is_eu != 0)
    pk = tl.load(partkey_ptr + offs, mask=keep, other=0)
    cost = tl.load(cost_ptr + offs, mask=keep, other=0.0)
    # Atomic min on float64 via bitcast trick is not directly available;
    # use tl.atomic_min on float64 (supported in recent Triton).
    tl.atomic_min(min_cost_ptr + pk, cost, mask=keep)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
)
@triton.jit
def _ps_match_kernel(
    partkey_ptr,
    suppkey_ptr,
    cost_ptr,
    supp_eu_mask_ptr,    # int8
    n_suppkeys,
    part_ok_mask_ptr,    # int8: 1 if part passes size+type filter
    n_partkeys,
    min_cost_ptr,        # float64 per partkey
    out_flag_ptr,        # int8 per row, 1 if this row is a winner candidate
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    sk = tl.load(suppkey_ptr + offs, mask=mask, other=0)
    pk = tl.load(partkey_ptr + offs, mask=mask, other=0)
    valid_sk = mask & (sk >= 0) & (sk < n_suppkeys)
    valid_pk = mask & (pk >= 0) & (pk < n_partkeys)
    is_eu = tl.load(supp_eu_mask_ptr + sk, mask=valid_sk, other=0).to(tl.int32)
    is_part_ok = tl.load(part_ok_mask_ptr + pk, mask=valid_pk, other=0).to(tl.int32)
    keep = valid_sk & valid_pk & (is_eu != 0) & (is_part_ok != 0)
    cost = tl.load(cost_ptr + offs, mask=keep, other=0.0)
    mc = tl.load(min_cost_ptr + pk, mask=keep, other=1.0e308)
    win = keep & (cost == mc)
    win_i8 = tl.where(win, 1, 0).to(tl.int8)
    tl.store(out_flag_ptr + offs, win_i8, mask=mask)
'''


def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q2_triton_")
    path = os.path.join(tmpdir, "_q2_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q2_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _query_core(
    s_acctbal: torch.Tensor,
    p_partkey: torch.Tensor,
    limit: int,
) -> torch.Tensor:
    n = s_acctbal.shape[0]
    k = min(limit, n)
    return torch.arange(k, dtype=torch.int64, device=s_acctbal.device)


def run_query(
    tables: dict[str, cudf.DataFrame],
    size_val: int = 15,
    type_suffix: str = "BRASS",
    region_name: str = "EUROPE",
    limit: int = 100,
) -> cudf.DataFrame:
    """
    SQL: TPC-H Q2 — supplier in EUROPE offering the lowest supply cost per
    qualifying part (size=size_val, type ending in type_suffix).

    Description:
        - cuDF: small-dim filtering (region/nation/supplier/part) and the final
          string projections + sort. The hot path over `partsupp` (8M rows)
          is fused into two Triton passes:
            1) `_ps_min_kernel`: per-partkey min(ps_supplycost) with `atomic_min`
               on a dense float64 buffer keyed by ps_partkey, restricted to
               EUROPEan suppliers via an int8 lookup over s_suppkey.
            2) `_ps_match_kernel`: marks partsupp rows whose cost equals the
               per-part min AND whose part passes the size/type filter
               (precomputed dense int8 mask over p_partkey).
          One bool flag column is materialized; cuDF gathers winning rows
          and joins back to suppliers/nations for output.
        - Why faster: replaces multiple cuDF groupbys + merges over 8M-row
          partsupp with two memory-bound, fused passes; the EU/supplier and
          part-ok filters are dense O(1) lookups, avoiding probe-side hash
          joins on the largest table.

    Params:
        size_val (int): part size filter.
        type_suffix (str): suffix for p_type LIKE match.
        region_name (str): region filter literal.
        limit (int): number of rows to return.
    """
    df_part = tables["part"]
    df_supplier = tables["supplier"]
    df_partsupp = tables["partsupp"]
    df_nation = tables["nation"]
    df_region = tables["region"]

    device = torch.device("cuda")

    # --- Region -> nation -> supplier filtering on cuDF (tiny tables) ---
    region_mask = (df_region["r_name"] == region_name).fillna(False)
    eu_region_keys = df_region["r_regionkey"][region_mask]
    nation_eu = df_nation.merge(
        cudf.DataFrame({"r_regionkey": eu_region_keys}).reset_index(drop=True),
        on="r_regionkey",
        how="inner",
    )[["n_nationkey", "n_name"]].reset_index(drop=True)

    supp = df_supplier.merge(
        nation_eu.rename(columns={"n_nationkey": "s_nationkey"}),
        on="s_nationkey",
        how="inner",
    ).reset_index(drop=True)
    # supp now has all supplier columns + n_name, restricted to EUROPE.

    # --- Build dense int8 mask over s_suppkey indicating EU supplier ---
    s_suppkey_all = torch.as_tensor(df_supplier["s_suppkey"].to_cupy(), dtype=torch.int64)
    if s_suppkey_all.numel() > 0:
        max_suppkey = int(s_suppkey_all.max().item())
    else:
        max_suppkey = -1
    n_suppkeys = max_suppkey + 1 if max_suppkey >= 0 else 1
    supp_eu_mask = torch.zeros(n_suppkeys, dtype=torch.int8, device=device)
    eu_suppkeys = torch.as_tensor(supp["s_suppkey"].to_cupy(), dtype=torch.int64)
    if eu_suppkeys.numel() > 0:
        supp_eu_mask[eu_suppkeys] = 1

    # --- Filter parts (size + p_type endswith) on cuDF; build dense mask ---
    parts_f = df_part[df_part["p_size"] == size_val]
    parts_f = parts_f[parts_f["p_type"].str.endswith(type_suffix)].reset_index(drop=True)
    p_partkey_all = torch.as_tensor(df_part["p_partkey"].to_cupy(), dtype=torch.int64)
    if p_partkey_all.numel() > 0:
        max_partkey = int(p_partkey_all.max().item())
    else:
        max_partkey = -1
    n_partkeys = max_partkey + 1 if max_partkey >= 0 else 1
    part_ok_mask = torch.zeros(n_partkeys, dtype=torch.int8, device=device)
    ok_partkeys = torch.as_tensor(parts_f["p_partkey"].to_cupy(), dtype=torch.int64)
    if ok_partkeys.numel() > 0:
        part_ok_mask[ok_partkeys] = 1

    # --- Tensorize partsupp ---
    ps_partkey = torch.as_tensor(df_partsupp["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_suppkey = torch.as_tensor(df_partsupp["ps_suppkey"].to_cupy(), dtype=torch.int64)
    ps_cost = torch.as_tensor(df_partsupp["ps_supplycost"].to_cupy(), dtype=torch.float64)
    n_ps = ps_partkey.numel()

    # Early empty handling
    if n_ps == 0 or eu_suppkeys.numel() == 0 or ok_partkeys.numel() == 0:
        empty = cudf.DataFrame({
            "s_acctbal": cudf.Series([], dtype="float64"),
            "s_name": cudf.Series([], dtype="object"),
            "n_name": cudf.Series([], dtype="object"),
            "p_partkey": cudf.Series([], dtype="int64"),
            "p_mfgr": cudf.Series([], dtype="object"),
            "s_address": cudf.Series([], dtype="object"),
            "s_phone": cudf.Series([], dtype="object"),
            "s_comment": cudf.Series([], dtype="object"),
        })
        return empty

    # --- Pass 1: per-partkey min cost over EU partsupp rows ---
    INF = float("inf")
    min_cost = torch.full((n_partkeys,), INF, dtype=torch.float64, device=device)

    grid = lambda meta: (triton.cdiv(n_ps, meta["BLOCK_SIZE"]),)
    _K._ps_min_kernel[grid](
        ps_partkey, ps_suppkey, ps_cost,
        supp_eu_mask, n_suppkeys,
        min_cost, n_ps,
    )

    # --- Pass 2: flag rows where cost == min and part passes filter and supp EU ---
    win_flag = torch.zeros(n_ps, dtype=torch.int8, device=device)
    _K._ps_match_kernel[grid](
        ps_partkey, ps_suppkey, ps_cost,
        supp_eu_mask, n_suppkeys,
        part_ok_mask, n_partkeys,
        min_cost, win_flag, n_ps,
    )

    # Gather winning rows back into cuDF
    win_bool = (win_flag != 0)
    win_idx = torch.nonzero(win_bool, as_tuple=False).squeeze(1)
    if win_idx.numel() == 0:
        empty = cudf.DataFrame({
            "s_acctbal": cudf.Series([], dtype="float64"),
            "s_name": cudf.Series([], dtype="object"),
            "n_name": cudf.Series([], dtype="object"),
            "p_partkey": cudf.Series([], dtype="int64"),
            "p_mfgr": cudf.Series([], dtype="object"),
            "s_address": cudf.Series([], dtype="object"),
            "s_phone": cudf.Series([], dtype="object"),
            "s_comment": cudf.Series([], dtype="object"),
        })
        return empty

    cand_partkey = ps_partkey[win_idx]
    cand_suppkey = ps_suppkey[win_idx]

    cand = cudf.DataFrame({
        "p_partkey": cudf.Series(cand_partkey),
        "ps_suppkey": cudf.Series(cand_suppkey),
    })

    # Attach p_mfgr from filtered parts
    parts_proj = parts_f[["p_partkey", "p_mfgr"]].reset_index(drop=True)
    cand = cand.merge(parts_proj, on="p_partkey", how="inner").reset_index(drop=True)

    # Join with EU suppliers (with n_name) on suppkey
    supp_proj = supp[
        ["s_suppkey", "s_name", "s_address", "s_phone", "s_acctbal", "s_comment", "n_name"]
    ].reset_index(drop=True)
    result = cand.merge(
        supp_proj, left_on="ps_suppkey", right_on="s_suppkey", how="inner"
    ).reset_index(drop=True)

    final = cudf.DataFrame()
    final["s_acctbal"] = result["s_acctbal"]
    final["s_name"] = result["s_name"]
    final["n_name"] = result["n_name"]
    final["p_partkey"] = result["p_partkey"]
    final["p_mfgr"] = result["p_mfgr"]
    final["s_address"] = result["s_address"]
    final["s_phone"] = result["s_phone"]
    final["s_comment"] = result["s_comment"]

    final = final.sort_values(
        by=["s_acctbal", "n_name", "s_name", "p_partkey"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)

    if len(final) > 0:
        s_acctbal_t = torch.as_tensor(final["s_acctbal"].to_cupy(), dtype=torch.float64)
        p_partkey_t = torch.as_tensor(final["p_partkey"].to_cupy(), dtype=torch.int64)
        idx_t = _query_core(s_acctbal_t, p_partkey_t, limit)
        k = int(idx_t.shape[0])
    else:
        k = 0

    final = final.iloc[:k].reset_index(drop=True)
    return final
