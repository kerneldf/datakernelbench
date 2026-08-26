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

@triton.jit
def _ps_min_kernel(
    partkey_ptr,
    suppkey_ptr,
    cost_ptr,
    supp_eu_mask_ptr,   # int8 lookup by suppkey
    n_suppkeys,
    min_cost_ptr,       # float64, length = n_partkeys, init to +inf
    n_partkeys,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    sk = tl.load(suppkey_ptr + offs, mask=mask, other=0)
    valid_sk = mask & (sk >= 0) & (sk < n_suppkeys)
    is_eu = tl.load(supp_eu_mask_ptr + sk, mask=valid_sk, other=0).to(tl.int32)
    pk = tl.load(partkey_ptr + offs, mask=mask, other=0)
    valid_pk = mask & (pk >= 0) & (pk < n_partkeys)
    keep = valid_sk & valid_pk & (is_eu != 0)
    cost = tl.load(cost_ptr + offs, mask=keep, other=0.0)
    tl.atomic_min(min_cost_ptr + pk, cost, mask=keep)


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
    out_flag_ptr,        # int8 per row, 1 if winner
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
    out_val = tl.where(win, 1, 0).to(tl.int8)
    tl.store(out_flag_ptr + offs, out_val, mask=mask)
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

_BLOCK_SIZE = 4096
_NUM_WARPS = 8


def _query_core(
    s_acctbal: torch.Tensor,
    p_partkey: torch.Tensor,
    limit: int,
) -> torch.Tensor:
    n = s_acctbal.shape[0]
    k = min(limit, n)
    return torch.arange(k, dtype=torch.int64, device=s_acctbal.device)


def _empty_result() -> cudf.DataFrame:
    return cudf.DataFrame({
        "s_acctbal": cudf.Series([], dtype="float64"),
        "s_name": cudf.Series([], dtype="object"),
        "n_name": cudf.Series([], dtype="object"),
        "p_partkey": cudf.Series([], dtype="int64"),
        "p_mfgr": cudf.Series([], dtype="object"),
        "s_address": cudf.Series([], dtype="object"),
        "s_phone": cudf.Series([], dtype="object"),
        "s_comment": cudf.Series([], dtype="object"),
    })


def run_query(
    tables: dict[str, cudf.DataFrame],
    size_val: int = 15,
    type_suffix: str = "BRASS",
    region_name: str = "EUROPE",
    limit: int = 100,
) -> cudf.DataFrame:
    """
    SQL: TPC-H Q2 — supplier in EUROPE with the lowest supply cost per
    qualifying part (size=size_val, p_type ends with type_suffix).

    Description:
        - cuDF (small/cheap): region/nation/supplier filtering, part size+type
          filter, final string projection + sort.
        - Triton (hot path): two memory-bound passes over the 8M-row partsupp
          table.
            1) `_ps_min_kernel`: per-partkey min(ps_supplycost) via
               `tl.atomic_min` on a dense fp64 buffer keyed by ps_partkey,
               restricted to EU suppliers via O(1) int8 lookup.
            2) `_ps_match_kernel`: writes a per-row int8 flag where
               cost == per-part min AND part passes the size/type filter.
          Then a tiny gather + small joins produce the final output.
        - Why faster: replaces multiple cuDF groupby + hash-merges across
          partsupp/part/supplier with two fused dense passes; the candidate
          set after the second pass is small (≤ #qualifying parts), so the
          subsequent merges are cheap. Static block size avoids autotune
          overhead on small queries.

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

    # --- Region (5 rows) -> EU region keys ---
    region_mask = (df_region["r_name"] == region_name).fillna(False)
    eu_region_keys_list = df_region["r_regionkey"][region_mask].to_arrow().to_pylist()
    if len(eu_region_keys_list) == 0:
        return _empty_result()

    # --- Nations in EU regions (25 rows) ---
    nation_eu = df_nation[df_nation["n_regionkey"].isin(eu_region_keys_list)].reset_index(drop=True)
    nation_eu = nation_eu[["n_nationkey", "n_name"]].reset_index(drop=True)
    if len(nation_eu) == 0:
        return _empty_result()

    eu_nation_keys_list = nation_eu["n_nationkey"].to_arrow().to_pylist()

    # --- EU suppliers ---
    supp = df_supplier[df_supplier["s_nationkey"].isin(eu_nation_keys_list)].reset_index(drop=True)
    if len(supp) == 0:
        return _empty_result()
    supp = supp.merge(
        nation_eu, left_on="s_nationkey", right_on="n_nationkey", how="inner"
    ).reset_index(drop=True)

    # --- Build dense int8 mask over s_suppkey (EU supplier flag) ---
    eu_suppkeys = torch.as_tensor(supp["s_suppkey"].to_cupy(), dtype=torch.int64)
    s_suppkey_all = torch.as_tensor(df_supplier["s_suppkey"].to_cupy(), dtype=torch.int64)
    if s_suppkey_all.numel() > 0:
        max_suppkey = int(s_suppkey_all.max().item())
    else:
        max_suppkey = -1
    n_suppkeys = max_suppkey + 1 if max_suppkey >= 0 else 1
    supp_eu_mask = torch.zeros(n_suppkeys, dtype=torch.int8, device=device)
    if eu_suppkeys.numel() > 0:
        supp_eu_mask.index_fill_(0, eu_suppkeys, 1)

    # --- Filter parts (size + p_type endswith) ---
    parts_f = df_part[df_part["p_size"] == size_val]
    parts_f = parts_f[parts_f["p_type"].str.endswith(type_suffix)].reset_index(drop=True)
    if len(parts_f) == 0:
        return _empty_result()

    p_partkey_all = torch.as_tensor(df_part["p_partkey"].to_cupy(), dtype=torch.int64)
    if p_partkey_all.numel() > 0:
        max_partkey = int(p_partkey_all.max().item())
    else:
        max_partkey = -1
    n_partkeys = max_partkey + 1 if max_partkey >= 0 else 1
    part_ok_mask = torch.zeros(n_partkeys, dtype=torch.int8, device=device)
    ok_partkeys = torch.as_tensor(parts_f["p_partkey"].to_cupy(), dtype=torch.int64)
    part_ok_mask.index_fill_(0, ok_partkeys, 1)

    # --- Tensorize partsupp ---
    ps_partkey = torch.as_tensor(df_partsupp["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_suppkey = torch.as_tensor(df_partsupp["ps_suppkey"].to_cupy(), dtype=torch.int64)
    ps_cost = torch.as_tensor(df_partsupp["ps_supplycost"].to_cupy(), dtype=torch.float64)
    n_ps = ps_partkey.numel()
    if n_ps == 0:
        return _empty_result()

    # --- Pass 1: per-partkey min cost (EU only) ---
    INF = float("inf")
    min_cost = torch.full((n_partkeys,), INF, dtype=torch.float64, device=device)

    grid = (triton.cdiv(n_ps, _BLOCK_SIZE),)
    _K._ps_min_kernel[grid](
        ps_partkey, ps_suppkey, ps_cost,
        supp_eu_mask, n_suppkeys,
        min_cost, n_partkeys,
        n_ps,
        BLOCK_SIZE=_BLOCK_SIZE,
        num_warps=_NUM_WARPS,
    )

    # --- Pass 2: winners flag ---
    win_flag = torch.empty(n_ps, dtype=torch.int8, device=device)
    _K._ps_match_kernel[grid](
        ps_partkey, ps_suppkey, ps_cost,
        supp_eu_mask, n_suppkeys,
        part_ok_mask, n_partkeys,
        min_cost, win_flag, n_ps,
        BLOCK_SIZE=_BLOCK_SIZE,
        num_warps=_NUM_WARPS,
    )

    win_idx = torch.nonzero(win_flag != 0, as_tuple=False).squeeze(1)
    if win_idx.numel() == 0:
        return _empty_result()

    cand_partkey = ps_partkey[win_idx]
    cand_suppkey = ps_suppkey[win_idx]

    cand = cudf.DataFrame({
        "p_partkey": cudf.Series(cand_partkey),
        "ps_suppkey": cudf.Series(cand_suppkey),
    })

    parts_proj = parts_f[["p_partkey", "p_mfgr"]].reset_index(drop=True)
    cand = cand.merge(parts_proj, on="p_partkey", how="inner").reset_index(drop=True)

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

    if len(final) > limit:
        final = final.iloc[:limit].reset_index(drop=True)
    return final
