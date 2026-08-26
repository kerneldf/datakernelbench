import os
import tempfile
import importlib.util
import linecache
from typing import Any

import cupy as cp
import cudf
import torch
import triton


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _set_flags_i64(
    keys_ptr,
    flags_ptr,
    n_keys,
    flags_len,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_keys
    key = tl.load(keys_ptr + offs, mask=mask, other=-1)
    good = mask & (key >= 0) & (key < flags_len)
    tl.store(flags_ptr + key, 1, mask=good)


@triton.jit
def _min_supplycost_by_part_kernel(
    ps_partkey_ptr,
    ps_suppkey_ptr,
    ps_supplycost_ptr,
    supp_flag_ptr,
    part_flag_ptr,
    min_cost_ptr,
    n_rows,
    supp_flag_len,
    part_flag_len,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_rows

    pkey = tl.load(ps_partkey_ptr + offs, mask=mask, other=-1)
    skey = tl.load(ps_suppkey_ptr + offs, mask=mask, other=-1)

    pvalid = mask & (pkey >= 0) & (pkey < part_flag_len)
    svalid = mask & (skey >= 0) & (skey < supp_flag_len)

    part_ok = tl.load(part_flag_ptr + pkey, mask=pvalid, other=0) != 0
    supp_ok = tl.load(supp_flag_ptr + skey, mask=svalid, other=0) != 0
    keep = pvalid & svalid & part_ok & supp_ok

    cost = tl.load(ps_supplycost_ptr + offs, mask=keep, other=0.0)
    scaled_cost = (cost * 100.0 + 0.5).to(tl.int64)
    tl.atomic_min(min_cost_ptr + pkey, scaled_cost, sem="relaxed", mask=keep)


@triton.jit
def _mark_min_candidates_kernel(
    ps_partkey_ptr,
    ps_suppkey_ptr,
    ps_supplycost_ptr,
    supp_flag_ptr,
    part_flag_ptr,
    min_cost_ptr,
    out_mask_u8_ptr,
    n_rows,
    supp_flag_len,
    part_flag_len,
    sentinel,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_rows

    pkey = tl.load(ps_partkey_ptr + offs, mask=mask, other=-1)
    skey = tl.load(ps_suppkey_ptr + offs, mask=mask, other=-1)

    pvalid = mask & (pkey >= 0) & (pkey < part_flag_len)
    svalid = mask & (skey >= 0) & (skey < supp_flag_len)

    part_ok = tl.load(part_flag_ptr + pkey, mask=pvalid, other=0) != 0
    supp_ok = tl.load(supp_flag_ptr + skey, mask=svalid, other=0) != 0
    maybe = pvalid & svalid & part_ok & supp_ok

    cost = tl.load(ps_supplycost_ptr + offs, mask=maybe, other=0.0)
    scaled_cost = (cost * 100.0 + 0.5).to(tl.int64)
    min_cost = tl.load(min_cost_ptr + pkey, mask=pvalid, other=sentinel)

    keep = maybe & (min_cost != sentinel) & (scaled_cost == min_cost)
    tl.store(out_mask_u8_ptr + offs, tl.where(keep, 1, 0), mask=mask)
'''


_INT64_MAX: int = 9223372036854775807


def _load_kernels() -> Any:
    """Writes Triton kernels to a real Python file and imports them for JIT compilation."""
    tmpdir = tempfile.mkdtemp(prefix="q2_triton_")
    path = os.path.join(tmpdir, "_q2_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q2_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to create import spec for Triton kernels")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K: Any = _load_kernels()


def _empty_result(
    df_supplier: cudf.DataFrame,
    df_nation: cudf.DataFrame,
    df_part: cudf.DataFrame,
) -> cudf.DataFrame:
    """Builds an empty cuDF result with the exact Q2 output columns and source dtypes."""
    out = cudf.DataFrame()
    out["s_acctbal"] = df_supplier["s_acctbal"].iloc[:0].reset_index(drop=True)
    out["s_name"] = df_supplier["s_name"].iloc[:0].reset_index(drop=True)
    out["n_name"] = df_nation["n_name"].iloc[:0].reset_index(drop=True)
    out["p_partkey"] = df_part["p_partkey"].iloc[:0].reset_index(drop=True)
    out["p_mfgr"] = df_part["p_mfgr"].iloc[:0].reset_index(drop=True)
    out["s_address"] = df_supplier["s_address"].iloc[:0].reset_index(drop=True)
    out["s_phone"] = df_supplier["s_phone"].iloc[:0].reset_index(drop=True)
    out["s_comment"] = df_supplier["s_comment"].iloc[:0].reset_index(drop=True)
    return out


def _launch_set_flags(
    keys: torch.Tensor,
    flags: torch.Tensor,
    block_size: int,
) -> None:
    """Runs a small Triton scatter kernel on GPU to build dense key-membership flags."""
    n_keys = int(keys.numel())
    if n_keys == 0:
        return
    grid = (triton.cdiv(n_keys, block_size),)
    _K._set_flags_i64[grid](
        keys,
        flags,
        n_keys,
        int(flags.numel()),
        BLOCK_SIZE=block_size,
    )


def _query_core(
    ps_partkey: torch.Tensor,
    ps_suppkey: torch.Tensor,
    ps_supplycost: torch.Tensor,
    qualified_part_keys: torch.Tensor,
    european_supp_keys: torch.Tensor,
    part_key_limit: int,
    supp_key_limit: int,
    block_size: int = 1024,
) -> torch.Tensor:
    """
    GPU hot path for TPC-H Q2.

    Triton performs two fused passes over partsupp: first it conditionally scans only
    European suppliers and qualifying parts to compute min supply cost per part, then it
    marks rows whose supply cost equals that minimum. This avoids cuDF materializing a
    large European partsupp table and a large groupby input; only the compact candidate
    rows are returned to cuDF for string columns, joins, final ordering, and projection.
    """
    n_rows = int(ps_partkey.numel())
    device = ps_partkey.device
    if n_rows == 0:
        return torch.empty((0,), dtype=torch.uint8, device=device)

    part_flags = torch.zeros((part_key_limit,), dtype=torch.uint8, device=device)
    supp_flags = torch.zeros((supp_key_limit,), dtype=torch.uint8, device=device)
    _launch_set_flags(qualified_part_keys, part_flags, block_size)
    _launch_set_flags(european_supp_keys, supp_flags, block_size)

    min_cost = torch.full(
        (part_key_limit,),
        _INT64_MAX,
        dtype=torch.int64,
        device=device,
    )
    out_mask_u8 = torch.empty((n_rows,), dtype=torch.uint8, device=device)

    grid = (triton.cdiv(n_rows, block_size),)
    _K._min_supplycost_by_part_kernel[grid](
        ps_partkey,
        ps_suppkey,
        ps_supplycost,
        supp_flags,
        part_flags,
        min_cost,
        n_rows,
        int(supp_flags.numel()),
        int(part_flags.numel()),
        BLOCK_SIZE=block_size,
    )
    _K._mark_min_candidates_kernel[grid](
        ps_partkey,
        ps_suppkey,
        ps_supplycost,
        supp_flags,
        part_flags,
        min_cost,
        out_mask_u8,
        n_rows,
        int(supp_flags.numel()),
        int(part_flags.numel()),
        _INT64_MAX,
        BLOCK_SIZE=block_size,
    )
    return out_mask_u8


def run_query(
    tables: dict[str, cudf.DataFrame],
    size_val: int = 15,
    type_suffix: str = "BRASS",
    region_name: str = "EUROPE",
    limit: int = 100,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT s_acctbal, s_name, n_name, p_partkey, p_mfgr,
               s_address, s_phone, s_comment
        FROM part, supplier, partsupp, nation, region
        WHERE p_partkey = ps_partkey
          AND s_suppkey = ps_suppkey
          AND p_size = 15
          AND p_type LIKE '%BRASS'
          AND s_nationkey = n_nationkey
          AND n_regionkey = r_regionkey
          AND r_name = 'EUROPE'
          AND ps_supplycost = (
              SELECT min(ps_supplycost)
              FROM partsupp, supplier, nation, region
              WHERE p_partkey = ps_partkey
                AND s_suppkey = ps_suppkey
                AND s_nationkey = n_nationkey
                AND n_regionkey = r_regionkey
                AND r_name = 'EUROPE')
        ORDER BY s_acctbal DESC, n_name, s_name, p_partkey
        LIMIT 100;

    Description:
        TPC-H Q2. cuDF handles small dimension filtering, string suffix filtering,
        small joins, final projection, and final sort. The memory-bound partsupp
        subquery is replaced by Triton GPU kernels: a fused filtered scan computes
        per-part minimum supply cost for only qualifying parts and European suppliers,
        and a second fused scan marks matching minimum-cost candidate rows. This
        reduces large intermediate materialization and groupby traffic versus the
        reference pipeline.

    Params:
        tables (dict[str, cudf.DataFrame]): Input TPCH tables keyed by table name.
        size_val (int): Part size predicate value.
        type_suffix (str): Suffix used for p_type LIKE '%suffix'.
        region_name (str): Region name predicate.
        limit (int): Maximum number of sorted rows to return.
    """
    df_part = tables["part"].reset_index(drop=True)
    df_supplier = tables["supplier"].reset_index(drop=True)
    df_partsupp = tables["partsupp"].reset_index(drop=True)
    df_nation = tables["nation"].reset_index(drop=True)
    df_region = tables["region"].reset_index(drop=True)

    region_mask = (df_region["r_name"] == region_name).fillna(False)
    region_keys = df_region.loc[region_mask, ["r_regionkey"]]

    nation_eu = df_nation[["n_nationkey", "n_name", "n_regionkey"]].merge(
        region_keys,
        left_on="n_regionkey",
        right_on="r_regionkey",
        how="inner",
    )
    nation_eu_clean = nation_eu[["n_nationkey", "n_name"]].reset_index(drop=True)

    supp_cols = [
        "s_suppkey",
        "s_name",
        "s_address",
        "s_phone",
        "s_acctbal",
        "s_comment",
        "s_nationkey",
    ]
    supp_eu_named = df_supplier[supp_cols].merge(
        nation_eu_clean,
        left_on="s_nationkey",
        right_on="n_nationkey",
        how="inner",
    ).reset_index(drop=True)

    parts_size = df_part[df_part["p_size"] == size_val]
    type_mask = parts_size["p_type"].str.endswith(type_suffix).fillna(False)
    parts_clean = parts_size.loc[type_mask, ["p_partkey", "p_mfgr"]].reset_index(drop=True)

    if len(parts_clean) == 0 or len(supp_eu_named) == 0 or limit == 0:
        return _empty_result(df_supplier, df_nation, df_part)

    part_key_limit = max(1, int(df_part["p_partkey"].max()) + 1)
    supp_key_limit = max(1, int(df_supplier["s_suppkey"].max()) + 1)

    qualified_part_keys = torch.as_tensor(
        parts_clean["p_partkey"].to_cupy(),
        dtype=torch.int64,
    )
    european_supp_keys = torch.as_tensor(
        supp_eu_named["s_suppkey"].to_cupy(),
        dtype=torch.int64,
    )
    ps_partkey = torch.as_tensor(
        df_partsupp["ps_partkey"].to_cupy(),
        dtype=torch.int64,
    )
    ps_suppkey = torch.as_tensor(
        df_partsupp["ps_suppkey"].to_cupy(),
        dtype=torch.int64,
    )
    ps_supplycost = torch.as_tensor(
        df_partsupp["ps_supplycost"].to_cupy(),
        dtype=torch.float64,
    )

    candidate_mask_u8 = _query_core(
        ps_partkey,
        ps_suppkey,
        ps_supplycost,
        qualified_part_keys,
        european_supp_keys,
        part_key_limit,
        supp_key_limit,
    )

    mask_cp_u8 = cp.from_dlpack(candidate_mask_u8)
    mask_cp_bool = mask_cp_u8.view(cp.bool_)
    mask_series = cudf.Series(mask_cp_bool)

    cand_ps_raw = df_partsupp.loc[mask_series, ["ps_partkey", "ps_suppkey"]].reset_index(drop=True)
    if len(cand_ps_raw) == 0:
        return _empty_result(df_supplier, df_nation, df_part)

    cand_parts = cand_ps_raw.merge(
        parts_clean,
        left_on="ps_partkey",
        right_on="p_partkey",
        how="inner",
    ).reset_index(drop=True)

    result = cand_parts.merge(
        supp_eu_named,
        left_on="ps_suppkey",
        right_on="s_suppkey",
        how="inner",
    ).reset_index(drop=True)

    final = cudf.DataFrame()
    final["s_acctbal"] = result["s_acctbal"].reset_index(drop=True)
    final["s_name"] = result["s_name"].reset_index(drop=True)
    final["n_name"] = result["n_name"].reset_index(drop=True)
    final["p_partkey"] = result["p_partkey"].reset_index(drop=True)
    final["p_mfgr"] = result["p_mfgr"].reset_index(drop=True)
    final["s_address"] = result["s_address"].reset_index(drop=True)
    final["s_phone"] = result["s_phone"].reset_index(drop=True)
    final["s_comment"] = result["s_comment"].reset_index(drop=True)

    final = final.sort_values(
        by=["s_acctbal", "n_name", "s_name", "p_partkey"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)

    k = min(int(limit), len(final))
    if k <= 0:
        return final.iloc[:0].reset_index(drop=True)
    return final.iloc[:k].reset_index(drop=True)
