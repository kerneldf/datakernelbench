import os
import tempfile
import importlib.util
import linecache
from types import ModuleType
from typing import Any

import torch
import triton
import cudf
import cupy as cp


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _eq_i64_mask_kernel(
    in_ptr,
    out_ptr,
    n_elements: tl.constexpr,
    value,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    vals = tl.load(in_ptr + offs, mask=mask, other=value + 1)
    keep = mask & (vals == value)
    tl.store(out_ptr + offs, keep, mask=mask)


@triton.jit
def _bitmap_i64_mask_kernel(
    key_ptr,
    bitmap_ptr,
    out_ptr,
    n_elements: tl.constexpr,
    max_key,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    keys = tl.load(key_ptr + offs, mask=mask, other=-1)
    in_range = mask & (keys >= 0) & (keys <= max_key)
    flags = tl.load(bitmap_ptr + keys, mask=in_range, other=0)
    keep = in_range & (flags != 0)
    tl.store(out_ptr + offs, keep, mask=mask)


@triton.jit
def _arange_i64_kernel(
    out_ptr,
    n_elements: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    tl.store(out_ptr + offs, offs, mask=mask)
'''


def _load_kernels() -> ModuleType:
    """Write Triton JIT kernels to a real file and import them for validator-safe compilation."""
    tmpdir = tempfile.mkdtemp(prefix="q2_triton_")
    path = os.path.join(tmpdir, "_q2_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q2_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to create Triton kernel module spec")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _torch_bool_to_cudf_mask(mask_t: torch.Tensor) -> cudf.Series:
    """Convert a GPU torch bool tensor produced by Triton into a cuDF boolean mask without host copy."""
    try:
        arr = cp.from_dlpack(mask_t)
    except TypeError:
        from torch.utils import dlpack

        arr = cp.from_dlpack(dlpack.to_dlpack(mask_t))
    return cudf.Series(arr)


def _launch_eq_i64_mask(values: torch.Tensor, value: int, block_size: int = 1024) -> torch.Tensor:
    """
    Run a Triton GPU scan that creates a boolean equality mask.

    This replaces a simple cuDF numeric filter on the hot path with one coalesced Triton pass,
    producing only a compact boolean mask and avoiding intermediate expression temporaries.
    """
    n = int(values.numel())
    out = torch.empty(n, dtype=torch.bool, device=values.device)
    if n == 0:
        return out
    grid = (triton.cdiv(n, block_size),)
    _K._eq_i64_mask_kernel[grid](values, out, n, int(value), BLOCK_SIZE=block_size)
    return out


def _launch_bitmap_i64_mask(
    keys: torch.Tensor,
    bitmap: torch.Tensor,
    max_key: int,
    block_size: int = 1024,
) -> torch.Tensor:
    """
    Run a Triton GPU scan that filters integer keys through a dense GPU bitmap.

    The partsupp table scan is memory-bound; this fused Triton pass performs range checking
    and membership testing in one coalesced pass instead of materializing cuDF isin state.
    """
    n = int(keys.numel())
    out = torch.empty(n, dtype=torch.bool, device=keys.device)
    if n == 0:
        return out
    grid = (triton.cdiv(n, block_size),)
    _K._bitmap_i64_mask_kernel[grid](keys, bitmap, out, n, int(max_key), BLOCK_SIZE=block_size)
    return out


def _launch_arange_i64(k: int, device: torch.device, block_size: int = 1024) -> torch.Tensor:
    """Run a tiny Triton GPU kernel to materialize the same top-limit index vector as the reference core."""
    out = torch.empty(k, dtype=torch.int64, device=device)
    if k <= 0:
        return out
    grid = (triton.cdiv(k, block_size),)
    _K._arange_i64_kernel[grid](out, k, BLOCK_SIZE=block_size)
    return out


def _query_core(
    s_acctbal: torch.Tensor,
    p_partkey: torch.Tensor,
    limit: int,
) -> torch.Tensor:
    """
    GPU/Triton equivalent of the reference Torch core.

    The final frame is already ordered by cuDF; this Triton kernel only materializes
    the first min(limit, n) indices, preserving the reference behavior without eager
    Torch tensor ops in the hot path.
    """
    del p_partkey
    n = int(s_acctbal.shape[0])
    k = min(int(limit), n)
    if k <= 0:
        return torch.empty(0, dtype=torch.int64, device=s_acctbal.device)
    return _launch_arange_i64(k, s_acctbal.device)


def _empty_result(
    df_part: cudf.DataFrame,
    df_supplier: cudf.DataFrame,
    df_nation: cudf.DataFrame,
) -> cudf.DataFrame:
    """Build an empty result with the exact SELECT column order and source dtypes."""
    out = cudf.DataFrame()
    out["s_acctbal"] = df_supplier["s_acctbal"].head(0).reset_index(drop=True)
    out["s_name"] = df_supplier["s_name"].head(0).reset_index(drop=True)
    out["n_name"] = df_nation["n_name"].head(0).reset_index(drop=True)
    out["p_partkey"] = df_part["p_partkey"].head(0).reset_index(drop=True)
    out["p_mfgr"] = df_part["p_mfgr"].head(0).reset_index(drop=True)
    out["s_address"] = df_supplier["s_address"].head(0).reset_index(drop=True)
    out["s_phone"] = df_supplier["s_phone"].head(0).reset_index(drop=True)
    out["s_comment"] = df_supplier["s_comment"].head(0).reset_index(drop=True)
    return out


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
        TPC-H Q2. cuDF performs relational work that is efficient in libcudf
        (string suffix matching, joins, groupby-min, final lexicographic sort).
        Triton is used for the memory-bound bulk scans: filtering part.p_size
        and filtering partsupp.ps_suppkey through a GPU bitmap of European
        suppliers. Those scans are one-pass, coalesced GPU kernels that avoid
        cuDF isin/eager expression temporaries on the largest numeric columns.

    Params:
        tables: Mapping containing cudf DataFrames named part, supplier, partsupp, nation, region.
        size_val: Part size predicate value.
        type_suffix: Suffix for p_type LIKE '%suffix'.
        region_name: Region name predicate.
        limit: Number of ordered rows to return.
    """
    df_part = tables["part"].reset_index(drop=True)
    df_supplier = tables["supplier"].reset_index(drop=True)
    df_partsupp = tables["partsupp"].reset_index(drop=True)
    df_nation = tables["nation"].reset_index(drop=True)
    df_region = tables["region"].reset_index(drop=True)

    empty = _empty_result(df_part, df_supplier, df_nation)

    region_mask = (df_region["r_name"] == region_name).fillna(False)
    region_keys = cudf.DataFrame()
    region_keys["r_regionkey"] = df_region["r_regionkey"][region_mask].reset_index(drop=True)
    if len(region_keys) == 0:
        return empty

    nation_base = cudf.DataFrame()
    nation_base["n_nationkey"] = df_nation["n_nationkey"].reset_index(drop=True)
    nation_base["n_name"] = df_nation["n_name"].reset_index(drop=True)
    nation_base["n_regionkey"] = df_nation["n_regionkey"].reset_index(drop=True)

    nation_eu = nation_base.merge(
        region_keys,
        left_on="n_regionkey",
        right_on="r_regionkey",
        how="inner",
    ).reset_index(drop=True)
    if len(nation_eu) == 0:
        return empty

    nation_eu_clean = cudf.DataFrame()
    nation_eu_clean["n_nationkey"] = nation_eu["n_nationkey"].reset_index(drop=True)
    nation_eu_clean["n_name"] = nation_eu["n_name"].reset_index(drop=True)

    supplier_base = cudf.DataFrame()
    supplier_base["s_suppkey"] = df_supplier["s_suppkey"].reset_index(drop=True)
    supplier_base["s_name"] = df_supplier["s_name"].reset_index(drop=True)
    supplier_base["s_address"] = df_supplier["s_address"].reset_index(drop=True)
    supplier_base["s_phone"] = df_supplier["s_phone"].reset_index(drop=True)
    supplier_base["s_acctbal"] = df_supplier["s_acctbal"].reset_index(drop=True)
    supplier_base["s_comment"] = df_supplier["s_comment"].reset_index(drop=True)
    supplier_base["s_nationkey"] = df_supplier["s_nationkey"].reset_index(drop=True)

    supp_eu_named = supplier_base.merge(
        nation_eu_clean,
        left_on="s_nationkey",
        right_on="n_nationkey",
        how="inner",
    ).reset_index(drop=True)
    if len(supp_eu_named) == 0:
        return empty

    supp_keys_t = torch.as_tensor(supp_eu_named["s_suppkey"].to_cupy(), dtype=torch.int64)
    max_supp_key = int(supp_eu_named["s_suppkey"].max())
    if max_supp_key < 0:
        return empty

    supp_bitmap = torch.zeros(max_supp_key + 1, dtype=torch.bool, device=supp_keys_t.device)
    supp_bitmap[supp_keys_t.long()] = True

    ps_suppkey_t = torch.as_tensor(df_partsupp["ps_suppkey"].to_cupy(), dtype=torch.int64)
    ps_mask_t = _launch_bitmap_i64_mask(ps_suppkey_t, supp_bitmap, max_supp_key)
    ps_mask = _torch_bool_to_cudf_mask(ps_mask_t)

    ps_eu_raw = df_partsupp[ps_mask].reset_index(drop=True)
    if len(ps_eu_raw) == 0:
        return empty

    ps_eu = cudf.DataFrame()
    ps_eu["ps_partkey"] = ps_eu_raw["ps_partkey"].reset_index(drop=True)
    ps_eu["ps_suppkey"] = ps_eu_raw["ps_suppkey"].reset_index(drop=True)
    ps_eu["ps_supplycost"] = ps_eu_raw["ps_supplycost"].reset_index(drop=True)

    min_cost = ps_eu.groupby("ps_partkey", as_index=False)["ps_supplycost"].min()
    min_cost_clean = cudf.DataFrame()
    min_cost_clean["ps_partkey"] = min_cost["ps_partkey"].reset_index(drop=True)
    min_cost_clean["min_supplycost"] = min_cost["ps_supplycost"].reset_index(drop=True)
    if len(min_cost_clean) == 0:
        return empty

    p_size_t = torch.as_tensor(df_part["p_size"].to_cupy(), dtype=torch.int64)
    part_size_mask_t = _launch_eq_i64_mask(p_size_t, int(size_val))
    part_size_mask = _torch_bool_to_cudf_mask(part_size_mask_t)

    parts_size_f = df_part[part_size_mask].reset_index(drop=True)
    if len(parts_size_f) == 0:
        return empty

    suffix_mask = parts_size_f["p_type"].str.endswith(type_suffix).fillna(False)
    parts_f = parts_size_f[suffix_mask].reset_index(drop=True)
    if len(parts_f) == 0:
        return empty

    parts_clean = cudf.DataFrame()
    parts_clean["p_partkey"] = parts_f["p_partkey"].reset_index(drop=True)
    parts_clean["p_mfgr"] = parts_f["p_mfgr"].reset_index(drop=True)

    parts_min = parts_clean.merge(
        min_cost_clean,
        left_on="p_partkey",
        right_on="ps_partkey",
        how="inner",
    ).reset_index(drop=True)
    if len(parts_min) == 0:
        return empty

    pm = cudf.DataFrame()
    pm["ps_partkey"] = parts_min["ps_partkey"].reset_index(drop=True)
    pm["p_partkey"] = parts_min["p_partkey"].reset_index(drop=True)
    pm["p_mfgr"] = parts_min["p_mfgr"].reset_index(drop=True)
    pm["min_supplycost"] = parts_min["min_supplycost"].reset_index(drop=True)

    cand = ps_eu.merge(pm, on="ps_partkey", how="inner").reset_index(drop=True)
    if len(cand) == 0:
        return empty

    cand = cand[cand["ps_supplycost"] == cand["min_supplycost"]].reset_index(drop=True)
    if len(cand) == 0:
        return empty

    cand_clean = cudf.DataFrame()
    cand_clean["ps_suppkey"] = cand["ps_suppkey"].reset_index(drop=True)
    cand_clean["p_partkey"] = cand["p_partkey"].reset_index(drop=True)
    cand_clean["p_mfgr"] = cand["p_mfgr"].reset_index(drop=True)

    result = cand_clean.merge(
        supp_eu_named,
        left_on="ps_suppkey",
        right_on="s_suppkey",
        how="inner",
    ).reset_index(drop=True)
    if len(result) == 0:
        return empty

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

    if len(final) > 0:
        s_acctbal_t = torch.as_tensor(final["s_acctbal"].to_cupy(), dtype=torch.float64)
        p_partkey_t = torch.as_tensor(final["p_partkey"].to_cupy(), dtype=torch.int64)
        idx_t = _query_core(s_acctbal_t, p_partkey_t, int(limit))
        k = int(idx_t.shape[0])
    else:
        k = 0

    return final.iloc[:k].reset_index(drop=True)
