from __future__ import annotations

import importlib.util
import linecache
import os
import tempfile
from types import ModuleType
from typing import Any

import cudf
import torch
import triton


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _q11_aggregate_kernel(
    ps_partkey_ptr,
    ps_suppkey_ptr,
    ps_supplycost_ptr,
    ps_availqty_ptr,
    supplier_flag_ptr,
    group_value_ptr,
    total_value_ptr,
    n_rows,
    n_supplier_flags,
    n_groups,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    row_mask = offs < n_rows

    suppkey = tl.load(ps_suppkey_ptr + offs, mask=row_mask, other=-1)
    partkey = tl.load(ps_partkey_ptr + offs, mask=row_mask, other=0)

    supp_ok = row_mask & (suppkey >= 0) & (suppkey < n_supplier_flags)
    part_ok = row_mask & (partkey >= 0) & (partkey < n_groups)

    supplier_selected = tl.load(supplier_flag_ptr + suppkey, mask=supp_ok, other=0)
    keep = supp_ok & part_ok & (supplier_selected != 0)

    supplycost = tl.load(ps_supplycost_ptr + offs, mask=keep, other=0.0)
    availqty = tl.load(ps_availqty_ptr + offs, mask=keep, other=0.0)
    value = supplycost * availqty

    tl.atomic_add(group_value_ptr + partkey, value, sem="relaxed", mask=keep)
    tl.atomic_add(total_value_ptr, tl.sum(tl.where(keep, value, 0.0)), sem="relaxed")


@triton.jit
def _q11_threshold_kernel(
    group_value_ptr,
    total_value_ptr,
    threshold_fraction_ptr,
    keep_flag_ptr,
    n_groups,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_groups

    total = tl.load(total_value_ptr)
    frac = tl.load(threshold_fraction_ptr)
    threshold = total * frac

    vals = tl.load(group_value_ptr + offs, mask=mask, other=0.0)
    keep = vals > threshold
    tl.store(keep_flag_ptr + offs, tl.where(keep, 1, 0), mask=mask)
'''


def _load_kernels() -> ModuleType:
    """Write Triton kernels to a real Python file and import them for JIT compilation."""
    tmpdir = tempfile.mkdtemp(prefix="q11_triton_")
    path = os.path.join(tmpdir, "_q11_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)

    spec = importlib.util.spec_from_file_location("_q11_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Could not create import specification for Triton kernels")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _launch_q11_aggregate(
    ps_partkey: torch.Tensor,
    ps_suppkey: torch.Tensor,
    ps_supplycost: torch.Tensor,
    ps_availqty: torch.Tensor,
    supplier_flags: torch.Tensor,
    n_groups: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    GPU/Triton path: one fused pass over partsupp filters supplier membership,
    computes ps_supplycost * ps_availqty in registers, atomically accumulates
    per-part values, and accumulates the global total. This avoids materializing
    the partsupp-supplier-nation join and avoids torch.unique/scatter temporaries.
    """
    n_rows = int(ps_partkey.numel())
    group_values = torch.zeros(n_groups, dtype=torch.float64, device=ps_partkey.device)
    total_value = torch.zeros(1, dtype=torch.float64, device=ps_partkey.device)

    if n_rows == 0 or n_groups == 0:
        return group_values, total_value

    block_size = 512
    grid = (triton.cdiv(n_rows, block_size),)
    _K._q11_aggregate_kernel[grid](
        ps_partkey,
        ps_suppkey,
        ps_supplycost,
        ps_availqty,
        supplier_flags,
        group_values,
        total_value,
        n_rows,
        int(supplier_flags.numel()),
        n_groups,
        BLOCK_SIZE=block_size,
        num_warps=8,
    )
    return group_values, total_value


def _launch_q11_threshold(
    group_values: torch.Tensor,
    total_value: torch.Tensor,
    threshold_fraction: float,
) -> torch.Tensor:
    """
    GPU/Triton path: scans the dense per-part aggregate vector once and writes a
    compact uint8 HAVING flag using an fp64 device threshold scalar, preserving
    the reference's strict `value > total * threshold_fraction` semantics.
    """
    n_groups = int(group_values.numel())
    keep_flags = torch.empty(n_groups, dtype=torch.uint8, device=group_values.device)
    if n_groups == 0:
        return keep_flags

    frac = torch.tensor([threshold_fraction], dtype=torch.float64, device=group_values.device)
    block_size = 1024
    grid = (triton.cdiv(n_groups, block_size),)
    _K._q11_threshold_kernel[grid](
        group_values,
        total_value,
        frac,
        keep_flags,
        n_groups,
        BLOCK_SIZE=block_size,
        num_warps=8,
    )
    return keep_flags


def _query_core(
    ps_partkey: torch.Tensor,
    ps_suppkey: torch.Tensor,
    ps_supplycost: torch.Tensor,
    ps_availqty: torch.Tensor,
    supplier_flags: torch.Tensor,
    threshold_fraction: float,
    n_groups: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    GPU/Triton core for TPC-H Q11. Triton performs the memory-bound partsupp scan,
    supplier filter, projection, per-part aggregation, global aggregation, and
    HAVING flag generation. Torch is used only for small result compaction and
    final ordering after the heavy scan has been reduced to one value per part.
    """
    if ps_partkey.numel() == 0 or supplier_flags.numel() == 0 or n_groups <= 0:
        empty_keys = torch.empty(0, dtype=torch.int64, device=ps_partkey.device)
        empty_vals = torch.empty(0, dtype=torch.float64, device=ps_partkey.device)
        return empty_keys, empty_vals

    group_values, total_value = _launch_q11_aggregate(
        ps_partkey=ps_partkey,
        ps_suppkey=ps_suppkey,
        ps_supplycost=ps_supplycost,
        ps_availqty=ps_availqty,
        supplier_flags=supplier_flags,
        n_groups=n_groups,
    )
    keep_flags = _launch_q11_threshold(group_values, total_value, threshold_fraction)

    filtered_keys = torch.nonzero(keep_flags, as_tuple=False).reshape(-1).to(torch.int64)
    filtered_values = group_values[filtered_keys]

    if filtered_values.numel() == 0:
        return filtered_keys, filtered_values

    sort_idx = torch.argsort(filtered_values, descending=True)
    return filtered_keys[sort_idx], filtered_values[sort_idx]


def run_query(
    tables: dict[str, cudf.DataFrame],
    nation_name: str = "GERMANY",
    threshold_fraction: float = 0.0001,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT ps_partkey, sum(ps_supplycost * ps_availqty) AS value
        FROM partsupp, supplier, nation
        WHERE ps_suppkey = s_suppkey AND s_nationkey = n_nationkey
          AND n_name = 'GERMANY'
        GROUP BY ps_partkey
        HAVING sum(ps_supplycost * ps_availqty) > (
            SELECT sum(ps_supplycost * ps_availqty) * 0.0001000000
            FROM partsupp, supplier, nation
            WHERE ps_suppkey = s_suppkey AND s_nationkey = n_nationkey
              AND n_name = 'GERMANY')
        ORDER BY value DESC;

    Description:
        TPC-H Q11. cuDF handles the small string/dimension work: filtering nation
        and selecting supplier keys for the requested nation. The hot path avoids
        materializing the large joined table: a fused Triton scan over partsupp
        checks a dense supplier-membership flag, computes supplycost*availqty,
        atomically aggregates into a dense ps_partkey array, and computes the
        global total in the same pass. A second Triton pass applies HAVING. This
        reduces HBM traffic and temporary allocations versus join materialization
        plus torch.unique/scatter aggregation.

    Params:
        tables (dict[str, cudf.DataFrame]): input tables containing partsupp,
            supplier, and nation.
        nation_name (str): nation name filter literal.
        threshold_fraction (float): fractional threshold used in HAVING clause.
    """
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]

    ps_partkey_t = torch.as_tensor(df_partsupp["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_suppkey_t = torch.as_tensor(df_partsupp["ps_suppkey"].to_cupy(), dtype=torch.int64)
    ps_supplycost_t = torch.as_tensor(df_partsupp["ps_supplycost"].to_cupy(), dtype=torch.float64)
    ps_availqty_t = torch.as_tensor(df_partsupp["ps_availqty"].to_cupy(), dtype=torch.float64)

    device = ps_partkey_t.device

    if len(df_partsupp) == 0 or len(df_supplier) == 0:
        return cudf.DataFrame(
            {
                "ps_partkey": torch.empty(0, dtype=torch.int64, device=device),
                "value": torch.empty(0, dtype=torch.float64, device=device),
            }
        )

    filtered_nation = df_nation[df_nation["n_name"] == nation_name]
    if len(filtered_nation) == 0:
        return cudf.DataFrame(
            {
                "ps_partkey": torch.empty(0, dtype=torch.int64, device=device),
                "value": torch.empty(0, dtype=torch.float64, device=device),
            }
        )

    selected_supplier_df = df_supplier[
        df_supplier["s_nationkey"].isin(filtered_nation["n_nationkey"])
    ]
    if len(selected_supplier_df) == 0:
        return cudf.DataFrame(
            {
                "ps_partkey": torch.empty(0, dtype=torch.int64, device=device),
                "value": torch.empty(0, dtype=torch.float64, device=device),
            }
        )

    max_suppkey = int(df_supplier["s_suppkey"].max())
    max_partkey = int(df_partsupp["ps_partkey"].max())
    supplier_flags = torch.zeros(max_suppkey + 1, dtype=torch.uint8, device=device)

    selected_suppkeys_t = torch.as_tensor(
        selected_supplier_df["s_suppkey"].to_cupy(), dtype=torch.int64
    )
    supplier_flags[selected_suppkeys_t] = 1

    keys_t, values_t = _query_core(
        ps_partkey=ps_partkey_t,
        ps_suppkey=ps_suppkey_t,
        ps_supplycost=ps_supplycost_t,
        ps_availqty=ps_availqty_t,
        supplier_flags=supplier_flags,
        threshold_fraction=threshold_fraction,
        n_groups=max_partkey + 1,
    )

    return cudf.DataFrame(
        {
            "ps_partkey": keys_t,
            "value": values_t,
        }
    )
