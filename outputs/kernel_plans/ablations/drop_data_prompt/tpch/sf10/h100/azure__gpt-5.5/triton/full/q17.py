import os
import tempfile
import importlib.util
import linecache
from typing import Any

import cudf
import torch
import triton


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _zero_state_kernel(
    flags_ptr,
    sum_qty_ptr,
    cnt_qty_ptr,
    out_ptr,
    n_slots,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_slots

    tl.store(flags_ptr + offs, 0, mask=mask)
    tl.store(sum_qty_ptr + offs, 0.0, mask=mask)
    tl.store(cnt_qty_ptr + offs, 0.0, mask=mask)
    tl.store(out_ptr, 0.0, mask=pid == 0)


@triton.jit
def _set_part_flags_kernel(
    part_keys_ptr,
    flags_ptr,
    n_parts,
    n_slots,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_parts

    key = tl.load(part_keys_ptr + offs, mask=mask, other=-1)
    valid = mask & (key >= 0) & (key < n_slots)
    tl.store(flags_ptr + key, 1, mask=valid)


@triton.jit
def _accumulate_qty_kernel(
    l_partkey_ptr,
    l_quantity_ptr,
    flags_ptr,
    sum_qty_ptr,
    cnt_qty_ptr,
    n_rows,
    n_slots,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    row_mask = offs < n_rows

    key = tl.load(l_partkey_ptr + offs, mask=row_mask, other=-1)
    valid_key = row_mask & (key >= 0) & (key < n_slots)
    is_part = tl.load(flags_ptr + key, mask=valid_key, other=0) != 0

    qty = tl.load(l_quantity_ptr + offs, mask=is_part, other=0.0)
    one = tl.full([BLOCK_SIZE], 1.0, tl.float64)

    tl.atomic_add(sum_qty_ptr + key, qty, sem="relaxed", mask=is_part)
    tl.atomic_add(cnt_qty_ptr + key, one, sem="relaxed", mask=is_part)


@triton.jit
def _final_revenue_kernel(
    l_partkey_ptr,
    l_quantity_ptr,
    l_extendedprice_ptr,
    flags_ptr,
    sum_qty_ptr,
    cnt_qty_ptr,
    scale_ptr,
    out_ptr,
    n_rows,
    n_slots,
    BLOCK_SIZE: tl.constexpr,
):
    scale = tl.load(scale_ptr)

    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    row_mask = offs < n_rows

    key = tl.load(l_partkey_ptr + offs, mask=row_mask, other=-1)
    valid_key = row_mask & (key >= 0) & (key < n_slots)
    is_part = tl.load(flags_ptr + key, mask=valid_key, other=0) != 0

    qty = tl.load(l_quantity_ptr + offs, mask=is_part, other=0.0)
    sum_qty = tl.load(sum_qty_ptr + key, mask=is_part, other=0.0)
    cnt_qty = tl.load(cnt_qty_ptr + key, mask=is_part, other=0.0)

    keep = is_part & (cnt_qty > 0.0) & (qty < ((scale * sum_qty) / cnt_qty))
    price = tl.load(l_extendedprice_ptr + offs, mask=keep, other=0.0)

    block_sum = tl.sum(tl.where(keep, price, 0.0), axis=0)
    tl.atomic_add(out_ptr, block_sum, sem="relaxed")
'''


def _load_kernels() -> Any:
    """Write Triton kernels to a real Python file and import them for JIT compilation."""
    tmpdir = tempfile.mkdtemp(prefix="q17_triton_")
    path = os.path.join(tmpdir, "_q17_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q17_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("failed to create import specification for Triton kernels")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _launch_q17(
    l_partkey: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    part_keys: torch.Tensor,
    n_slots: int,
) -> torch.Tensor:
    """
    Run the Q17 tensor hot path on GPU with Triton.

    The kernels build a dense filtered-part flag table, scan lineitem once to compute
    per-part quantity sums/counts, then scan lineitem a second time to conditionally
    sum extended prices. This avoids the reference's global searchsorted, boolean
    materialization, and scatter intermediates; the large work is two coalesced
    lineitem passes with conditional price loads.
    """
    n_rows = int(l_partkey.numel())
    n_parts = int(part_keys.numel())
    device = l_partkey.device

    out = torch.empty((1,), dtype=torch.float64, device=device)
    flags = torch.empty((n_slots,), dtype=torch.int8, device=device)
    sum_qty = torch.empty((n_slots,), dtype=torch.float64, device=device)
    cnt_qty = torch.empty((n_slots,), dtype=torch.float64, device=device)
    scale = torch.tensor([0.2], dtype=torch.float64, device=device)

    zero_block = 1024
    grid_zero = (triton.cdiv(n_slots, zero_block),)
    _K._zero_state_kernel[grid_zero](
        flags,
        sum_qty,
        cnt_qty,
        out,
        n_slots,
        BLOCK_SIZE=zero_block,
        num_warps=4,
    )

    part_block = 256
    grid_part = (triton.cdiv(n_parts, part_block),)
    _K._set_part_flags_kernel[grid_part](
        part_keys,
        flags,
        n_parts,
        n_slots,
        BLOCK_SIZE=part_block,
        num_warps=4,
    )

    scan_block = 1024
    grid_scan = (triton.cdiv(n_rows, scan_block),)
    _K._accumulate_qty_kernel[grid_scan](
        l_partkey,
        l_quantity,
        flags,
        sum_qty,
        cnt_qty,
        n_rows,
        n_slots,
        BLOCK_SIZE=scan_block,
        num_warps=8,
    )

    _K._final_revenue_kernel[grid_scan](
        l_partkey,
        l_quantity,
        l_extendedprice,
        flags,
        sum_qty,
        cnt_qty,
        scale,
        out,
        n_rows,
        n_slots,
        BLOCK_SIZE=scan_block,
        num_warps=8,
    )

    return out.squeeze(0) / 7.0


def _query_core(
    l_partkey: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    part_keys: torch.Tensor,
    n_slots: int | None = None,
) -> torch.Tensor:
    """
    Compute TPC-H Q17 on GPU using Triton kernels.

    cuDF/string filtering is expected to have produced ``part_keys`` already. Triton
    handles the bulk lineitem scans and reductions, using fp64 accumulators to match
    the reference aggregate semantics.
    """
    if int(part_keys.numel()) == 0 or int(l_partkey.numel()) == 0:
        return torch.zeros((), dtype=torch.float64, device=l_quantity.device)

    if n_slots is None:
        n_slots = int(part_keys.max().item()) + 1

    return _launch_q17(l_partkey, l_quantity, l_extendedprice, part_keys, int(n_slots))


def run_query(
    tables: dict[str, cudf.DataFrame],
    brand_val: str = "Brand#23",
    container_val: str = "MED BOX",
) -> float:
    """
    SQL:
        SELECT
            sum(l_extendedprice) / 7.0 AS avg_yearly
        FROM
            lineitem,
            part
        WHERE
            p_partkey = l_partkey
            AND p_brand = 'Brand#23'
            AND p_container = 'MED BOX'
            AND l_quantity < (
                SELECT
                    0.2 * avg(l_quantity)
                FROM
                    lineitem
                WHERE
                    l_partkey = p_partkey);

    Description:
        TPC-H Q17. cuDF performs the string predicates on the small part table
        (brand/container) and exports the matching part keys. The large lineitem
        work runs in Triton: one kernel initializes dense part state, one marks the
        filtered part keys, one fused scan computes per-part quantity sums/counts,
        and one fused scan applies the correlated average threshold while summing
        revenue. This is faster than the reference eager PyTorch plan because it
        avoids global searchsorted over every lineitem row, avoids materializing
        selected-row tensors, and performs the memory-bound scans with simple
        coalesced loads and conditional extendedprice loads.

    Params:
        tables (dict[str, cudf.DataFrame]): Input tables containing "lineitem" and "part".
        brand_val (str): Brand filter literal for p_brand.
        container_val (str): Container filter literal for p_container.

    Returns:
        float: The scalar avg_yearly result.
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    part_mask = (df_part["p_brand"] == brand_val) & (df_part["p_container"] == container_val)
    df_part_f = df_part[part_mask]

    if len(df_part_f) == 0 or len(df_lineitem) == 0:
        return 0.0

    max_filtered_key = int(df_part_f["p_partkey"].max())
    n_slots = max_filtered_key + 1
    if n_slots <= 0:
        return 0.0

    part_keys_t = torch.as_tensor(df_part_f["p_partkey"].to_cupy())
    l_partkey_t = torch.as_tensor(df_lineitem["l_partkey"].to_cupy())
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    l_extendedprice_t = torch.as_tensor(
        df_lineitem["l_extendedprice"].to_cupy(),
        dtype=torch.float64,
    )

    res = _query_core(
        l_partkey_t,
        l_quantity_t,
        l_extendedprice_t,
        part_keys_t,
        n_slots,
    )
    return float(res.item())
