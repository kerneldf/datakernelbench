import os
import tempfile
import importlib.util
import linecache
import types
from typing import Optional

import torch
import triton
import cudf


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _q17_init_state(
    flag_ptr,
    sum_qty_ptr,
    cnt_qty_ptr,
    out_ptr,
    dense_size,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < dense_size

    tl.store(flag_ptr + offs, 0, mask=mask)
    tl.store(sum_qty_ptr + offs, 0.0, mask=mask)
    tl.store(cnt_qty_ptr + offs, 0.0, mask=mask)

    zero_out_mask = (pid == 0) & (offs == 0)
    tl.store(out_ptr, 0.0, mask=zero_out_mask)


@triton.jit
def _q17_mark_parts(
    part_key_ptr,
    flag_ptr,
    n_keys,
    dense_size,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_keys

    pkey = tl.load(part_key_ptr + offs, mask=mask, other=-1)
    good = mask & (pkey >= 0) & (pkey < dense_size)
    tl.store(flag_ptr + pkey, 1, mask=good)


@triton.jit
def _q17_aggregate_qty(
    l_partkey_ptr,
    l_quantity_ptr,
    flag_ptr,
    sum_qty_ptr,
    cnt_qty_ptr,
    n_rows,
    dense_size,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    row_mask = offs < n_rows

    pkey = tl.load(l_partkey_ptr + offs, mask=row_mask, other=-1)
    in_range = row_mask & (pkey >= 0) & (pkey < dense_size)
    flag = tl.load(flag_ptr + pkey, mask=in_range, other=0)
    keep = in_range & (flag != 0)

    qty = tl.load(l_quantity_ptr + offs, mask=keep, other=0.0)
    one = tl.full((BLOCK_SIZE,), 1.0, tl.float64)

    tl.atomic_add(sum_qty_ptr + pkey, qty, sem="relaxed", mask=keep)
    tl.atomic_add(cnt_qty_ptr + pkey, one, sem="relaxed", mask=keep)


@triton.jit
def _q17_sum_price(
    l_partkey_ptr,
    l_quantity_ptr,
    l_extendedprice_ptr,
    flag_ptr,
    sum_qty_ptr,
    cnt_qty_ptr,
    scale_ptr,
    out_ptr,
    n_rows,
    dense_size,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    row_mask = offs < n_rows

    pkey = tl.load(l_partkey_ptr + offs, mask=row_mask, other=-1)
    in_range = row_mask & (pkey >= 0) & (pkey < dense_size)
    flag = tl.load(flag_ptr + pkey, mask=in_range, other=0)
    has_part = in_range & (flag != 0)

    sum_qty = tl.load(sum_qty_ptr + pkey, mask=has_part, other=0.0)
    cnt_qty = tl.load(cnt_qty_ptr + pkey, mask=has_part, other=0.0)
    qty = tl.load(l_quantity_ptr + offs, mask=has_part, other=0.0)

    scale = tl.load(scale_ptr)
    denom = tl.where(cnt_qty > 0.0, cnt_qty, 1.0)
    threshold = scale * (sum_qty / denom)
    keep = has_part & (cnt_qty > 0.0) & (qty < threshold)

    price = tl.load(l_extendedprice_ptr + offs, mask=keep, other=0.0)
    vals = tl.where(keep, price, 0.0)
    block_sum = tl.sum(vals)

    tl.atomic_add(out_ptr, block_sum, sem="relaxed")
'''


def _load_kernels() -> types.ModuleType:
    """Write Triton kernels to a real Python file and import them for JIT compilation."""
    tmpdir = tempfile.mkdtemp(prefix="q17_triton_")
    path = os.path.join(tmpdir, "_q17_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)

    spec = importlib.util.spec_from_file_location("_q17_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("failed to create import spec for Triton Q17 kernels")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K: types.ModuleType = _load_kernels()


def _launch_q17(
    l_partkey: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    part_keys: torch.Tensor,
    dense_size: int,
) -> torch.Tensor:
    """
    Run the GPU hot path for TPC-H Q17 using Triton kernels.

    Work placement:
      * Host/PyTorch allocates device work arrays only.
      * Triton initializes a dense part-key membership/aggregate state, marks filtered
        part keys, scans lineitem once to build per-part quantity sums/counts, then scans
        lineitem again to apply the correlated-average threshold and reduce price.

    This is faster than eager Torch searchsorted/scatter for this query because the two
    lineitem passes are simple coalesced scans over l_partkey and conditionally load
    quantity/price only for the low-selectivity filtered part set, avoiding large boolean
    temporaries and searchsorted traffic.
    """
    n_rows = int(l_partkey.numel())
    n_keys = int(part_keys.numel())
    device = l_partkey.device

    if n_rows == 0 or n_keys == 0 or dense_size <= 0:
        return torch.zeros((), dtype=torch.float64, device=device)

    flags = torch.empty((dense_size,), dtype=torch.uint8, device=device)
    sum_qty = torch.empty((dense_size,), dtype=torch.float64, device=device)
    cnt_qty = torch.empty((dense_size,), dtype=torch.float64, device=device)
    out = torch.empty((1,), dtype=torch.float64, device=device)
    scale = torch.tensor([0.2], dtype=torch.float64, device=device)

    init_block = 1024
    mark_block = 256
    scan_block = 512
    reduce_block = 1024

    _K._q17_init_state[(triton.cdiv(dense_size, init_block),)](
        flags,
        sum_qty,
        cnt_qty,
        out,
        dense_size,
        BLOCK_SIZE=init_block,
        num_warps=4,
    )

    _K._q17_mark_parts[(triton.cdiv(n_keys, mark_block),)](
        part_keys,
        flags,
        n_keys,
        dense_size,
        BLOCK_SIZE=mark_block,
        num_warps=4,
    )

    _K._q17_aggregate_qty[(triton.cdiv(n_rows, scan_block),)](
        l_partkey,
        l_quantity,
        flags,
        sum_qty,
        cnt_qty,
        n_rows,
        dense_size,
        BLOCK_SIZE=scan_block,
        num_warps=8,
    )

    _K._q17_sum_price[(triton.cdiv(n_rows, reduce_block),)](
        l_partkey,
        l_quantity,
        l_extendedprice,
        flags,
        sum_qty,
        cnt_qty,
        scale,
        out,
        n_rows,
        dense_size,
        BLOCK_SIZE=reduce_block,
        num_warps=8,
    )

    return out.squeeze(0)


def _query_core(
    l_partkey: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    part_keys: torch.Tensor,
    dense_size: Optional[int] = None,
) -> torch.Tensor:
    """
    Compute TPC-H Q17's scalar aggregate on GPU with Triton.

    The dense membership array replaces Torch sort/searchsorted. Triton performs the
    grouped average build and final filtered price reduction; the returned tensor matches
    the reference expression sum(l_extendedprice) / 7.0 in float64.
    """
    if dense_size is None:
        if int(part_keys.numel()) == 0:
            return torch.zeros((), dtype=torch.float64, device=l_extendedprice.device)
        dense_size = int(torch.max(part_keys).item()) + 1

    total = _launch_q17(
        l_partkey=l_partkey,
        l_quantity=l_quantity,
        l_extendedprice=l_extendedprice,
        part_keys=part_keys,
        dense_size=int(dense_size),
    )
    return total / 7.0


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
        TPC-H Q17. cuDF handles the small string filter on part to obtain matching
        p_partkey values. The bulk lineitem work runs in Triton on GPU: a dense
        membership table is initialized/marked, one fused scan builds quantity sums and
        counts for matching parts, and a second fused scan applies the correlated
        threshold and globally reduces l_extendedprice. The low-selectivity membership
        check allows conditional quantity/price loads and avoids Torch searchsorted,
        scatter temporaries, and materialized filtered lineitem tensors.

    Params:
        tables (dict[str, cudf.DataFrame]): Input TPC-H tables containing "lineitem"
            and "part".
        brand_val (str): Brand filter literal for p_brand.
        container_val (str): Container filter literal for p_container.
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    part_mask = (df_part["p_brand"] == brand_val) & (df_part["p_container"] == container_val)
    df_part_f = df_part[part_mask]

    if len(df_part_f) == 0 or len(df_lineitem) == 0:
        return 0.0

    dense_size = int(df_part["p_partkey"].max()) + 1

    part_keys_t = torch.as_tensor(df_part_f["p_partkey"].to_cupy(), dtype=torch.int64)
    l_partkey_t = torch.as_tensor(df_lineitem["l_partkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    l_extendedprice_t = torch.as_tensor(
        df_lineitem["l_extendedprice"].to_cupy(),
        dtype=torch.float64,
    )

    res = _query_core(
        l_partkey=l_partkey_t,
        l_quantity=l_quantity_t,
        l_extendedprice=l_extendedprice_t,
        part_keys=part_keys_t,
        dense_size=dense_size,
    )
    return float(res.item())
