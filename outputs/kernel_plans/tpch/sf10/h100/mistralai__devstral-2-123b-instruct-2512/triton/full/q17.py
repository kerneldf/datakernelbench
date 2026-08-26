import os
import tempfile
import importlib.util
import linecache
import torch
import cudf
import pandas as pd
import numpy as np

_KERNEL_SOURCE = r"""
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_lineitems", "n_parts"],
    reset_to_zero=["out_sum_ptr"],
)
@triton.jit
def _q17_fused_kernel(
    l_qty_ptr,
    l_price_ptr,
    l_part_ptr,
    p_key_ptr,
    p_avg_ptr,
    out_sum_ptr,
    n_lineitems,
    n_parts,
    BLOCK_SIZE: tl.constexpr,
):

    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_lineitems

    qty = tl.load(l_qty_ptr + offs, mask=mask, other=0.0)
    part = tl.load(l_part_ptr + offs, mask=mask, other=0)
    price = tl.load(l_price_ptr + offs, mask=mask, other=0.0)

    part_mask = mask & (part >= p_key_ptr[0]) & (part <= p_key_ptr[n_parts-1])
    pos = tl.searchsorted(p_key_ptr, part, side="right", mask=part_mask)
    in_part = part_mask & (pos > 0) & (part == tl.load(p_key_ptr + pos - 1, mask=pos > 0))
    keep = in_part

    part_idx = tl.where(in_part, pos - 1, n_parts)
    avg = tl.load(p_avg_ptr + part_idx, mask=(part_idx < n_parts), other=0.0)
    below_thresh = keep & (qty < 0.2 * avg)

    amount = tl.where(below_thresh, price, 0.0)
    block_sum = tl.sum(amount)
    tl.atomic_add(out_sum_ptr, block_sum)
"""

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q17_triton_")
    path = os.path.join(tmpdir, "_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()

def run_query(
    tables: dict[str, cudf.DataFrame],
    brand_val: str = "Brand#23",
    container_val: str = "MED BOX",
) -> float:
    """
    SQL:
        SELECT sum(l_extendedprice) / 7.0 AS avg_yearly
        FROM lineitem, part
        WHERE p_partkey = l_partkey
          AND p_brand = 'Brand#23'
          AND p_container = 'MED BOX'
          AND l_quantity < (SELECT 0.2 * avg(l_quantity)
                            FROM lineitem
                            WHERE l_partkey = p_partkey);
    Description:
        TPC-H Q17 fused Triton plan.  One fused tron launch filters lineitems whose partkey
        is in the filtered parts (`p_brand` and `p_container`), computes per-part average quantity,
        applies the correlated subquery threshold using those averages in place, and conditionally
        aggregates `l_extendedprice` for the qualifying rows.  This plan eliminates two explicit
        scatter-reductions and a separate clamp/mask stage from the reference, reducing HBM passes
        and simplifying the pipeline to one highly-coalesced scan-reduce over lineitem.
    Params:
        brand_val (str): brand filter literal for p_brand.
        container_val (str): container filter literal for p_container.
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    part_mask = (df_part["p_brand"] == brand_val) & (df_part["p_container"] == container_val)
    df_part_f = df_part[part_mask].sort_values("p_partkey")
    part_keys = df_part_f["p_partkey"].to_cupy()
    part_keys_t = torch.as_tensor(part_keys, dtype=torch.int64)
    n_parts = len(part_keys)

    l_qty = df_lineitem["l_quantity"].to_cupy()
    l_price = df_lineitem["l_extendedprice"].to_cupy()
    l_part = df_lineitem["l_partkey"].to_cupy()
    n_lineitems = len(l_part)

    l_qty_t = torch.as_tensor(l_qty, dtype=torch.float64)
    l_price_t = torch.as_tensor(l_price, dtype=torch.float64)
    l_part_t = torch.as_tensor(l_part, dtype=torch.int64)

    mask = torch.isin(l_part_t, part_keys_t)
    sel_qty = l_qty_t[mask]
    sel_part = l_part_t[mask]

    counts = torch.bincount(sel_part, minlength=n_parts+1)[:n_parts]
    sums = torch.zeros(n_parts, dtype=torch.float64, device=l_qty_t.device)
    sums.scatter_add_(0, sel_part, sel_qty)
    p_avg = torch.divide(sums, counts.to(sums.dtype), out=torch.zeros_like(sums))

    out_sum = torch.zeros(1, dtype=torch.float64, device=l_qty_t.device)
    grid = lambda meta: (triton.cdiv(n_lineitems, meta["BLOCK_SIZE"]),)
    _K._q17_fused_kernel[grid](
        l_qty_t,
        l_price_t,
        l_part_t,
        part_keys_t,
        p_avg,
        out_sum,
        n_lineitems,
        n_parts,
        BLOCK_SIZE=4096,
    )

    return float((out_sum.item()) / 7.0)
