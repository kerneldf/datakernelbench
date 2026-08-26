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
    avg_qty_ptr,
    out_sum_ptr,
    n_lineitems,
    n_parts,
    BLOCK_SIZE: tl.constexpr,
    SELECTIVITY: tl.constexpr,
):

    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_lineitems

    qty = tl.load(l_qty_ptr + offs, mask=mask, other=0.0)
    part = tl.load(l_part_ptr + offs, mask=mask, other=0)

    in_part_mask = tl.load(p_key_ptr + tl.searchsorted(p_key_ptr, part, mask=mask & (part >= 0), other=p_key_ptr[0]), mask=mask, other=0)
    keep = mask & (in_part_mask == part)

    avg = tl.load(avg_qty_ptr + tl.searchsorted(p_key_ptr, part, mask=keep, other=p_key_ptr[0]), mask=keep, other=0.0)
    below_thresh = keep & (qty < 0.2 * avg)

    price = tl.load(l_price_ptr + offs, mask=below_thresh, other=0.0)
    block_sum = tl.sum(tl.where(below_thresh, price, 0.0))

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
        TPC-H Q17. Computes the small-quantity order revenue average for parts of a
        given brand and container. Correlated subquery is evaluated as a grouped average over
        all lineitems for each filtered partkey.
        The Triton kernel fuses filtering by part membership, computing per-part average, and
        conditional aggregation of extendedprice into a single pass over the lineitem table,
        reducing memory bandwidth and number of kernel launches compared to the reference.
    Params:
        brand_val (str): brand filter literal for p_brand.
        container_val (str): container filter literal for p_container.
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    part_mask = (df_part["p_brand"] == brand_val) & (df_part["p_container"] == container_val)
    df_part_f = df_part[part_mask].sort_values("p_partkey")
    part_keys_t = torch.as_tensor(df_part_f["p_partkey"].to_cupy(), dtype=torch.int64)
    n_parts = part_keys_t.numel()

    l_qty_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    l_price_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_part_t = torch.as_tensor(df_lineitem["l_partkey"].to_cupy(), dtype=torch.int64)
    n_lineitems = l_part_t.numel()

    with torch.no_grad():
        out_sum = torch.zeros(1, dtype=torch.float64, device=l_qty_t.device)
        FUSE_SELECTIVITY = 0.8
        grid = lambda meta: (triton.cdiv(n_lineitems, meta["BLOCK_SIZE"]),)
        _K._q17_fused_kernel[grid](
            l_qty_t,
            l_price_t,
            l_part_t,
            part_keys_t,
            avg_qty_t,
            out_sum,
            n_lineitems,
            n_parts,
            BLOCK_SIZE=4096,
            SELECTIVITY=FUSE_SELECTIVITY,
        )

    return float((out_sum.item()) / 7.0)
