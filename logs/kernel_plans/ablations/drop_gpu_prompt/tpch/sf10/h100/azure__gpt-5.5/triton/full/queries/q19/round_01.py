import os
import tempfile
import importlib.util
import linecache
from typing import Any

import torch
import triton
import cudf


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _build_part_lut_kernel(
    partkey_ptr,
    code_ptr,
    lut_ptr,
    n_parts,
    max_partkey,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_parts

    pk = tl.load(partkey_ptr + offs, mask=mask, other=-1)
    code = tl.load(code_ptr + offs, mask=mask, other=0)

    valid = mask & (code != 0) & (pk >= 0) & (pk <= max_partkey)
    tl.store(lut_ptr + pk, code, mask=valid)


@triton.jit
def _q19_filtered_lineitem_kernel(
    partkey_ptr,
    quantity_ptr,
    price_ptr,
    discount_ptr,
    lut_ptr,
    out_ptr,
    n_elements,
    max_partkey,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    pk = tl.load(partkey_ptr + offs, mask=mask, other=-1)
    qty = tl.load(quantity_ptr + offs, mask=mask, other=-1.0)

    valid_pk = mask & (pk >= 0) & (pk <= max_partkey)
    code = tl.load(lut_ptr + pk, mask=valid_pk, other=0)

    keep1 = (code == 1) & (qty >= 1.0) & (qty <= 11.0)
    keep2 = (code == 2) & (qty >= 10.0) & (qty <= 20.0)
    keep3 = (code == 3) & (qty >= 20.0) & (qty <= 30.0)
    keep = mask & (keep1 | keep2 | keep3)

    price = tl.load(price_ptr + offs, mask=keep, other=0.0)
    disc = tl.load(discount_ptr + offs, mask=keep, other=0.0)

    one = tl.full((BLOCK_SIZE,), 1.0, tl.float64)
    zero = tl.full((BLOCK_SIZE,), 0.0, tl.float64)
    revenue = tl.where(keep, price * (one - disc), zero)

    tl.atomic_add(out_ptr, tl.sum(revenue))
'''


def _load_kernels() -> Any:
    """Write Triton kernels to a real Python file and import them for JIT compilation."""
    tmpdir = tempfile.mkdtemp(prefix="q19_triton_")
    path = os.path.join(tmpdir, "_q19_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)

    spec = importlib.util.spec_from_file_location("_q19_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to load Triton kernel module for Q19")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _build_part_lut(
    partkey: torch.Tensor,
    code: torch.Tensor,
    max_partkey: int,
) -> torch.Tensor:
    """
    GPU/Triton: build a dense partkey -> Q19 predicate-code lookup table.

    This replaces a large lineitem/part hash join in the hot path with a compact
    indexed gather during the fused scan. cuDF performs string predicate
    evaluation before this helper; Triton performs the device-side LUT fill.
    """
    lut = torch.zeros((max_partkey + 1,), dtype=torch.int32, device=partkey.device)
    n_parts = int(partkey.numel())
    if n_parts == 0:
        return lut

    block_size = 256
    grid = (triton.cdiv(n_parts, block_size),)
    _K._build_part_lut_kernel[grid](
        partkey,
        code,
        lut,
        n_parts,
        max_partkey,
        BLOCK_SIZE=block_size,
        num_warps=4,
    )
    return lut


def _query_core(
    l_partkey: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    part_lut: torch.Tensor,
    max_partkey: int,
) -> torch.Tensor:
    """
    GPU/Triton: fused filtered lookup, projection, and global sum.

    Each Triton program scans a block of already ship-filtered lineitem rows,
    gathers the precomputed part-side category from the dense LUT, applies the
    remaining quantity/category predicates in registers, conditionally loads
    price/discount only for surviving rows, and atomically accumulates one
    float64 revenue sum. This avoids cuDF join materialization and avoids
    PyTorch eager boolean temporaries.
    """
    n_elements = int(l_quantity.numel())
    out = torch.zeros((1,), dtype=torch.float64, device=l_quantity.device)
    if n_elements == 0:
        return out.squeeze(0)

    block_size = 1024
    grid = (triton.cdiv(n_elements, block_size),)
    _K._q19_filtered_lineitem_kernel[grid](
        l_partkey,
        l_quantity,
        l_extendedprice,
        l_discount,
        part_lut,
        out,
        n_elements,
        max_partkey,
        BLOCK_SIZE=block_size,
        num_warps=8,
    )
    return out.squeeze(0)


def run_query(
    tables: dict[str, cudf.DataFrame],
    brand1: str = "Brand#12",
    brand2: str = "Brand#23",
    brand3: str = "Brand#34",
    shipinstruct: str = "DELIVER IN PERSON",
) -> float:
    """
    SQL:
        SELECT sum(l_extendedprice * (1 - l_discount)) AS revenue
        FROM lineitem, part
        WHERE (p_partkey = l_partkey
            AND p_brand = 'Brand#12'
            AND p_container IN ('SM CASE', 'SM BOX', 'SM PACK', 'SM PKG')
            AND l_quantity >= 1 AND l_quantity <= 11
            AND p_size BETWEEN 1 AND 5
            AND l_shipmode IN ('AIR', 'AIR REG')
            AND l_shipinstruct = 'DELIVER IN PERSON')
        OR (p_partkey = l_partkey
            AND p_brand = 'Brand#23'
            AND p_container IN ('MED BAG', 'MED BOX', 'MED PKG', 'MED PACK')
            AND l_quantity >= 10 AND l_quantity <= 20
            AND p_size BETWEEN 1 AND 10
            AND l_shipmode IN ('AIR', 'AIR REG')
            AND l_shipinstruct = 'DELIVER IN PERSON')
        OR (p_partkey = l_partkey
            AND p_brand = 'Brand#34'
            AND p_container IN ('LG CASE', 'LG BOX', 'LG PACK', 'LG PKG')
            AND l_quantity >= 20 AND l_quantity <= 30
            AND p_size BETWEEN 1 AND 15
            AND l_shipmode IN ('AIR', 'AIR REG')
            AND l_shipinstruct = 'DELIVER IN PERSON').

    Description:
        TPC-H Q19 discounted revenue. cuDF handles string predicates and the
        low-selectivity common ship/quantity prefilter. Instead of a cuDF
        lineitem/part join followed by PyTorch eager masks, part-side predicates
        are encoded into a dense GPU LUT keyed by p_partkey, then a fused Triton
        kernel scans filtered lineitem rows, gathers the part code, applies the
        remaining predicates, computes revenue, and reduces in float64. This
        should be faster by avoiding join materialization and by fusing
        filter/project/aggregate with fewer temporaries and conditional loads.

    Params:
        tables: Dictionary containing cuDF DataFrames, specifically "lineitem"
            and "part".
        brand1, brand2, brand3: Brand literals for the three Q19 disjuncts.
        shipinstruct: Ship instruction literal.
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    p_brand = df_part["p_brand"]
    p_container = df_part["p_container"]
    p_size = df_part["p_size"]

    sm_container = (
        (p_container == "SM CASE")
        | (p_container == "SM BOX")
        | (p_container == "SM PACK")
        | (p_container == "SM PKG")
    )
    md_container = (
        (p_container == "MED BAG")
        | (p_container == "MED BOX")
        | (p_container == "MED PKG")
        | (p_container == "MED PACK")
    )
    lg_container = (
        (p_container == "LG CASE")
        | (p_container == "LG BOX")
        | (p_container == "LG PACK")
        | (p_container == "LG PKG")
    )

    part_cond1 = (p_brand == brand1) & sm_container & (p_size >= 1) & (p_size <= 5)
    part_cond2 = (p_brand == brand2) & md_container & (p_size >= 1) & (p_size <= 10)
    part_cond3 = (p_brand == brand3) & lg_container & (p_size >= 1) & (p_size <= 15)

    part_code = (
        part_cond1.astype("int32")
        + (part_cond2.astype("int32") * 2)
        + (part_cond3.astype("int32") * 3)
    ).astype("int32")
    part_keep = part_code != 0

    partkey_s = df_part["p_partkey"][part_keep]
    code_s = part_code[part_keep].astype("int32")
    if len(partkey_s) == 0:
        return 0.0

    max_partkey = int(partkey_s.max())
    partkey_t = torch.as_tensor(partkey_s.to_cupy(), dtype=torch.int64)
    code_t = torch.as_tensor(code_s.to_cupy(), dtype=torch.int32)
    part_lut = _build_part_lut(partkey_t, code_t, max_partkey)

    li_quantity_col = df_lineitem["l_quantity"]
    li_mask = (
        ((df_lineitem["l_shipmode"] == "AIR") | (df_lineitem["l_shipmode"] == "AIR REG"))
        & (df_lineitem["l_shipinstruct"] == shipinstruct)
        & (li_quantity_col >= 1.0)
        & (li_quantity_col <= 30.0)
    )

    li = df_lineitem[li_mask][
        ["l_partkey", "l_quantity", "l_extendedprice", "l_discount"]
    ]
    if len(li) == 0:
        return 0.0

    l_partkey_t = torch.as_tensor(li["l_partkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(li["l_quantity"].to_cupy(), dtype=torch.float64)
    l_extendedprice_t = torch.as_tensor(
        li["l_extendedprice"].to_cupy(), dtype=torch.float64
    )
    l_discount_t = torch.as_tensor(li["l_discount"].to_cupy(), dtype=torch.float64)

    res = _query_core(
        l_partkey_t,
        l_quantity_t,
        l_extendedprice_t,
        l_discount_t,
        part_lut,
        max_partkey,
    )
    return float(res.item())
