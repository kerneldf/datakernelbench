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
def _q19_revenue_kernel(
    qgrp_ptr,
    quantity_ptr,
    price_ptr,
    discount_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    qgrp = tl.load(qgrp_ptr + offs, mask=mask, other=0)
    quantity = tl.load(quantity_ptr + offs, mask=mask, other=-1.0)

    keep1 = (qgrp == 1) & (quantity >= 1.0) & (quantity <= 11.0)
    keep2 = (qgrp == 2) & (quantity >= 10.0) & (quantity <= 20.0)
    keep3 = (qgrp == 3) & (quantity >= 20.0) & (quantity <= 30.0)
    keep = mask & (keep1 | keep2 | keep3)

    price = tl.load(price_ptr + offs, mask=keep, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=keep, other=0.0)
    revenue = tl.where(keep, price * (1.0 - discount), 0.0)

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
        raise ImportError("Unable to create import spec for Triton kernels")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _bool(s: cudf.Series) -> cudf.Series:
    """cuDF helper: make nullable boolean predicates safe for filtering on the GPU dataframe side."""
    return s.fillna(False)


def _build_qualified_part(
    df_part: cudf.DataFrame,
    brand1: str,
    brand2: str,
    brand3: str,
) -> cudf.DataFrame:
    """
    Run part-table string predicates in cuDF and return only part keys that can contribute.

    cuDF handles string comparisons and produces a compact numeric query group:
    1 = Brand#12/small-container/size<=5 path,
    2 = Brand#23/medium-container/size<=10 path,
    3 = Brand#34/large-container/size<=15 path.

    This is faster than carrying strings through the join and encoding after the join because it
    shrinks the build/probe input and leaves the large post-join scan as numeric-only Triton work.
    """
    p_brand = df_part["p_brand"]
    p_container = df_part["p_container"]
    p_size = df_part["p_size"]

    brand_id = (
        _bool(p_brand == brand1).astype("int32") * 12
        + _bool(p_brand == brand2).astype("int32") * 23
        + _bool(p_brand == brand3).astype("int32") * 34
    )

    small_container = _bool(p_container.isin(["SM CASE", "SM BOX", "SM PACK", "SM PKG"]))
    medium_container = _bool(p_container.isin(["MED BAG", "MED BOX", "MED PKG", "MED PACK"]))
    large_container = _bool(p_container.isin(["LG CASE", "LG BOX", "LG PACK", "LG PKG"]))

    container_grp = (
        small_container.astype("int32") * 1
        + medium_container.astype("int32") * 2
        + large_container.astype("int32") * 3
    )

    cond1 = _bool(
        (brand_id == 12)
        & (container_grp == 1)
        & (p_size >= 1)
        & (p_size <= 5)
    )
    cond2 = _bool(
        (brand_id == 23)
        & (container_grp == 2)
        & (p_size >= 1)
        & (p_size <= 10)
    )
    cond3 = _bool(
        (brand_id == 34)
        & (container_grp == 3)
        & (p_size >= 1)
        & (p_size <= 15)
    )

    qgrp = (
        cond1.astype("int32") * 1
        + cond2.astype("int32") * 2
        + cond3.astype("int32") * 3
    )
    part_mask = qgrp > 0

    pt = cudf.DataFrame()
    pt["p_partkey"] = df_part["p_partkey"]
    pt["_qgrp"] = qgrp
    return pt[part_mask]


def _build_filtered_lineitem(
    df_lineitem: cudf.DataFrame,
    shipinstruct: str,
) -> cudf.DataFrame:
    """
    Run common lineitem predicates in cuDF before the join.

    String predicates are left to cuDF.  The safe quantity union [1, 30] is also applied before
    joining because no SQL disjunct can match outside that range; group-specific quantity checks
    remain in the fused Triton aggregation kernel.
    """
    shipmode_mask = _bool(df_lineitem["l_shipmode"].isin(["AIR", "AIR REG"]))
    instruct_mask = _bool(df_lineitem["l_shipinstruct"] == shipinstruct)
    quantity = df_lineitem["l_quantity"]
    quantity_union = _bool((quantity >= 1.0) & (quantity <= 30.0))
    mask = shipmode_mask & instruct_mask & quantity_union

    return df_lineitem.loc[
        mask,
        ["l_partkey", "l_quantity", "l_extendedprice", "l_discount"],
    ]


def _launch_q19_revenue(
    qgrp: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    block_size: int = 4096,
) -> torch.Tensor:
    """
    Launch one fused Triton GPU kernel for filter/project/reduce.

    The scan is memory-bound, so the kernel keeps group-specific quantity predicates in registers,
    conditionally loads price/discount only for rows that pass, computes revenue in fp64, and emits
    one atomic fp64 partial sum per Triton program instead of materializing masks/revenue vectors.
    """
    n = int(l_quantity.numel())
    out = torch.zeros(1, dtype=torch.float64, device=l_quantity.device)
    if n == 0:
        return out.squeeze(0)

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q19_revenue_kernel[grid](
        qgrp,
        l_quantity,
        l_extendedprice,
        l_discount,
        out,
        n,
        BLOCK_SIZE=block_size,
        num_warps=8,
    )
    return out.squeeze(0)


def _query_core(
    qgrp: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
) -> torch.Tensor:
    """
    GPU core for TPC-H Q19 after cuDF string filtering and join.

    Runs entirely in Triton on GPU tensors and fuses the remaining numeric filter, projection
    l_extendedprice * (1 - l_discount), and global fp64 aggregation into a single pass.
    """
    return _launch_q19_revenue(qgrp, l_quantity, l_extendedprice, l_discount)


def _joined_to_tensors(
    joined: cudf.DataFrame,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert joined cuDF numeric columns to GPU Torch tensors consumed by the Triton kernel."""
    qgrp = torch.as_tensor(joined["_qgrp"].to_cupy(), dtype=torch.int32)
    l_quantity = torch.as_tensor(joined["l_quantity"].to_cupy(), dtype=torch.float64)
    l_extendedprice = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_discount = torch.as_tensor(joined["l_discount"].to_cupy(), dtype=torch.float64)
    return qgrp, l_quantity, l_extendedprice, l_discount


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
               AND l_shipinstruct = 'DELIVER IN PERSON');

    Description:
        TPC-H Q19 discounted revenue.  cuDF performs the string-heavy filtering and the partkey
        join, while pushing all part-only predicates before the join and applying the safe
        lineitem quantity union to reduce rows.  The post-join numeric hot path runs in one fused
        Triton GPU kernel that applies the remaining quantity-range predicate, conditionally loads
        revenue columns, projects revenue, and performs an fp64 global reduction.  This avoids the
        reference plan's multiple eager Torch mask/revenue temporaries and extra HBM passes.

    Params:
        tables: dict containing cuDF DataFrames "lineitem" and "part".
        brand1, brand2, brand3: brand literals for the three SQL disjuncts.
        shipinstruct: lineitem ship instruction literal.
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    li = _build_filtered_lineitem(df_lineitem, shipinstruct)
    if len(li) == 0:
        return 0.0

    pt = _build_qualified_part(df_part, brand1, brand2, brand3)
    if len(pt) == 0:
        return 0.0

    joined = li.merge(pt, left_on="l_partkey", right_on="p_partkey")
    if len(joined) == 0:
        return 0.0

    qgrp, l_quantity, l_extendedprice, l_discount = _joined_to_tensors(joined)
    result = _query_core(qgrp, l_quantity, l_extendedprice, l_discount)
    return float(result.item())
