from __future__ import annotations

import os
import tempfile
import importlib.util
import linecache
from typing import Any

import cupy as cp
import torch
import triton
import cudf
import dask_cudf


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _q19_mask_kernel(
    partkey_ptr,
    quantity_ptr,
    lookup_keys_ptr,
    lookup_bits_ptr,
    thresh_ptr,
    out_mask_ptr,
    count_ptr,
    n_elements,
    n_keys,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    row_mask = offs < n_elements

    partkey = tl.load(partkey_ptr + offs, mask=row_mask, other=0).to(tl.int64)
    qty = tl.load(quantity_ptr + offs, mask=row_mask, other=-1.0)

    q1_lo = tl.load(thresh_ptr + 0)
    q1_hi = tl.load(thresh_ptr + 1)
    q2_lo = tl.load(thresh_ptr + 2)
    q2_hi = tl.load(thresh_ptr + 3)
    q3_lo = tl.load(thresh_ptr + 4)
    q3_hi = tl.load(thresh_ptr + 5)

    lo = tl.full((BLOCK_SIZE,), 0, tl.int64)
    hi = tl.full((BLOCK_SIZE,), 0, tl.int64) + n_keys

    # Lower-bound binary search over sorted filtered part keys. 32 fixed
    # iterations covers int32-sized TPCH part domains and avoids Python-side
    # loops or Torch searchsorted temporaries.
    for _ in tl.static_range(0, 32):
        active = row_mask & (lo < hi)
        mid = (lo + hi) // 2
        key_mid = tl.load(lookup_keys_ptr + mid, mask=active, other=0).to(tl.int64)
        go_right = active & (key_mid < partkey)
        go_left = active & (key_mid >= partkey)
        lo = tl.where(go_right, mid + 1, lo)
        hi = tl.where(go_left, mid, hi)

    idx = lo
    in_bounds = row_mask & (idx < n_keys)
    found_key = tl.load(lookup_keys_ptr + idx, mask=in_bounds, other=-1).to(tl.int64)
    found_bits = tl.load(lookup_bits_ptr + idx, mask=in_bounds, other=0).to(tl.int32)
    matched = in_bounds & (found_key == partkey)

    branch1 = matched & ((found_bits & 1) != 0) & (qty >= q1_lo) & (qty <= q1_hi)
    branch2 = matched & ((found_bits & 2) != 0) & (qty >= q2_lo) & (qty <= q2_hi)
    branch3 = matched & ((found_bits & 4) != 0) & (qty >= q3_lo) & (qty <= q3_hi)
    keep = branch1 | branch2 | branch3

    tl.store(out_mask_ptr + offs, keep, mask=row_mask)
    cnt = tl.sum(tl.where(keep, 1, 0))
    tl.atomic_add(count_ptr, cnt.to(tl.int64))


@triton.jit
def _q19_sum_kernel(
    price_ptr,
    discount_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    price = tl.load(price_ptr + offs, mask=mask, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=mask, other=0.0)
    revenue = price * (1.0 - discount)

    tl.atomic_add(out_ptr, tl.sum(tl.where(mask, revenue, 0.0)))
'''


_KERNEL_MODULE: Any | None = None


def _load_kernels() -> Any:
    """Load Triton kernels from a real on-disk Python file for worker-safe JIT."""
    tmpdir = tempfile.mkdtemp(prefix="q19_triton_")
    path = os.path.join(tmpdir, "_q19_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q19_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to create import spec for Triton Q19 kernels")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _get_kernels() -> Any:
    """Return the lazily compiled Triton module; only compiled-kernel state is cached."""
    global _KERNEL_MODULE
    if _KERNEL_MODULE is None:
        _KERNEL_MODULE = _load_kernels()
    return _KERNEL_MODULE


def _empty_rules_frame() -> cudf.DataFrame:
    """Create the empty cuDF schema for the partition-local filtered part rules."""
    return cudf.DataFrame(
        {
            "p_partkey": cudf.Series(dtype="int64"),
            "branch_bit": cudf.Series(dtype="uint8"),
        }
    )


def _process_partition_rules(
    df_part: cudf.DataFrame,
    brand1: str,
    brand2: str,
    brand3: str,
    containers1: tuple[str, ...],
    containers2: tuple[str, ...],
    containers3: tuple[str, ...],
    size1_lo: int,
    size1_hi: int,
    size2_lo: int,
    size2_hi: int,
    size3_lo: int,
    size3_hi: int,
) -> cudf.DataFrame:
    """
    Partition cuDF stage for the small part table.

    Runs on each dask-cuDF partition and emits only p_partkey plus a compact
    three-branch bit mask. This keeps the large lineitem hot path numeric and
    lookup-based while preserving the SQL OR semantics.
    """
    if df_part.shape[0] == 0:
        return _empty_rules_frame()

    m1 = (
        (df_part["p_brand"] == brand1)
        & (df_part["p_container"].isin(list(containers1)))
        & (df_part["p_size"] >= size1_lo)
        & (df_part["p_size"] <= size1_hi)
    )
    m2 = (
        (df_part["p_brand"] == brand2)
        & (df_part["p_container"].isin(list(containers2)))
        & (df_part["p_size"] >= size2_lo)
        & (df_part["p_size"] <= size2_hi)
    )
    m3 = (
        (df_part["p_brand"] == brand3)
        & (df_part["p_container"].isin(list(containers3)))
        & (df_part["p_size"] >= size3_lo)
        & (df_part["p_size"] <= size3_hi)
    )

    branch_bit = (
        (m1.astype("uint8") * 1)
        + (m2.astype("uint8") * 2)
        + (m3.astype("uint8") * 4)
    ).astype("uint8")
    keep = branch_bit != 0

    if int(keep.sum()) == 0:
        return _empty_rules_frame()

    out = cudf.DataFrame()
    out["p_partkey"] = df_part.loc[keep, "p_partkey"].astype("int64").reset_index(drop=True)
    out["branch_bit"] = branch_bit.loc[keep].astype("uint8").reset_index(drop=True)
    return out


def _build_branch_lookup(df_rules: cudf.DataFrame) -> tuple[bytes, bytes]:
    """
    Materialize the small filtered part lookup as host bytes.

    This is recomputed on every run_query call, not cached. The bytes are
    pickle-safe dask arguments and are copied to GPU inside each lineitem
    partition task.
    """
    if df_rules.shape[0] == 0:
        return b"", b""

    df_rules = df_rules[["p_partkey", "branch_bit"]].sort_values("p_partkey")
    keys_np = cp.asnumpy(df_rules["p_partkey"].astype("int64").to_cupy())
    bits_np = cp.asnumpy(df_rules["branch_bit"].astype("uint8").to_cupy())
    return keys_np.tobytes(), bits_np.tobytes()


def _lookup_tensors_from_host(
    lookup_keys_host: bytes,
    lookup_bits_host: bytes,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Convert pickle-safe host lookup bytes to GPU tensors for the current task.

    No input-derived tensor is cached across calls; this avoids result or scan
    caching while still allowing the Triton kernel module itself to be reused.
    """
    lookup_keys = torch.frombuffer(lookup_keys_host, dtype=torch.int64).to(device=device)
    lookup_bits = torch.frombuffer(lookup_bits_host, dtype=torch.uint8).to(device=device)
    return lookup_keys, lookup_bits


def _query_core_main(
    l_partkey: torch.Tensor,
    l_quantity: torch.Tensor,
    lookup_keys: torch.Tensor,
    lookup_bits: torch.Tensor,
    q1_lo: float,
    q1_hi: float,
    q2_lo: float,
    q2_hi: float,
    q3_lo: float,
    q3_hi: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    GPU tensor/Triton stage for the large lineitem scan predicate.

    A single fused Triton pass performs sorted part-key lookup, applies all
    branch-specific quantity predicates, writes the boolean mask for cuDF string
    post-filtering, and counts matches. This replaces Torch searchsorted plus
    several temporary boolean tensors with one coalesced partition scan.
    """
    n = int(l_partkey.numel())
    keep = torch.empty(n, dtype=torch.bool, device=l_partkey.device)
    count = torch.zeros(1, dtype=torch.int64, device=l_partkey.device)
    if n == 0 or int(lookup_keys.numel()) == 0:
        if n:
            keep.zero_()
        return keep, count

    thresh = torch.tensor(
        [q1_lo, q1_hi, q2_lo, q2_hi, q3_lo, q3_hi],
        dtype=torch.float64,
        device=l_partkey.device,
    )
    block_size = 512
    grid = (triton.cdiv(n, block_size),)
    _get_kernels()._q19_mask_kernel[grid](
        l_partkey,
        l_quantity,
        lookup_keys,
        lookup_bits,
        thresh,
        keep,
        count,
        n,
        int(lookup_keys.numel()),
        BLOCK_SIZE=block_size,
        num_warps=8,
    )
    return keep, count


def _query_core_sum(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
) -> torch.Tensor:
    """
    GPU tensor/Triton revenue aggregation over rows that passed string filters.

    The kernel fuses projection l_extendedprice * (1 - l_discount) with a
    block reduction and one FP64 atomic per block, avoiding Torch temporary
    vectors for the final candidate revenue sum.
    """
    n = int(l_extendedprice.numel())
    out = torch.zeros(1, dtype=torch.float64, device=l_extendedprice.device)
    if n == 0:
        return out.squeeze(0)

    block_size = 1024
    grid = (triton.cdiv(n, block_size),)
    _get_kernels()._q19_sum_kernel[grid](
        l_extendedprice,
        l_discount,
        out,
        n,
        BLOCK_SIZE=block_size,
        num_warps=8,
    )
    return out.squeeze(0)


def _process_partition_main(
    df_part: cudf.DataFrame,
    lookup_keys_host: bytes,
    lookup_bits_host: bytes,
    q1_lo: float,
    q1_hi: float,
    q2_lo: float,
    q2_hi: float,
    q3_lo: float,
    q3_hi: float,
    shipmodes: tuple[str, ...],
    shipinstruct: str,
) -> float:
    """
    Partition cuDF + Triton worker for lineitem.

    cuDF owns partition slicing and the late string predicates. Triton owns the
    hot numeric scan: part-key binary search, branch quantity mask, and final
    FP64 revenue aggregation. String filtering is delayed until after the
    selective numeric/part predicate, so the expensive string columns are only
    evaluated for candidate rows as in the reference plan.
    """
    if df_part.shape[0] == 0 or len(lookup_keys_host) == 0 or len(lookup_bits_host) == 0:
        return 0.0

    df_work = df_part.reset_index(drop=True)

    l_partkey = torch.as_tensor(df_work["l_partkey"].to_cupy(), dtype=torch.int64)
    l_quantity = torch.as_tensor(df_work["l_quantity"].to_cupy(), dtype=torch.float64)

    lookup_keys, lookup_bits = _lookup_tensors_from_host(
        lookup_keys_host,
        lookup_bits_host,
        l_partkey.device,
    )

    keep_t, count_t = _query_core_main(
        l_partkey,
        l_quantity,
        lookup_keys,
        lookup_bits,
        q1_lo,
        q1_hi,
        q2_lo,
        q2_hi,
        q3_lo,
        q3_hi,
    )

    if int(count_t.item()) == 0:
        return 0.0

    candidates = df_work[cudf.Series(keep_t)]
    candidates = candidates[
        (candidates["l_shipmode"].isin(list(shipmodes)))
        & (candidates["l_shipinstruct"] == shipinstruct)
    ]

    if candidates.shape[0] == 0:
        return 0.0

    l_extendedprice = torch.as_tensor(candidates["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_discount = torch.as_tensor(candidates["l_discount"].to_cupy(), dtype=torch.float64)
    return float(_query_core_sum(l_extendedprice, l_discount).item())


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    brand1: str = "Brand#12",
    brand2: str = "Brand#23",
    brand3: str = "Brand#34",
    containers1: tuple[str, ...] = ("SM CASE", "SM BOX", "SM PACK", "SM PKG"),
    containers2: tuple[str, ...] = ("MED BAG", "MED BOX", "MED PKG", "MED PACK"),
    containers3: tuple[str, ...] = ("LG CASE", "LG BOX", "LG PACK", "LG PKG"),
    q1_lo: float = 1.0,
    q1_hi: float = 11.0,
    q2_lo: float = 10.0,
    q2_hi: float = 20.0,
    q3_lo: float = 20.0,
    q3_hi: float = 30.0,
    size1_lo: int = 1,
    size1_hi: int = 5,
    size2_lo: int = 1,
    size2_hi: int = 10,
    size3_lo: int = 1,
    size3_hi: int = 15,
    shipmodes: tuple[str, ...] = ("AIR", "AIR REG"),
    shipinstruct: str = "DELIVER IN PERSON",
) -> float:
    """
    SQL:
        SELECT
            sum(l_extendedprice * (1 - l_discount)) AS revenue
        FROM
            lineitem,
            part
        WHERE (p_partkey = l_partkey
            AND p_brand = 'Brand#12'
            AND p_container IN ('SM CASE', 'SM BOX', 'SM PACK', 'SM PKG')
            AND l_quantity >= 1
            AND l_quantity <= 1 + 10
            AND p_size BETWEEN 1 AND 5
            AND l_shipmode IN ('AIR', 'AIR REG')
            AND l_shipinstruct = 'DELIVER IN PERSON')
            OR (p_partkey = l_partkey
                AND p_brand = 'Brand#23'
                AND p_container IN ('MED BAG', 'MED BOX', 'MED PKG', 'MED PACK')
                AND l_quantity >= 10
                AND l_quantity <= 10 + 10
                AND p_size BETWEEN 1 AND 10
                AND l_shipmode IN ('AIR', 'AIR REG')
                AND l_shipinstruct = 'DELIVER IN PERSON')
            OR (p_partkey = l_partkey
                AND p_brand = 'Brand#34'
                AND p_container IN ('LG CASE', 'LG BOX', 'LG PACK', 'LG PKG')
                AND l_quantity >= 20
                AND l_quantity <= 20 + 10
                AND p_size BETWEEN 1 AND 15
                AND l_shipmode IN ('AIR', 'AIR REG')
                AND l_shipinstruct = 'DELIVER IN PERSON');

    Description:
        dask-cuDF first filters the small part table into a sorted
        p_partkey -> branch-bit lookup and applies the broad lineitem quantity
        range for column pruning. Each lineitem partition then converts numeric
        cuDF columns to GPU tensors and uses Triton for the hot path: one fused
        kernel does part-key binary search plus branch quantity predicates and
        produces a candidate mask; cuDF evaluates the common string predicates
        only on those candidates; a second small Triton reduction computes the
        FP64 revenue sum. This removes Torch searchsorted and multiple large
        temporary masks from the memory-bound scan while preserving the
        reference's delayed string filtering strategy.

    Params:
        brand1, brand2, brand3: branch brand literals.
        containers1, containers2, containers3: branch p_container IN-list literals.
        q1_lo/q1_hi, q2_lo/q2_hi, q3_lo/q3_hi: branch l_quantity ranges.
        size1_lo/size1_hi, size2_lo/size2_hi, size3_lo/size3_hi: branch p_size ranges.
        shipmodes: l_shipmode IN-list literal.
        shipinstruct: l_shipinstruct equality literal.
    """
    meta_rules = _empty_rules_frame()

    df_part = tables["part"][["p_partkey", "p_brand", "p_container", "p_size"]]
    df_rules = df_part.map_partitions(
        _process_partition_rules,
        brand1,
        brand2,
        brand3,
        containers1,
        containers2,
        containers3,
        size1_lo,
        size1_hi,
        size2_lo,
        size2_hi,
        size3_lo,
        size3_hi,
        meta=meta_rules,
    )

    lookup_keys_host, lookup_bits_host = _build_branch_lookup(df_rules.compute())
    if len(lookup_keys_host) == 0 or len(lookup_bits_host) == 0:
        return 0.0

    min_q = min(q1_lo, q2_lo, q3_lo)
    max_q = max(q1_hi, q2_hi, q3_hi)

    df_lineitem = tables["lineitem"]
    df_lineitem = df_lineitem[
        (df_lineitem["l_quantity"] >= min_q)
        & (df_lineitem["l_quantity"] <= max_q)
    ][
        [
            "l_partkey",
            "l_quantity",
            "l_extendedprice",
            "l_discount",
            "l_shipmode",
            "l_shipinstruct",
        ]
    ]

    partials = df_lineitem.map_partitions(
        _process_partition_main,
        lookup_keys_host,
        lookup_bits_host,
        q1_lo,
        q1_hi,
        q2_lo,
        q2_hi,
        q3_lo,
        q3_hi,
        shipmodes,
        shipinstruct,
        meta=float,
    )

    return float(partials.sum().compute())

