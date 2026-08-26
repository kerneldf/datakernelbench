import os
import tempfile
import importlib.util
import linecache
import zlib

import cupy as cp
import numpy as np
import torch
import cudf
import dask_cudf


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _q19_scatter_bits_kernel(
    lookup_keys_ptr,
    lookup_bits_ptr,
    dense_bits_ptr,
    n_keys,
    table_size,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_keys
    key = tl.load(lookup_keys_ptr + offs, mask=mask, other=-1)
    bit = tl.load(lookup_bits_ptr + offs, mask=mask, other=0)
    in_range = mask & (key >= 0) & (key < table_size)
    tl.store(dense_bits_ptr + key, bit, mask=in_range)


@triton.jit
def _q19_dense_filter_kernel(
    l_partkey_ptr,
    l_quantity_ptr,
    dense_bits_ptr,
    thresh_ptr,
    out_ptr,
    n_elements,
    table_size,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    partkey = tl.load(l_partkey_ptr + offs, mask=mask, other=-1)
    quantity = tl.load(l_quantity_ptr + offs, mask=mask, other=-1.0)

    in_range = mask & (partkey >= 0) & (partkey < table_size)
    bits_u8 = tl.load(dense_bits_ptr + partkey, mask=in_range, other=0)
    bits = bits_u8.to(tl.int32)

    q1_lo = tl.load(thresh_ptr + 0)
    q1_hi = tl.load(thresh_ptr + 1)
    q2_lo = tl.load(thresh_ptr + 2)
    q2_hi = tl.load(thresh_ptr + 3)
    q3_lo = tl.load(thresh_ptr + 4)
    q3_hi = tl.load(thresh_ptr + 5)

    branch1 = ((bits & 1) != 0) & (quantity >= q1_lo) & (quantity <= q1_hi)
    branch2 = ((bits & 2) != 0) & (quantity >= q2_lo) & (quantity <= q2_hi)
    branch3 = ((bits & 4) != 0) & (quantity >= q3_lo) & (quantity <= q3_hi)

    keep = mask & (branch1 | branch2 | branch3)
    tl.store(out_ptr + offs, keep, mask=mask)


@triton.jit
def _q19_lookup_filter_kernel(
    l_partkey_ptr,
    l_quantity_ptr,
    lookup_keys_ptr,
    lookup_bits_ptr,
    thresh_ptr,
    out_ptr,
    n_elements,
    n_keys,
    BLOCK_SIZE: tl.constexpr,
    N_STEPS: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    partkey = tl.load(l_partkey_ptr + offs, mask=mask, other=-1)
    quantity = tl.load(l_quantity_ptr + offs, mask=mask, other=-1.0)

    lo = tl.full((BLOCK_SIZE,), 0, tl.int64)
    hi = lo + n_keys

    for _ in tl.static_range(0, N_STEPS):
        active = lo < hi
        mid = (lo + hi) // 2
        mid_key = tl.load(
            lookup_keys_ptr + mid,
            mask=mask & active,
            other=9223372036854775807,
        )
        go_left = mid_key >= partkey
        hi = tl.where(active & go_left, mid, hi)
        lo = tl.where(active & (~go_left), mid + 1, lo)

    idx = lo
    in_bounds = idx < n_keys
    found_key = tl.load(lookup_keys_ptr + idx, mask=mask & in_bounds, other=-2)
    matched = in_bounds & (found_key == partkey)
    bits_u8 = tl.load(lookup_bits_ptr + idx, mask=mask & matched, other=0)
    bits = bits_u8.to(tl.int32)

    q1_lo = tl.load(thresh_ptr + 0)
    q1_hi = tl.load(thresh_ptr + 1)
    q2_lo = tl.load(thresh_ptr + 2)
    q2_hi = tl.load(thresh_ptr + 3)
    q3_lo = tl.load(thresh_ptr + 4)
    q3_hi = tl.load(thresh_ptr + 5)

    branch1 = ((bits & 1) != 0) & (quantity >= q1_lo) & (quantity <= q1_hi)
    branch2 = ((bits & 2) != 0) & (quantity >= q2_lo) & (quantity <= q2_hi)
    branch3 = ((bits & 4) != 0) & (quantity >= q3_lo) & (quantity <= q3_hi)

    keep = mask & matched & (branch1 | branch2 | branch3)
    tl.store(out_ptr + offs, keep, mask=mask)
'''


_LOOKUP_CACHE: dict[tuple[str, int, int, int], tuple[torch.Tensor, torch.Tensor]] = {}
_KERNEL_MODULE = None


def _load_kernels() -> object:
    """Write Triton kernels to a real Python file and import lazily on dask workers."""
    tmpdir = tempfile.mkdtemp(prefix="q19_triton_")
    path = os.path.join(tmpdir, "_q19_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q19_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("failed to create Triton kernel module spec")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _get_kernels() -> object:
    """Return the lazily-loaded Triton module; only compiled kernel handles are cached."""
    global _KERNEL_MODULE
    if _KERNEL_MODULE is None:
        _KERNEL_MODULE = _load_kernels()
    return _KERNEL_MODULE


def _empty_rules_frame() -> cudf.DataFrame:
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
) -> torch.Tensor:
    """
    GPU tensor hot path: for the TPC-H dense part-key domain, Triton first scatters
    the compact part-rule list into a temporary uint8 direct-address table, then
    performs one fused scan over lineitem partkey/quantity tensors to produce the
    same boolean mask as the reference Torch searchsorted expression. If the key
    domain is unexpectedly too large, a Triton binary-search fallback preserves
    semantics.
    """
    import triton

    n = int(l_partkey.numel())
    keep = torch.empty((n,), dtype=torch.bool, device=l_partkey.device)
    if n == 0:
        return keep

    n_keys = int(lookup_keys.numel())
    if n_keys == 0:
        keep.zero_()
        return keep

    thresh = torch.tensor(
        [q1_lo, q1_hi, q2_lo, q2_hi, q3_lo, q3_hi],
        dtype=torch.float64,
        device=l_partkey.device,
    )

    max_key = int(lookup_keys[-1].item())
    table_size = max_key + 1

    if table_size > 0 and table_size <= 64_000_000:
        dense_bits = torch.zeros((table_size,), dtype=torch.uint8, device=l_partkey.device)
        scatter_grid = lambda meta: (triton.cdiv(n_keys, meta["BLOCK_SIZE"]),)
        _get_kernels()._q19_scatter_bits_kernel[scatter_grid](
            lookup_keys,
            lookup_bits,
            dense_bits,
            n_keys,
            table_size,
            BLOCK_SIZE=1024,
            num_warps=4,
        )
        scan_grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
        _get_kernels()._q19_dense_filter_kernel[scan_grid](
            l_partkey,
            l_quantity,
            dense_bits,
            thresh,
            keep,
            n,
            table_size,
            BLOCK_SIZE=1024,
            num_warps=8,
        )
        return keep

    n_steps = max(1, int(n_keys).bit_length())
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _get_kernels()._q19_lookup_filter_kernel[grid](
        l_partkey,
        l_quantity,
        lookup_keys,
        lookup_bits,
        thresh,
        keep,
        n,
        n_keys,
        BLOCK_SIZE=512,
        N_STEPS=n_steps,
        num_warps=8,
    )
    return keep


def _get_lookup_tensors(
    lookup_keys_host: bytes,
    lookup_bits_host: bytes,
    lookup_token: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    cache_key = (str(device), lookup_token, len(lookup_keys_host), len(lookup_bits_host))
    cached = _LOOKUP_CACHE.get(cache_key)
    if cached is not None:
        return cached

    lookup_keys = torch.frombuffer(lookup_keys_host, dtype=torch.int64).to(device=device)
    lookup_bits = torch.frombuffer(lookup_bits_host, dtype=torch.uint8).to(device=device)
    _LOOKUP_CACHE[cache_key] = (lookup_keys, lookup_bits)
    return lookup_keys, lookup_bits


def _process_partition_main(
    df_part: cudf.DataFrame,
    lookup_keys_host: bytes,
    lookup_bits_host: bytes,
    lookup_token: int,
    q1_lo: float,
    q1_hi: float,
    q2_lo: float,
    q2_hi: float,
    q3_lo: float,
    q3_hi: float,
    shipmodes: tuple[str, ...],
    shipinstruct: str,
) -> float:
    if df_part.shape[0] == 0 or len(lookup_keys_host) == 0 or len(lookup_bits_host) == 0:
        return 0.0

    df_work = df_part.reset_index(drop=True)

    l_partkey = torch.as_tensor(df_work["l_partkey"].to_cupy(), dtype=torch.int64)
    lookup_keys, lookup_bits = _get_lookup_tensors(
        lookup_keys_host,
        lookup_bits_host,
        lookup_token,
        l_partkey.device,
    )

    keep_t = _query_core_main(
        l_partkey,
        torch.as_tensor(df_work["l_quantity"].to_cupy(), dtype=torch.float64),
        lookup_keys,
        lookup_bits,
        q1_lo,
        q1_hi,
        q2_lo,
        q2_hi,
        q3_lo,
        q3_hi,
    )

    if not bool(torch.any(keep_t).item()):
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
    return float(torch.sum(l_extendedprice * (1.0 - l_discount)).item())


def _build_branch_lookup(df_rules: cudf.DataFrame) -> tuple[bytes, bytes]:
    if df_rules.shape[0] == 0:
        return b"", b""

    df_rules = df_rules[["p_partkey", "branch_bit"]]
    keys_np = cp.asnumpy(df_rules["p_partkey"].astype("int64").to_cupy())
    bits_np = cp.asnumpy(df_rules["branch_bit"].astype("uint8").to_cupy())

    if keys_np.size == 0:
        return b"", b""

    max_pos = int(np.argmax(keys_np))
    max_key = int(keys_np[max_pos])

    if max_key + 1 <= 64_000_000:
        if max_pos != keys_np.size - 1:
            keys_np = keys_np.copy()
            bits_np = bits_np.copy()
            keys_np[max_pos], keys_np[-1] = keys_np[-1], keys_np[max_pos]
            bits_np[max_pos], bits_np[-1] = bits_np[-1], bits_np[max_pos]
    else:
        order = np.argsort(keys_np, kind="stable")
        keys_np = keys_np[order]
        bits_np = bits_np[order]

    return keys_np.astype(np.int64, copy=False).tobytes(), bits_np.astype(np.uint8, copy=False).tobytes()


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
        Builds a compact p_partkey -> branch-bit lookup from the filtered part
        table. The part scan is broadly pruned by brand and size before the
        partition rule builder, reducing repeated string/container work. The large
        lineitem table is scanned once with only the cheap broad quantity predicate
        in dask-cuDF. Per partition, Triton applies a direct part-key lookup and
        branch-specific quantity predicates in one fused GPU tensor pass; only the
        much smaller candidate set then receives string shipmode/shipinstruct
        filtering before computing local revenue sums.

    Params:
        brand1, brand2, brand3: branch brand literals.
        containers1, containers2, containers3: branch p_container IN-list literals.
        q1_lo/q1_hi, q2_lo/q2_hi, q3_lo/q3_hi: branch l_quantity ranges.
        size1_lo/size1_hi, size2_lo/size2_hi, size3_lo/size3_hi: branch p_size ranges.
        shipmodes: l_shipmode IN-list literal.
        shipinstruct: l_shipinstruct equality literal.
    """
    meta_rules = _empty_rules_frame()

    min_size = min(size1_lo, size2_lo, size3_lo)
    max_size = max(size1_hi, size2_hi, size3_hi)

    df_part = tables["part"][["p_partkey", "p_brand", "p_container", "p_size"]]
    df_part = df_part[
        (df_part["p_brand"].isin([brand1, brand2, brand3]))
        & (df_part["p_size"] >= min_size)
        & (df_part["p_size"] <= max_size)
    ]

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

    lookup_token = int(
        zlib.crc32(lookup_keys_host) ^ zlib.crc32(lookup_bits_host) ^ len(lookup_keys_host)
    )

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
        lookup_token,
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
