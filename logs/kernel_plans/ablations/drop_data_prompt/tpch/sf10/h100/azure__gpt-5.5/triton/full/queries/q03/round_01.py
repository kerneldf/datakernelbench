import os
import tempfile
import importlib.util
import linecache
from types import ModuleType

import cupy as cp
import cudf
import pandas as pd
import torch
import triton


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _q3_hash_agg_kernel(
    l_orderkey_ptr,
    o_orderdate_days_ptr,
    o_shippriority_ptr,
    extendedprice_ptr,
    discount_ptr,
    table_key_ptr,
    table_revenue_ptr,
    table_orderdate_days_ptr,
    table_shippriority_ptr,
    table_size,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    MAX_PROBES: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = offs < n_elements

    empty_key = -1

    lk = tl.load(l_orderkey_ptr + offs, mask=valid, other=empty_key)
    od = tl.load(o_orderdate_days_ptr + offs, mask=valid, other=0)
    sp = tl.load(o_shippriority_ptr + offs, mask=valid, other=0)

    price = tl.load(extendedprice_ptr + offs, mask=valid, other=0.0)
    disc = tl.load(discount_ptr + offs, mask=valid, other=0.0)
    revenue = price * (1.0 - disc)

    active = valid

    # 64-bit odd LCG constants below are < 2^63, so they are safe Triton int64 literals.
    # The table size is a power of two; multiplication by an odd constant is a good
    # permutation of low bits, and linear probing resolves collisions.
    for probe in tl.static_range(0, MAX_PROBES):
        cas_key = tl.where(active, lk, empty_key)
        h = cas_key * 6364136223846793005 + 1442695040888963407
        slot = (h + probe) & (table_size - 1)

        old = tl.atomic_cas(table_key_ptr + slot, empty_key, cas_key, sem="relaxed")
        was_empty = old == empty_key
        same_key = old == lk
        take = active & (was_empty | same_key)

        tl.store(table_orderdate_days_ptr + slot, od, mask=take & was_empty)
        tl.store(table_shippriority_ptr + slot, sp, mask=take & was_empty)
        tl.atomic_add(table_revenue_ptr + slot, revenue, sem="relaxed", mask=take)

        active = active & (~take)
'''


def _load_kernels() -> ModuleType:
    """Write Triton kernels to a real Python file and import them for JIT compilation."""
    tmpdir = tempfile.mkdtemp(prefix="q3_triton_")
    path = os.path.join(tmpdir, "_q3_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q3_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to create import spec for Triton Q3 kernels")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _next_power_of_two(x: int) -> int:
    """Return the next power-of-two integer at least x."""
    if x <= 1:
        return 1
    return 1 << (x - 1).bit_length()


def _torch_series(t: torch.Tensor) -> cudf.Series:
    """Create a cuDF Series as a zero-copy GPU view of a contiguous CUDA torch tensor."""
    return cudf.Series(cp.from_dlpack(t.detach()))


def _empty_result() -> cudf.DataFrame:
    """Return an empty result frame with the exact SQL output columns and dtypes."""
    return cudf.DataFrame(
        {
            "l_orderkey": cudf.Series([], dtype="int64"),
            "revenue": cudf.Series([], dtype="float64"),
            "o_orderdate": cudf.Series([], dtype="datetime64[s]"),
            "o_shippriority": cudf.Series([], dtype="int32"),
        }
    )


def _launch_q3_hash_agg(
    l_orderkey: torch.Tensor,
    o_orderdate_days: torch.Tensor,
    o_shippriority: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    block_size: int = 256,
    max_probes: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Run the GPU hot path in Triton.

    This is a fused projection + hash aggregation kernel: each joined lineitem/order row
    computes revenue in registers and atomically accumulates it into a GPU hash table keyed
    by l_orderkey. For TPC-H, o_orderkey is unique, so grouping by l_orderkey is equivalent
    to grouping by (l_orderkey, o_orderdate, o_shippriority). This avoids the reference
    PyTorch path's mask materialization, stacked-key construction, torch.unique, inverse
    allocation, and scatter pass.
    """
    n = int(l_orderkey.numel())
    device = l_orderkey.device
    table_size = _next_power_of_two(max(16, n * 4))

    table_key = torch.full((table_size,), -1, dtype=torch.int64, device=device)
    table_revenue = torch.zeros((table_size,), dtype=torch.float64, device=device)
    table_orderdate_days = torch.empty((table_size,), dtype=torch.int32, device=device)
    table_shippriority = torch.empty((table_size,), dtype=torch.int32, device=device)

    grid = (triton.cdiv(n, block_size),)
    _K._q3_hash_agg_kernel[grid](
        l_orderkey,
        o_orderdate_days,
        o_shippriority,
        l_extendedprice,
        l_discount,
        table_key,
        table_revenue,
        table_orderdate_days,
        table_shippriority,
        table_size,
        n,
        BLOCK_SIZE=block_size,
        MAX_PROBES=max_probes,
        num_warps=8,
    )

    return table_key, table_revenue, table_orderdate_days, table_shippriority


def run_query(
    tables: dict[str, cudf.DataFrame],
    mktsegment: str = "BUILDING",
    orderdate_hi: str = "1995-03-15",
    shipdate_lo: str = "1995-03-15",
    top_n: int = 10,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT l_orderkey,
               sum(l_extendedprice * (1 - l_discount)) AS revenue,
               o_orderdate,
               o_shippriority
        FROM customer, orders, lineitem
        WHERE c_mktsegment = 'BUILDING'
          AND c_custkey = o_custkey
          AND l_orderkey = o_orderkey
          AND o_orderdate < CAST('1995-03-15' AS date)
          AND l_shipdate > CAST('1995-03-15' AS date)
        GROUP BY l_orderkey, o_orderdate, o_shippriority
        ORDER BY revenue DESC, o_orderdate
        LIMIT 10;

    Description:
        TPC-H Q3 - Shipping Priority. cuDF performs string filtering, date predicate
        pushdown, and the two relational joins. The bulk post-join projection and
        aggregation run in a fused Triton GPU kernel: revenue is computed directly from
        l_extendedprice and l_discount and accumulated into a hash table in one pass.
        This should be faster than the reference hot path because it avoids PyTorch
        boolean-mask temporaries, stacked composite-key materialization, torch.unique,
        inverse-index allocation, and scatter_add over a separate pass. The scan is
        memory-bound on H100, so reducing intermediate HBM traffic and fusing projection
        with aggregation is the primary optimization.

    Params:
        tables (dict[str, cudf.DataFrame]): Input TPC-H tables containing customer,
            orders, and lineitem.
        mktsegment (str): Customer market segment filter.
        orderdate_hi (str): Exclusive upper bound on o_orderdate.
        shipdate_lo (str): Exclusive lower bound on l_shipdate.
        top_n (int): LIMIT value.
    """
    if int(top_n) <= 0:
        return _empty_result()

    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    orderdate_hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)

    cust_f = df_customer.loc[
        df_customer["c_mktsegment"] == mktsegment,
        ["c_custkey"],
    ]

    o_orderdate_days_all = (df_orders["o_orderdate"].astype("int64") // 86400).astype(
        "int32"
    )
    orders_mask = o_orderdate_days_all < orderdate_hi_days
    orders_f = df_orders.loc[
        orders_mask,
        ["o_orderkey", "o_custkey", "o_shippriority"],
    ].copy()
    orders_f["_o_orderdate_days"] = o_orderdate_days_all.loc[orders_mask]

    l_shipdate_days_all = (df_lineitem["l_shipdate"].astype("int64") // 86400).astype(
        "int32"
    )
    lineitem_mask = l_shipdate_days_all > shipdate_lo_days
    lineitem_f = df_lineitem.loc[
        lineitem_mask,
        ["l_orderkey", "l_extendedprice", "l_discount"],
    ]

    co = cust_f.merge(orders_f, left_on="c_custkey", right_on="o_custkey")
    if len(co) == 0:
        return _empty_result()

    joined = co.merge(lineitem_f, left_on="o_orderkey", right_on="l_orderkey")
    n_joined = len(joined)
    if n_joined == 0:
        return _empty_result()

    l_orderkey_t = torch.as_tensor(joined["l_orderkey"].to_cupy(), dtype=torch.int64)
    o_orderdate_days_t = torch.as_tensor(
        joined["_o_orderdate_days"].to_cupy(), dtype=torch.int32
    )
    o_shippriority_t = torch.as_tensor(
        joined["o_shippriority"].to_cupy(), dtype=torch.int32
    )
    l_extendedprice_t = torch.as_tensor(
        joined["l_extendedprice"].astype("float64").to_cupy(), dtype=torch.float64
    )
    l_discount_t = torch.as_tensor(
        joined["l_discount"].astype("float64").to_cupy(), dtype=torch.float64
    )

    table_key_t, table_revenue_t, table_orderdate_days_t, table_shippriority_t = (
        _launch_q3_hash_agg(
            l_orderkey_t,
            o_orderdate_days_t,
            o_shippriority_t,
            l_extendedprice_t,
            l_discount_t,
        )
    )

    agg = cudf.DataFrame(
        {
            "l_orderkey": _torch_series(table_key_t),
            "revenue": _torch_series(table_revenue_t),
            "_o_orderdate_days": _torch_series(table_orderdate_days_t),
            "o_shippriority": _torch_series(table_shippriority_t),
        }
    )
    agg = agg[agg["l_orderkey"] != -1]

    if len(agg) == 0:
        return _empty_result()

    ordered = agg.sort_values(
        ["revenue", "_o_orderdate_days", "l_orderkey"],
        ascending=[False, True, True],
    ).head(int(top_n))
    ordered = ordered.reset_index(drop=True)

    out = cudf.DataFrame()
    out["l_orderkey"] = ordered["l_orderkey"]
    out["revenue"] = ordered["revenue"]
    out["o_orderdate"] = (
        ordered["_o_orderdate_days"].astype("int64") * 86400
    ).astype("datetime64[s]")
    out["o_shippriority"] = ordered["o_shippriority"].astype("int32")
    return out
