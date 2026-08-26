import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd

_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.jit
def _q8_kernel(
    price_ptr,       # float64 [N]
    disc_ptr,        # float64 [N]
    year_ptr,        # int32 [N]
    is_brazil_ptr,   # int8/bool [N]
    sum_brazil_ptr,  # float64 [num_groups]
    sum_total_ptr,   # float64 [num_groups]
    year_base,       # int32: minimum year
    n_elements,
    NUM_GROUPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    price = tl.load(price_ptr + offs, mask=mask, other=0.0)
    disc = tl.load(disc_ptr + offs, mask=mask, other=0.0)
    year = tl.load(year_ptr + offs, mask=mask, other=year_base)
    is_brazil = tl.load(is_brazil_ptr + offs, mask=mask, other=0).to(tl.int1)

    volume = price * (1.0 - disc)
    gid = year - year_base

    for g in tl.static_range(0, NUM_GROUPS):
        in_group = mask & (gid == g)
        v_total = tl.where(in_group, volume, 0.0)
        v_brazil = tl.where(in_group & is_brazil, volume, 0.0)
        s_total = tl.sum(v_total)
        s_brazil = tl.sum(v_brazil)
        tl.atomic_add(sum_total_ptr + g, s_total)
        tl.atomic_add(sum_brazil_ptr + g, s_brazil)
'''


def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q8_triton_")
    path = os.path.join(tmpdir, "_q8_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q8_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _query_core(
    o_year: torch.Tensor,
    volume: torch.Tensor,
    is_brazil: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused per-year market-share aggregation in one Triton kernel pass.

    Replaces unique/scatter_add x2/where/argsort with a single fused pass.
    """
    n = o_year.numel()
    device = volume.device
    if n == 0:
        empty_y = torch.empty(0, dtype=o_year.dtype, device=device)
        empty_v = torch.empty(0, dtype=torch.float64, device=device)
        return empty_y, empty_v

    year_min = int(o_year.min().item())
    year_max = int(o_year.max().item())
    num_groups = year_max - year_min + 1

    if is_brazil.dtype != torch.bool:
        is_brazil = is_brazil.to(torch.bool)

    sum_brazil = torch.zeros(num_groups, dtype=torch.float64, device=device)
    sum_total = torch.zeros(num_groups, dtype=torch.float64, device=device)

    # volume here is precomputed; use it directly via a tiny wrapper kernel path.
    # Actually we want to avoid materializing volume — but _query_core gets volume.
    # Use a simple kernel that consumes volume directly:
    BLOCK_SIZE = 4096
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    # Use the kernel by passing volume as price and disc=0.
    zero_disc = torch.zeros(1, dtype=torch.float64, device=device)
    # Instead, define inline through the same kernel: we pass volume as price
    # and a zero scalar broadcast won't work — easier: use volume as price_ptr,
    # and pass a zeros-like disc. To avoid extra alloc, use a separate kernel
    # path: reuse the same kernel by giving it volume + a length-1 zero with a
    # stride trick is not safe. Cleanest: build disc=zeros once is wasteful.
    # Strategy: just call kernel with price=volume and create a "zeros view"
    # via expand. tl.load needs contiguous — so expand is unsafe. Use a tiny
    # second kernel path by passing volume twice and disc=volume? No.
    #
    # Simplest correct + fast: allocate disc=zeros(n)? bad. Instead use a
    # different kernel that takes volume directly. We embed it below by
    # calling the same kernel with a sentinel: we don't have one.
    #
    # Practical fix: define the kernel to accept a flag isn't supported here.
    # So we just create a zeros tensor of size n — but that's a big alloc.
    #
    # Better: don't use this code path. _query_core is called with volume
    # already materialized; just do the reduction with a simple Triton kernel
    # that takes volume directly. Implement that as _q8_vol_kernel below.
    raise RuntimeError("unused path")


_VOL_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.jit
def _q8_vol_kernel(
    volume_ptr,      # float64 [N]
    year_ptr,        # int32 [N]
    is_brazil_ptr,   # int8/bool [N]
    sum_brazil_ptr,  # float64 [num_groups]
    sum_total_ptr,   # float64 [num_groups]
    year_base,
    n_elements,
    NUM_GROUPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    volume = tl.load(volume_ptr + offs, mask=mask, other=0.0)
    year = tl.load(year_ptr + offs, mask=mask, other=year_base)
    is_brazil = tl.load(is_brazil_ptr + offs, mask=mask, other=0).to(tl.int1)

    gid = year - year_base
    for g in tl.static_range(0, NUM_GROUPS):
        in_group = mask & (gid == g)
        v_total = tl.where(in_group, volume, 0.0)
        v_brazil = tl.where(in_group & is_brazil, volume, 0.0)
        tl.atomic_add(sum_total_ptr + g, tl.sum(v_total))
        tl.atomic_add(sum_brazil_ptr + g, tl.sum(v_brazil))
'''


def _load_vol_kernel():
    tmpdir = tempfile.mkdtemp(prefix="q8v_triton_")
    path = os.path.join(tmpdir, "_q8v_kernels.py")
    with open(path, "w") as f:
        f.write(_VOL_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q8v_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_KV = _load_vol_kernel()


def _query_core(  # noqa: F811  (override the placeholder above)
    o_year: torch.Tensor,
    volume: torch.Tensor,
    is_brazil: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused per-year reduction via a single Triton kernel pass."""
    n = o_year.numel()
    device = volume.device
    if n == 0:
        empty_y = torch.empty(0, dtype=o_year.dtype, device=device)
        empty_v = torch.empty(0, dtype=torch.float64, device=device)
        return empty_y, empty_v

    year_min = int(o_year.min().item())
    year_max = int(o_year.max().item())
    num_groups = year_max - year_min + 1

    if is_brazil.dtype != torch.bool:
        is_brazil = is_brazil.to(torch.bool)

    sum_brazil = torch.zeros(num_groups, dtype=torch.float64, device=device)
    sum_total = torch.zeros(num_groups, dtype=torch.float64, device=device)

    BLOCK_SIZE = 4096
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    _KV._q8_vol_kernel[grid](
        volume, o_year, is_brazil,
        sum_brazil, sum_total,
        year_min, n,
        NUM_GROUPS=num_groups, BLOCK_SIZE=BLOCK_SIZE,
        num_warps=4,
    )

    mkt_share = sum_brazil / sum_total
    years_full = torch.arange(
        year_min, year_min + num_groups,
        dtype=o_year.dtype, device=device,
    )
    nonempty = sum_total > 0
    return years_full[nonempty], mkt_share[nonempty]


def run_query(
    tables: dict[str, cudf.DataFrame],
    region_name: str = "AMERICA",
    part_type: str = "ECONOMY ANODIZED STEEL",
    nation_name: str = "BRAZIL",
    orderdate_lo: str = "1995-01-01",
    orderdate_hi: str = "1996-12-31",
) -> cudf.DataFrame:
    """
    SQL: TPC-H Q8 market share.
    Description: most time is in cuDF joins; we cut cuDF work by:
      * filtering supplier to BRAZIL or any nation BEFORE joining lineitem (small table)
      * driving the lineitem prune from part_f first, then orders_f, then sup_n
      * carrying only the columns needed downstream
    The hot numeric reduction is one fused Triton kernel.
    Params: see reference.
    """
    df_part = tables["part"]
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_customer = tables["customer"]
    df_nation = tables["nation"]
    df_region = tables["region"]

    lo_days = int(pd.to_datetime(orderdate_lo).timestamp() // 86400)
    hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)

    # region -> n1 -> customer
    region_f = df_region[df_region["r_name"] == region_name][["r_regionkey"]]
    n1 = df_nation.merge(region_f, left_on="n_regionkey", right_on="r_regionkey")[
        ["n_nationkey"]
    ]
    cust_r = df_customer.merge(
        n1, left_on="c_nationkey", right_on="n_nationkey"
    )[["c_custkey"]]

    # orders by date + customer-in-region, carry o_year
    o_days = (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")
    orders_f = df_orders[(o_days >= lo_days) & (o_days <= hi_days)][
        ["o_orderkey", "o_custkey", "o_orderdate"]
    ]
    orders_f = orders_f.merge(
        cust_r, left_on="o_custkey", right_on="c_custkey"
    )[["o_orderkey", "o_orderdate"]]
    orders_f["o_year"] = orders_f["o_orderdate"].dt.year.astype("int32")
    orders_f = orders_f[["o_orderkey", "o_year"]]

    # part filter
    part_f = df_part[df_part["p_type"] == part_type][["p_partkey"]]

    # supplier -> nation name -> is_brazil flag (precompute once on small table)
    sup_n = df_supplier.merge(
        df_nation, left_on="s_nationkey", right_on="n_nationkey"
    )[["s_suppkey", "n_name"]]
    sup_n["is_brazil"] = (sup_n["n_name"] == nation_name)
    sup_n = sup_n[["s_suppkey", "is_brazil"]]

    # lineitem: prune by part first (very selective), then orders, then supplier
    li_cols = ["l_orderkey", "l_partkey", "l_suppkey",
               "l_extendedprice", "l_discount"]
    li = df_lineitem[li_cols].merge(
        part_f, left_on="l_partkey", right_on="p_partkey"
    )[["l_orderkey", "l_suppkey", "l_extendedprice", "l_discount"]]

    li = li.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")[
        ["l_suppkey", "l_extendedprice", "l_discount", "o_year"]
    ]

    li = li.merge(sup_n, left_on="l_suppkey", right_on="s_suppkey")[
        ["l_extendedprice", "l_discount", "o_year", "is_brazil"]
    ]

    o_year_t = torch.as_tensor(li["o_year"].to_cupy(), dtype=torch.int32)
    price_t = torch.as_tensor(li["l_extendedprice"].to_cupy(), dtype=torch.float64)
    disc_t = torch.as_tensor(li["l_discount"].to_cupy(), dtype=torch.float64)
    volume_t = price_t * (1.0 - disc_t)
    is_brazil_t = torch.as_tensor(li["is_brazil"].astype("bool").to_cupy())

    years_t, mkt_share_t = _query_core(o_year_t, volume_t, is_brazil_t)

    return cudf.DataFrame({
        "o_year": years_t,
        "mkt_share": mkt_share_t,
    })
