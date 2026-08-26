import os
import tempfile
import importlib.util
import linecache
import types
from typing import Any

import cudf
import pandas as pd
import torch
import triton


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _init_i8_kernel(ptr, n_elements, value, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    tl.store(ptr + offs, value, mask=mask)


@triton.jit
def _init_f64_kernel(ptr, n_elements, value, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    v = tl.full((BLOCK_SIZE,), value, tl.float64)
    tl.store(ptr + offs, v, mask=mask)


@triton.jit
def _build_party_code_kernel(
    key_ptr,
    nation_ptr,
    lookup_ptr,
    n_elements,
    nation_a_key,
    nation_b_key,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    keys = tl.load(key_ptr + offs, mask=mask, other=0)
    nations = tl.load(nation_ptr + offs, mask=mask, other=-9223372036854775807)

    code = tl.where(nations == nation_a_key, 0, tl.where(nations == nation_b_key, 1, -1))
    tl.store(lookup_ptr + keys, code, mask=mask)


@triton.jit
def _build_order_code_kernel(
    orderkey_ptr,
    custkey_ptr,
    cust_lookup_ptr,
    order_lookup_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    orderkeys = tl.load(orderkey_ptr + offs, mask=mask, other=0)
    custkeys = tl.load(custkey_ptr + offs, mask=mask, other=0)
    cust_code = tl.load(cust_lookup_ptr + custkeys, mask=mask, other=-1)
    tl.store(order_lookup_ptr + orderkeys, cust_code, mask=mask)


@triton.jit
def _q7_scan_kernel(
    l_orderkey_ptr,
    l_suppkey_ptr,
    l_shipdate_days_ptr,
    l_extendedprice_ptr,
    l_discount_ptr,
    supp_lookup_ptr,
    order_lookup_ptr,
    out_ptr,
    n_elements,
    shipdate_lo_days,
    shipdate_hi_days,
    jan_1996_days,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    ship = tl.load(l_shipdate_days_ptr + offs, mask=mask, other=shipdate_hi_days + 1)
    date_keep = mask & (ship >= shipdate_lo_days) & (ship <= shipdate_hi_days)

    suppkey = tl.load(l_suppkey_ptr + offs, mask=date_keep, other=0)
    supp_code = tl.load(supp_lookup_ptr + suppkey, mask=date_keep, other=-1)
    supp_keep = date_keep & ((supp_code == 0) | (supp_code == 1))

    orderkey = tl.load(l_orderkey_ptr + offs, mask=supp_keep, other=0)
    cust_code = tl.load(order_lookup_ptr + orderkey, mask=supp_keep, other=-1)

    fr_de = (supp_code == 0) & (cust_code == 1)
    de_fr = (supp_code == 1) & (cust_code == 0)
    pair_keep = supp_keep & (fr_de | de_fr)

    price = tl.load(l_extendedprice_ptr + offs, mask=pair_keep, other=0.0)
    disc = tl.load(l_discount_ptr + offs, mask=pair_keep, other=0.0)
    volume = price - price * disc

    is_1996 = ship >= jan_1996_days
    zero = tl.zeros((BLOCK_SIZE,), tl.float64)

    s_fr_de_1995 = tl.sum(tl.where(pair_keep & fr_de & (~is_1996), volume, zero))
    s_fr_de_1996 = tl.sum(tl.where(pair_keep & fr_de & is_1996, volume, zero))
    s_de_fr_1995 = tl.sum(tl.where(pair_keep & de_fr & (~is_1996), volume, zero))
    s_de_fr_1996 = tl.sum(tl.where(pair_keep & de_fr & is_1996, volume, zero))

    tl.atomic_add(out_ptr + 2, s_fr_de_1995, sem="relaxed")
    tl.atomic_add(out_ptr + 3, s_fr_de_1996, sem="relaxed")
    tl.atomic_add(out_ptr + 4, s_de_fr_1995, sem="relaxed")
    tl.atomic_add(out_ptr + 5, s_de_fr_1996, sem="relaxed")
'''


def _load_kernels() -> types.ModuleType:
    """Write Triton kernels to a real Python file and import them for JIT compilation."""
    tmpdir = tempfile.mkdtemp(prefix="q7_triton_")
    path = os.path.join(tmpdir, "_q7_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q7_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to create Triton kernel module spec")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _series_to_torch(series: cudf.Series, dtype: torch.dtype) -> torch.Tensor:
    """Expose a cuDF column as a CUDA Torch tensor; no bulk arithmetic runs here."""
    return torch.as_tensor(series.to_cupy(), dtype=dtype)


def _days(s: str) -> int:
    """Convert a SQL date string to int32-compatible epoch days, matching the reference."""
    return int(pd.to_datetime(s).timestamp() // 86400)


def _empty_result() -> cudf.DataFrame:
    """Create an empty cuDF result with the required SELECT column order."""
    pdf = pd.DataFrame(
        {
            "supp_nation": pd.Series([], dtype="object"),
            "cust_nation": pd.Series([], dtype="object"),
            "l_year": pd.Series([], dtype="int32"),
            "revenue": pd.Series([], dtype="float64"),
        }
    )
    return cudf.from_pandas(pdf)


def _nation_keys(df_nation: cudf.DataFrame, nation_a: str, nation_b: str) -> tuple[bool, int, int]:
    """Resolve the two nation names on the CPU from the tiny 25-row nation table."""
    pdf = df_nation[["n_nationkey", "n_name"]].to_pandas()
    a = pdf.loc[pdf["n_name"] == nation_a, "n_nationkey"]
    b = pdf.loc[pdf["n_name"] == nation_b, "n_nationkey"]
    if len(a) == 0 or len(b) == 0:
        return False, -1, -1
    return True, int(a.iloc[0]), int(b.iloc[0])


def _init_i8(tensor: torch.Tensor, value: int, block_size: int = 1024) -> None:
    """Initialize an int8 lookup table on GPU with a Triton fill kernel."""
    n = tensor.numel()
    if n == 0:
        return
    grid = (triton.cdiv(n, block_size),)
    _K._init_i8_kernel[grid](tensor, n, int(value), BLOCK_SIZE=block_size, num_warps=4)


def _init_f64(tensor: torch.Tensor, value: float, block_size: int = 1024) -> None:
    """Initialize a float64 output buffer on GPU with a Triton fill kernel."""
    n = tensor.numel()
    if n == 0:
        return
    grid = (triton.cdiv(n, block_size),)
    _K._init_f64_kernel[grid](tensor, n, float(value), BLOCK_SIZE=block_size, num_warps=4)


def _build_code_lookups(
    df_supplier: cudf.DataFrame,
    df_customer: cudf.DataFrame,
    df_orders: cudf.DataFrame,
    nation_a_key: int,
    nation_b_key: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Build dense GPU lookup tables with Triton.

    supplier key -> {-1, 0, 1}; order key -> customer nation code {-1, 0, 1}.
    This replaces large cuDF hash joins with two linear Triton scatter passes plus
    compact int8 lookups, which is faster for this fixed-key TPC-H Q7 access pattern.
    """
    s_suppkey = _series_to_torch(df_supplier["s_suppkey"], torch.int64)
    s_nationkey = _series_to_torch(df_supplier["s_nationkey"], torch.int64)
    c_custkey = _series_to_torch(df_customer["c_custkey"], torch.int64)
    c_nationkey = _series_to_torch(df_customer["c_nationkey"], torch.int64)
    o_orderkey = _series_to_torch(df_orders["o_orderkey"], torch.int64)
    o_custkey = _series_to_torch(df_orders["o_custkey"], torch.int64)

    device = s_suppkey.device
    max_suppkey = int(df_supplier["s_suppkey"].max())
    max_custkey = int(df_customer["c_custkey"].max())
    max_orderkey = int(df_orders["o_orderkey"].max())

    supp_lookup = torch.empty((max_suppkey + 1,), dtype=torch.int8, device=device)
    cust_lookup = torch.empty((max_custkey + 1,), dtype=torch.int8, device=device)
    order_lookup = torch.empty((max_orderkey + 1,), dtype=torch.int8, device=device)

    _init_i8(supp_lookup, -1)
    _init_i8(cust_lookup, -1)
    _init_i8(order_lookup, -1)

    block_size = 1024

    ns = s_suppkey.numel()
    if ns:
        grid_s = (triton.cdiv(ns, block_size),)
        _K._build_party_code_kernel[grid_s](
            s_suppkey,
            s_nationkey,
            supp_lookup,
            ns,
            int(nation_a_key),
            int(nation_b_key),
            BLOCK_SIZE=block_size,
            num_warps=4,
        )

    nc = c_custkey.numel()
    if nc:
        grid_c = (triton.cdiv(nc, block_size),)
        _K._build_party_code_kernel[grid_c](
            c_custkey,
            c_nationkey,
            cust_lookup,
            nc,
            int(nation_a_key),
            int(nation_b_key),
            BLOCK_SIZE=block_size,
            num_warps=4,
        )

    no = o_orderkey.numel()
    if no:
        grid_o = (triton.cdiv(no, block_size),)
        _K._build_order_code_kernel[grid_o](
            o_orderkey,
            o_custkey,
            cust_lookup,
            order_lookup,
            no,
            BLOCK_SIZE=block_size,
            num_warps=4,
        )

    return supp_lookup, order_lookup


def _launch_q7_scan(
    df_lineitem: cudf.DataFrame,
    supp_lookup: torch.Tensor,
    order_lookup: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> torch.Tensor:
    """
    Run the Q7 fact-table scan and aggregation in one fused Triton kernel.

    The kernel scans lineitem once, applies date/supplier/customer-pair predicates in
    registers, conditionally loads price/discount only for matching rows, computes
    volume, and atomically accumulates the four fixed groups into an 8-slot fp64 array.
    This is memory-bound, so avoiding join materialization and temporary masks reduces
    HBM traffic and cuDF round trips.
    """
    l_orderkey = _series_to_torch(df_lineitem["l_orderkey"], torch.int64)
    l_suppkey = _series_to_torch(df_lineitem["l_suppkey"], torch.int64)
    l_extendedprice = _series_to_torch(df_lineitem["l_extendedprice"], torch.float64)
    l_discount = _series_to_torch(df_lineitem["l_discount"], torch.float64)
    l_shipdate_days = _series_to_torch(
        (df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32"),
        torch.int32,
    )

    out = torch.empty((8,), dtype=torch.float64, device=l_extendedprice.device)
    _init_f64(out, 0.0)

    n = l_orderkey.numel()
    if n == 0:
        return out

    block_size = 1024
    jan_1996_days = _days("1996-01-01")
    grid = (triton.cdiv(n, block_size),)
    _K._q7_scan_kernel[grid](
        l_orderkey,
        l_suppkey,
        l_shipdate_days,
        l_extendedprice,
        l_discount,
        supp_lookup,
        order_lookup,
        out,
        n,
        int(shipdate_lo_days),
        int(shipdate_hi_days),
        int(jan_1996_days),
        BLOCK_SIZE=block_size,
        num_warps=4,
    )
    return out


def _result_from_revenue(revenue: torch.Tensor, nation_a: str, nation_b: str) -> cudf.DataFrame:
    """Convert the tiny 8-slot GPU aggregate to the required sorted cuDF result."""
    rev = revenue.detach().cpu().numpy()

    supp_names: list[str] = []
    cust_names: list[str] = []
    years: list[int] = []
    revenues: list[float] = []

    for supp_code, cust_code, base_key in ((0, 1, 2), (1, 0, 4)):
        for year_off in (0, 1):
            key = base_key + year_off
            value = float(rev[key])
            if value > 0.0:
                supp_names.append(nation_a if supp_code == 0 else nation_b)
                cust_names.append(nation_a if cust_code == 0 else nation_b)
                years.append(1995 + year_off)
                revenues.append(value)

    if not revenues:
        return _empty_result()

    result = cudf.DataFrame(
        {
            "supp_nation": cudf.Series(supp_names),
            "cust_nation": cudf.Series(cust_names),
            "l_year": cudf.Series(years, dtype="int32"),
            "revenue": cudf.Series(revenues, dtype="float64"),
        }
    )
    return result.sort_values(["supp_nation", "cust_nation", "l_year"]).reset_index(drop=True)


def run_query(
    tables: dict[str, cudf.DataFrame],
    nation_a: str = "FRANCE",
    nation_b: str = "GERMANY",
    shipdate_lo: str = "1995-01-01",
    shipdate_hi: str = "1996-12-31",
) -> cudf.DataFrame:
    """
    SQL:
      SELECT supp_nation, cust_nation, l_year, sum(volume) AS revenue
      FROM (
        SELECT n1.n_name AS supp_nation, n2.n_name AS cust_nation,
               extract(year FROM l_shipdate) AS l_year,
               l_extendedprice * (1 - l_discount) AS volume
        FROM supplier, lineitem, orders, customer, nation n1, nation n2
        WHERE s_suppkey = l_suppkey
          AND o_orderkey = l_orderkey
          AND c_custkey = o_custkey
          AND s_nationkey = n1.n_nationkey
          AND c_nationkey = n2.n_nationkey
          AND ((n1.n_name = 'FRANCE' AND n2.n_name = 'GERMANY')
            OR (n1.n_name = 'GERMANY' AND n2.n_name = 'FRANCE'))
          AND l_shipdate BETWEEN DATE '1995-01-01' AND DATE '1996-12-31'
      ) AS shipping
      GROUP BY supp_nation, cust_nation, l_year
      ORDER BY supp_nation, cust_nation, l_year;

    Description:
      TPC-H Q7 shipping revenue between two nation pairs by year. cuDF is used only
      for table access, the tiny nation-name resolution, and datetime-to-epoch-day
      column conversion. The hot path runs in Triton: dense int8 lookup tables replace
      large cuDF joins, and one fused lineitem scan performs filter, projection, and
      fixed-group fp64 aggregation with conditional price/discount loads. This reduces
      temporary materialization and HBM traffic versus the reference join-heavy plan.

    Params:
      tables: Dictionary of cuDF DataFrames containing supplier, lineitem, orders,
        customer, and nation.
      nation_a: First nation name; encoded as code 0.
      nation_b: Second nation name; encoded as code 1.
      shipdate_lo: Inclusive lower shipdate bound.
      shipdate_hi: Inclusive upper shipdate bound.
    """
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_customer = tables["customer"]
    df_nation = tables["nation"]

    ok, nation_a_key, nation_b_key = _nation_keys(df_nation, nation_a, nation_b)
    if not ok:
        return _empty_result()

    shipdate_lo_days = _days(shipdate_lo)
    shipdate_hi_days = _days(shipdate_hi)

    supp_lookup, order_lookup = _build_code_lookups(
        df_supplier,
        df_customer,
        df_orders,
        nation_a_key,
        nation_b_key,
    )
    revenue = _launch_q7_scan(
        df_lineitem,
        supp_lookup,
        order_lookup,
        shipdate_lo_days,
        shipdate_hi_days,
    )
    return _result_from_revenue(revenue, nation_a, nation_b)
