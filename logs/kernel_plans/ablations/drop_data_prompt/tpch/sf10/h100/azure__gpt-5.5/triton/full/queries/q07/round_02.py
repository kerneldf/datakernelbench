import os
import tempfile
import importlib.util
import linecache
import types

import cudf
import pandas as pd
import torch
import triton


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _build_nation_code_map_kernel(
    key_ptr,
    nation_ptr,
    map_ptr,
    n_elements,
    nation_a_key,
    nation_b_key,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    k = tl.load(key_ptr + offs, mask=mask, other=0)
    nk = tl.load(nation_ptr + offs, mask=mask, other=-999999)
    code = tl.where(nk == nation_a_key, 0, tl.where(nk == nation_b_key, 1, -1))
    tl.store(map_ptr + k, code, mask=mask)


@triton.jit
def _build_order_code_map_kernel(
    orderkey_ptr,
    custkey_ptr,
    cust_code_map_ptr,
    order_code_map_ptr,
    n_elements,
    cust_map_size,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    ok = tl.load(orderkey_ptr + offs, mask=mask, other=0)
    ck = tl.load(custkey_ptr + offs, mask=mask, other=0)
    ck_valid = mask & (ck >= 0) & (ck < cust_map_size)
    code = tl.load(cust_code_map_ptr + ck, mask=ck_valid, other=-1)
    tl.store(order_code_map_ptr + ok, code, mask=mask)


@triton.jit
def _q7_direct_lineitem_kernel(
    line_orderkey_ptr,
    line_suppkey_ptr,
    ship_seconds_ptr,
    price_ptr,
    discount_ptr,
    supp_code_map_ptr,
    order_code_map_ptr,
    supp_map_size,
    order_map_size,
    date_lo_sec,
    date_hi_sec,
    y1996_start_sec,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    supp_key = tl.load(line_suppkey_ptr + offs, mask=mask, other=0)
    order_key = tl.load(line_orderkey_ptr + offs, mask=mask, other=0)
    ship_sec = tl.load(ship_seconds_ptr + offs, mask=mask, other=date_hi_sec + 86400)

    supp_key_valid = mask & (supp_key >= 0) & (supp_key < supp_map_size)
    order_key_valid = mask & (order_key >= 0) & (order_key < order_map_size)

    supp_code = tl.load(supp_code_map_ptr + supp_key, mask=supp_key_valid, other=-1)
    cust_code = tl.load(order_code_map_ptr + order_key, mask=order_key_valid, other=-1)

    keep = (
        mask
        & (ship_sec >= date_lo_sec)
        & (ship_sec <= date_hi_sec)
        & (supp_code >= 0)
        & (cust_code >= 0)
        & (supp_code != cust_code)
    )

    price = tl.load(price_ptr + offs, mask=keep, other=0.0)
    disc = tl.load(discount_ptr + offs, mask=keep, other=0.0)
    volume = price * (1.0 - disc)

    year_off = tl.where(ship_sec >= y1996_start_sec, 1, 0)
    key = supp_code * 4 + cust_code * 2 + year_off

    for i in tl.static_range(0, 4):
        gid = i + 2
        part = tl.sum(tl.where(keep & (key == gid), volume, 0.0))
        tl.atomic_add(out_ptr + gid, part, sem="relaxed")
'''


def _load_kernels() -> types.ModuleType:
    """Load Triton kernels from an on-disk module, as required by Triton JIT."""
    tmpdir = tempfile.mkdtemp(prefix="q7_direct_triton_")
    path = os.path.join(tmpdir, "_q7_direct_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q7_direct_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("could not create Triton kernel module")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _empty_result() -> cudf.DataFrame:
    """Return an empty cuDF result with the required SQL schema."""
    return cudf.DataFrame(
        {
            "supp_nation": cudf.Series([], dtype="object"),
            "cust_nation": cudf.Series([], dtype="object"),
            "l_year": cudf.Series([], dtype="int32"),
            "revenue": cudf.Series([], dtype="float64"),
        }
    )


def _nation_keys(
    df_nation: cudf.DataFrame,
    nation_a: str,
    nation_b: str,
) -> tuple[int | None, int | None]:
    """Resolve the two nation keys using cuDF string filtering on the tiny nation table."""
    nations = df_nation[df_nation["n_name"].isin([nation_a, nation_b])][
        ["n_nationkey", "n_name"]
    ]
    if len(nations) == 0:
        return None, None
    pdf = nations.to_pandas()
    mapping = {str(name): int(key) for key, name in zip(pdf["n_nationkey"], pdf["n_name"])}
    return mapping.get(nation_a), mapping.get(nation_b)


def _build_code_maps(
    df_supplier: cudf.DataFrame,
    df_customer: cudf.DataFrame,
    df_orders: cudf.DataFrame,
    nation_a_key: int,
    nation_b_key: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Build dense supplier and order-to-customer-nation maps on GPU with Triton.

    This replaces the large cuDF join chain with small indexed lookup tables. Triton kernels
    write code 0 for nation_a, code 1 for nation_b, and -1 otherwise, then translate each
    order key to its customer nation code. The bulk lineitem scan can then use random map
    loads instead of materialized join rows.
    """
    max_suppkey = int(df_supplier["s_suppkey"].max())
    max_custkey = int(df_customer["c_custkey"].max())
    max_orderkey = int(df_orders["o_orderkey"].max())

    s_suppkey = torch.as_tensor(df_supplier["s_suppkey"].to_cupy())
    s_nationkey = torch.as_tensor(df_supplier["s_nationkey"].to_cupy())
    c_custkey = torch.as_tensor(df_customer["c_custkey"].to_cupy())
    c_nationkey = torch.as_tensor(df_customer["c_nationkey"].to_cupy())
    o_orderkey = torch.as_tensor(df_orders["o_orderkey"].to_cupy())
    o_custkey = torch.as_tensor(df_orders["o_custkey"].to_cupy())

    device = s_suppkey.device
    supp_map = torch.empty(max_suppkey + 1, dtype=torch.int32, device=device)
    cust_map = torch.empty(max_custkey + 1, dtype=torch.int32, device=device)
    order_map = torch.empty(max_orderkey + 1, dtype=torch.int32, device=device)

    block = 256

    n_supp = int(s_suppkey.numel())
    if n_supp:
        _K._build_nation_code_map_kernel[(triton.cdiv(n_supp, block),)](
            s_suppkey,
            s_nationkey,
            supp_map,
            n_supp,
            nation_a_key,
            nation_b_key,
            BLOCK_SIZE=block,
            num_warps=4,
        )

    n_cust = int(c_custkey.numel())
    if n_cust:
        _K._build_nation_code_map_kernel[(triton.cdiv(n_cust, block),)](
            c_custkey,
            c_nationkey,
            cust_map,
            n_cust,
            nation_a_key,
            nation_b_key,
            BLOCK_SIZE=block,
            num_warps=4,
        )

    n_orders = int(o_orderkey.numel())
    if n_orders:
        _K._build_order_code_map_kernel[(triton.cdiv(n_orders, block),)](
            o_orderkey,
            o_custkey,
            cust_map,
            order_map,
            n_orders,
            max_custkey + 1,
            BLOCK_SIZE=block,
            num_warps=4,
        )

    return supp_map, order_map


def _query_core(
    l_orderkey: torch.Tensor,
    l_suppkey: torch.Tensor,
    l_shipdate_seconds: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    supp_code_map: torch.Tensor,
    order_code_map: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> torch.Tensor:
    """
    Execute the fused Triton hot path over lineitem.

    The GPU kernel scans lineitem once, loads prebuilt supplier/order nation-code maps,
    applies the date and opposite-nation predicates, computes volume in registers, and
    atomically reduces into the four valid Q7 groups. This removes PyTorch masks,
    temporary filtered columns, scatter_add, and the large cuDF join materialization from
    the memory-bound hot path.
    """
    n = int(l_orderkey.numel())
    out = torch.zeros(8, dtype=torch.float64, device=l_orderkey.device)
    if n == 0:
        return out

    date_lo_sec = int(shipdate_lo_days) * 86400
    date_hi_sec = int(shipdate_hi_days) * 86400
    y1996_start_sec = int(pd.to_datetime("1996-01-01").timestamp())

    block = 256
    _K._q7_direct_lineitem_kernel[(triton.cdiv(n, block),)](
        l_orderkey,
        l_suppkey,
        l_shipdate_seconds,
        l_extendedprice,
        l_discount,
        supp_code_map,
        order_code_map,
        int(supp_code_map.numel()),
        int(order_code_map.numel()),
        date_lo_sec,
        date_hi_sec,
        y1996_start_sec,
        out,
        n,
        BLOCK_SIZE=block,
        num_warps=4,
        num_stages=4,
    )
    return out


def _result_from_revenue(
    revenue: torch.Tensor,
    nation_a: str,
    nation_b: str,
) -> cudf.DataFrame:
    """Convert the tiny 8-slot GPU aggregate to the ordered cuDF SQL result."""
    rev = revenue.detach().cpu().numpy()

    supp_names: list[str] = []
    cust_names: list[str] = []
    years: list[int] = []
    revenues: list[float] = []

    for gid in (2, 3, 4, 5):
        val = float(rev[gid])
        if val > 0.0:
            supp_code = gid // 4
            cust_code = (gid // 2) % 2
            year = 1995 + (gid % 2)
            supp_names.append(nation_a if supp_code == 0 else nation_b)
            cust_names.append(nation_a if cust_code == 0 else nation_b)
            years.append(year)
            revenues.append(val)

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
        SELECT
            supp_nation,
            cust_nation,
            l_year,
            sum(volume) AS revenue
        FROM (
            SELECT
                n1.n_name AS supp_nation,
                n2.n_name AS cust_nation,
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
              AND l_shipdate BETWEEN CAST('1995-01-01' AS date)
                                  AND CAST('1996-12-31' AS date)
        ) AS shipping
        GROUP BY supp_nation, cust_nation, l_year
        ORDER BY supp_nation, cust_nation, l_year;

    Description:
        TPC-H Q7 shipping revenue between two nation pairs by year. cuDF is used only for
        table access and tiny nation-name resolution. Triton builds GPU lookup maps for
        supplier nation and order customer nation, then runs one fused lineitem scan that
        performs join lookups, filtering, revenue projection, year bucketing, and FP64
        aggregation. Avoiding the large cuDF merge intermediates and eager PyTorch masking
        reduces HBM traffic and launch overhead for this memory-bound query.

    Params:
        tables: Input cuDF DataFrames keyed by table name.
        nation_a: First nation name, encoded as 0 in the GPU kernels.
        nation_b: Second nation name, encoded as 1 in the GPU kernels.
        shipdate_lo: Inclusive lower ship-date bound.
        shipdate_hi: Inclusive upper ship-date bound.
    """
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_customer = tables["customer"]
    df_nation = tables["nation"]

    nation_a_key, nation_b_key = _nation_keys(df_nation, nation_a, nation_b)
    if nation_a_key is None or nation_b_key is None or len(df_lineitem) == 0:
        return _empty_result()

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    supp_map, order_map = _build_code_maps(
        df_supplier,
        df_customer,
        df_orders,
        nation_a_key,
        nation_b_key,
    )

    l_orderkey = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy())
    l_suppkey = torch.as_tensor(df_lineitem["l_suppkey"].to_cupy())
    l_shipdate_seconds = torch.as_tensor(df_lineitem["l_shipdate"].astype("int64").to_cupy())
    l_extendedprice = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_discount = torch.as_tensor(df_lineitem["l_discount"].to_cupy(), dtype=torch.float64)

    revenue = _query_core(
        l_orderkey,
        l_suppkey,
        l_shipdate_seconds,
        l_extendedprice,
        l_discount,
        supp_map,
        order_map,
        shipdate_lo_days,
        shipdate_hi_days,
    )

    return _result_from_revenue(revenue, nation_a, nation_b)
