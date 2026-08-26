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
def _q7_revenue_kernel(
    supp_ptr,
    cust_ptr,
    ship_ptr,
    price_ptr,
    disc_ptr,
    date_lo,
    date_hi,
    y1996_start,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    supp = tl.load(supp_ptr + offs, mask=mask, other=0)
    cust = tl.load(cust_ptr + offs, mask=mask, other=0)
    ship = tl.load(ship_ptr + offs, mask=mask, other=date_hi + 1)

    keep = mask & (ship >= date_lo) & (ship <= date_hi) & (supp != cust)
    year_off = tl.where(ship >= y1996_start, 1, 0)
    key = supp * 4 + cust * 2 + year_off

    price = tl.load(price_ptr + offs, mask=keep, other=0.0)
    disc = tl.load(disc_ptr + offs, mask=keep, other=0.0)
    volume = price * (1.0 - disc)

    for i in tl.static_range(0, 4):
        g = i + 2
        part = tl.sum(tl.where(keep & (key == g), volume, 0.0))
        tl.atomic_add(out_ptr + g, part, sem="relaxed")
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
        raise ImportError("failed to create Triton kernel module spec")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _empty_result() -> cudf.DataFrame:
    """Create an empty cuDF result with the SQL output columns and expected dtypes."""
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
    """Resolve the two tiny nation dimension keys on the host after cuDF string filtering."""
    nations2 = df_nation[df_nation["n_name"].isin([nation_a, nation_b])][
        ["n_nationkey", "n_name"]
    ]
    if len(nations2) == 0:
        return None, None
    pdf = nations2.to_pandas()
    mapping = {str(name): int(key) for key, name in zip(pdf["n_nationkey"], pdf["n_name"])}
    return mapping.get(nation_a), mapping.get(nation_b)


def _launch_q7_revenue(
    supp_code: torch.Tensor,
    cust_code: torch.Tensor,
    ship_days: torch.Tensor,
    price: torch.Tensor,
    discount: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> torch.Tensor:
    """
    Run the fused Triton GPU scan/reduce.

    The kernel performs date filtering, opposite-nation-pair filtering, revenue projection,
    year bucket selection, and four small fixed-group FP64 reductions in one coalesced pass.
    This avoids the reference eager PyTorch mask/materialize/scatter sequence and reduces
    temporary HBM traffic for the memory-bound aggregation hot path.
    """
    n = int(price.numel())
    out = torch.zeros(8, dtype=torch.float64, device=price.device)
    if n == 0:
        return out

    y1996_start = int(pd.to_datetime("1996-01-01").timestamp() // 86400)
    block_size = 1024
    grid = (triton.cdiv(n, block_size),)
    _K._q7_revenue_kernel[grid](
        supp_code,
        cust_code,
        ship_days,
        price,
        discount,
        shipdate_lo_days,
        shipdate_hi_days,
        y1996_start,
        out,
        n,
        BLOCK_SIZE=block_size,
        num_warps=4,
        num_stages=4,
    )
    return out


def _query_core(
    supp_nation_code: torch.Tensor,
    cust_nation_code: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> torch.Tensor:
    """
    Execute the GPU hot path with Triton.

    Inputs are already joined/encoded GPU columns. Triton fuses filter, projection, and
    fixed-cardinality group aggregation into one kernel, returning an 8-slot revenue vector
    keyed as supp*4 + cust*2 + (year-1995).
    """
    return _launch_q7_revenue(
        supp_nation_code,
        cust_nation_code,
        l_shipdate_days,
        l_extendedprice,
        l_discount,
        shipdate_lo_days,
        shipdate_hi_days,
    )


def _result_from_revenue(
    revenue: torch.Tensor,
    nation_a: str,
    nation_b: str,
) -> cudf.DataFrame:
    """Convert the tiny 8-slot GPU aggregate into the ordered cuDF SQL result."""
    rev_cpu = revenue.detach().cpu().numpy()
    supp_names: list[str] = []
    cust_names: list[str] = []
    years: list[int] = []
    revs: list[float] = []

    for gid in (2, 3, 4, 5):
        val = float(rev_cpu[gid])
        if val > 0.0:
            supp_code = gid // 4
            cust_code = (gid // 2) % 2
            year = 1995 + (gid % 2)
            supp_names.append(nation_a if supp_code == 0 else nation_b)
            cust_names.append(nation_a if cust_code == 0 else nation_b)
            years.append(year)
            revs.append(val)

    if not revs:
        return _empty_result()

    result = cudf.DataFrame(
        {
            "supp_nation": cudf.Series(supp_names),
            "cust_nation": cudf.Series(cust_names),
            "l_year": cudf.Series(years, dtype="int32"),
            "revenue": cudf.Series(revs, dtype="float64"),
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
            SELECT n1.n_name AS supp_nation,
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
              AND l_shipdate BETWEEN DATE '1995-01-01' AND DATE '1996-12-31'
        ) AS shipping
        GROUP BY supp_nation, cust_nation, l_year
        ORDER BY supp_nation, cust_nation, l_year;

    Description:
        TPC-H Q7 shipping revenue between two nations by year. cuDF handles string
        dimension filtering and relational joins, with predicates pushed down to supplier,
        customer, and lineitem to reduce join volume. The bulk numeric hot path then runs
        in one fused Triton GPU kernel over encoded columns: date/pair filtering, revenue
        projection, year bucketing, and FP64 fixed-group aggregation are performed without
        materializing PyTorch masks or intermediate filtered columns. This is faster for the
        memory-bound scan/reduce stage because it uses one coalesced pass and fewer HBM
        temporaries.

    Params:
        tables: Input cuDF tables keyed by TPC-H table name.
        nation_a: First nation name; encoded as code 0.
        nation_b: Second nation name; encoded as code 1.
        shipdate_lo: Inclusive lower ship date bound.
        shipdate_hi: Inclusive upper ship date bound.
    """
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_customer = tables["customer"]
    df_nation = tables["nation"]

    key_a, key_b = _nation_keys(df_nation, nation_a, nation_b)
    if key_a is None or key_b is None:
        return _empty_result()

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    sup_mask = (df_supplier["s_nationkey"] == key_a) | (df_supplier["s_nationkey"] == key_b)
    sup = cudf.DataFrame(
        {
            "s_suppkey": df_supplier["s_suppkey"][sup_mask],
            "supp_code": (df_supplier["s_nationkey"][sup_mask] == key_b).astype("int32"),
        }
    )
    if len(sup) == 0:
        return _empty_result()

    cust_mask = (df_customer["c_nationkey"] == key_a) | (df_customer["c_nationkey"] == key_b)
    cust = cudf.DataFrame(
        {
            "c_custkey": df_customer["c_custkey"][cust_mask],
            "cust_code": (df_customer["c_nationkey"][cust_mask] == key_b).astype("int32"),
        }
    )
    if len(cust) == 0:
        return _empty_result()

    ship_days_all = ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32"))
    date_mask = (ship_days_all >= shipdate_lo_days) & (ship_days_all <= shipdate_hi_days)

    li = cudf.DataFrame(
        {
            "l_orderkey": df_lineitem["l_orderkey"][date_mask],
            "l_suppkey": df_lineitem["l_suppkey"][date_mask],
            "l_shipdate_days": ship_days_all[date_mask],
            "l_extendedprice": df_lineitem["l_extendedprice"][date_mask],
            "l_discount": df_lineitem["l_discount"][date_mask],
        }
    )
    if len(li) == 0:
        return _empty_result()

    li_sup = li.merge(sup, left_on="l_suppkey", right_on="s_suppkey", how="inner")
    if len(li_sup) == 0:
        return _empty_result()

    oc = df_orders[["o_orderkey", "o_custkey"]].merge(
        cust, left_on="o_custkey", right_on="c_custkey", how="inner"
    )
    if len(oc) == 0:
        return _empty_result()

    joined = li_sup.merge(
        oc[["o_orderkey", "cust_code"]],
        left_on="l_orderkey",
        right_on="o_orderkey",
        how="inner",
    )
    if len(joined) == 0:
        return _empty_result()

    supp_t = torch.as_tensor(joined["supp_code"].to_cupy(), dtype=torch.int32)
    cust_t = torch.as_tensor(joined["cust_code"].to_cupy(), dtype=torch.int32)
    ship_t = torch.as_tensor(joined["l_shipdate_days"].to_cupy(), dtype=torch.int32)
    price_t = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64)
    disc_t = torch.as_tensor(joined["l_discount"].to_cupy(), dtype=torch.float64)

    revenue = _query_core(
        supp_t,
        cust_t,
        ship_t,
        price_t,
        disc_t,
        shipdate_lo_days,
        shipdate_hi_days,
    )
    return _result_from_revenue(revenue, nation_a, nation_b)
