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

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
)
@triton.jit
def _q3_project_kernel(
    price_ptr,      # float64
    discount_ptr,   # float64
    out_rev_ptr,    # float64 output: price * (1 - discount)
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """Project: revenue = extendedprice * (1 - discount). Rows already filtered."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    price    = tl.load(price_ptr    + offs, mask=mask, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=mask, other=0.0)
    rev = price * (1.0 - discount)
    tl.store(out_rev_ptr + offs, rev, mask=mask)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q3_scatter_add_kernel(
    group_id_ptr,  # int32: group index per row
    rev_ptr,       # float64: per-row revenue
    out_ptr,       # float64: per-group revenue accumulator (reset_to_zero)
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """Scatter-add revenue into per-group accumulators via atomic_add."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    gid = tl.load(group_id_ptr + offs, mask=mask, other=0)
    rev = tl.load(rev_ptr      + offs, mask=mask, other=0.0)
    # atomic_add per lane; masked lanes use other=0.0 so contribute nothing
    # but gid=0 for OOB lanes could corrupt group 0 — guard with tl.where
    safe_rev = tl.where(mask, rev, 0.0)
    tl.atomic_add(out_ptr + gid, safe_rev)
'''


def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q3_triton_")
    path = os.path.join(tmpdir, "_q3_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q3_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _launch_project(
    price: torch.Tensor,
    discount: torch.Tensor,
) -> torch.Tensor:
    """
    Fused revenue projection: price * (1 - discount).
    One HBM pass, Triton kernel.
    """
    n = price.numel()
    out_rev = torch.empty(n, dtype=torch.float64, device=price.device)
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q3_project_kernel[grid](price, discount, out_rev, n)
    return out_rev


def _launch_scatter_add(
    group_ids: torch.Tensor,
    rev: torch.Tensor,
    n_groups: int,
) -> torch.Tensor:
    """
    Scatter-add revenue per group using atomic_add.
    reset_to_zero ensures autotune trials don't accumulate.
    """
    out = torch.zeros(n_groups, dtype=torch.float64, device=rev.device)
    n = rev.numel()
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q3_scatter_add_kernel[grid](group_ids, rev, out, n)
    return out


def _query_core(
    l_orderkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    o_orderdate_days: torch.Tensor,
    o_shippriority: torch.Tensor,
    top_n: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Hot path (all rows already satisfy date predicates — filtered in cuDF).

    Steps:
      1. Triton project kernel: revenue = price*(1-discount)  [one HBM pass]
      2. Multi-column group key via torch.unique
      3. Triton scatter-add kernel: per-group revenue sum
      4. PyTorch top-N sort (revenue DESC, orderdate ASC)

    Memory-bound: fused projection reduces HBM passes vs reference eager ops.
    reset_to_zero on scatter kernel prevents autotune accumulation bug.
    """
    n = l_orderkey.numel()
    if n == 0:
        empty64 = torch.empty(0, dtype=torch.int64,   device=l_orderkey.device)
        emptyf  = torch.empty(0, dtype=torch.float64, device=l_orderkey.device)
        empty32 = torch.empty(0, dtype=torch.int32,   device=l_orderkey.device)
        return empty64, emptyf, empty32, empty32

    # Step 1: Triton fused revenue projection
    rev = _launch_project(l_extendedprice, l_discount)

    # Step 2: multi-column group key
    lk = l_orderkey
    od = o_orderdate_days
    sp = o_shippriority

    keys = torch.stack(
        [lk.to(torch.int64), od.to(torch.int64), sp.to(torch.int64)], dim=1
    )
    unique_keys, inverse = torch.unique(keys, dim=0, return_inverse=True)
    n_groups = unique_keys.shape[0]

    # Step 3: Triton scatter-add (with reset_to_zero fix)
    revenue_sum = _launch_scatter_add(inverse.to(torch.int32), rev, n_groups)

    u_lk = unique_keys[:, 0]
    u_od = unique_keys[:, 1].to(torch.int32)
    u_sp = unique_keys[:, 2].to(torch.int32)

    # Step 4: ORDER BY revenue DESC, o_orderdate ASC, LIMIT top_n
    k = min(top_n, n_groups)

    idx_sec = torch.argsort(u_od, stable=True)
    rev_s = revenue_sum[idx_sec]
    lk_s  = u_lk[idx_sec]
    od_s  = u_od[idx_sec]
    sp_s  = u_sp[idx_sec]

    idx_pri    = torch.argsort(rev_s, descending=True, stable=True)
    rev_sorted = rev_s[idx_pri][:k]
    lk_sorted  = lk_s[idx_pri][:k]
    od_sorted  = od_s[idx_pri][:k]
    sp_sorted  = sp_s[idx_pri][:k]

    return lk_sorted, rev_sorted, od_sorted, sp_sorted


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
        TPC-H Q3 — Shipping Priority.

        cuDF path: string filter on c_mktsegment; pre-filter orders/lineitem by
          date before joins (shrinks join inputs); hash-joins customer→orders→
          lineitem.  String/join/date-filter work stays in cuDF.

        Triton path (hot path on joined rows):
          Kernel 1 (_q3_project_kernel): fused revenue projection
            price*(1-discount) in one HBM pass — memory-bound scan on H100.
          Kernel 2 (_q3_scatter_add_kernel): per-group revenue scatter-add
            with tl.atomic_add; reset_to_zero=["out_ptr"] ensures autotune
            config trials don't accumulate spurious values.

        Speedup vs reference: fewer HBM passes (one fused projection instead
          of separate multiply/subtract/filter); pre-filtering before joins
          reduces join output size; Triton scatter-add avoids extra allocation.

    Params:
        tables       : dict with 'customer', 'orders', 'lineitem' cuDF DataFrames.
        mktsegment   : customer market-segment filter  (default 'BUILDING').
        orderdate_hi : exclusive upper bound on o_orderdate (default '1995-03-15').
        shipdate_lo  : exclusive lower bound on l_shipdate  (default '1995-03-15').
        top_n        : LIMIT value (default 10).
    """
    df_customer = tables["customer"]
    df_orders   = tables["orders"]
    df_lineitem = tables["lineitem"]

    # Scalar date -> epoch-day int
    orderdate_hi_days: int = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)
    shipdate_lo_days:  int = int(pd.to_datetime(shipdate_lo ).timestamp() // 86400)

    # ---- cuDF: string filter + date pre-filter + joins --------------------

    # Filter customers by mktsegment
    cust_keys = df_customer.loc[
        df_customer["c_mktsegment"] == mktsegment, ["c_custkey"]
    ]

    # Pre-filter orders by date (int comparison in cuDF, shrinks join)
    o_date_days = (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")
    orders_f = df_orders[o_date_days < orderdate_hi_days][
        ["o_orderkey", "o_custkey", "o_orderdate", "o_shippriority"]
    ]

    # Pre-filter lineitem by shipdate (shrinks join)
    l_date_days = (df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")
    lineitem_f = df_lineitem[l_date_days > shipdate_lo_days][
        ["l_orderkey", "l_extendedprice", "l_discount"]
    ]

    # Join: customer ∩ orders
    co = cust_keys.merge(orders_f, left_on="c_custkey", right_on="o_custkey",
                         how="inner")

    # Join: (customer, orders) ∩ lineitem
    col = co.merge(lineitem_f, left_on="o_orderkey", right_on="l_orderkey",
                   how="inner")

    if len(col) == 0:
        return cudf.DataFrame({
            "l_orderkey":     cudf.Series([], dtype="int64"),
            "revenue":        cudf.Series([], dtype="float64"),
            "o_orderdate":    cudf.Series([], dtype="datetime64[s]"),
            "o_shippriority": cudf.Series([], dtype="int64"),
        })

    # Convert o_orderdate to int32 epoch days for group key
    o_orderdate_days_series = (col["o_orderdate"].astype("int64") // 86400).astype("int32")

    # ---- Triton hot path ---------------------------------------------------
    lk_t, rev_t, od_t, sp_t = _query_core(
        torch.as_tensor(col["l_orderkey"].to_cupy(),          dtype=torch.int64),
        torch.as_tensor(col["l_extendedprice"].to_cupy(),     dtype=torch.float64),
        torch.as_tensor(col["l_discount"].to_cupy(),          dtype=torch.float64),
        torch.as_tensor(o_orderdate_days_series.to_cupy(),    dtype=torch.int32),
        torch.as_tensor(col["o_shippriority"].to_cupy(),      dtype=torch.int32),
        int(top_n),
    )

    # Convert orderdate back to datetime64[s]
    od_series = cudf.Series(od_t.to(torch.int64) * 86400).astype("datetime64[s]")

    return cudf.DataFrame({
        "l_orderkey":     cudf.Series(lk_t),
        "revenue":        cudf.Series(rev_t),
        "o_orderdate":    od_series,
        "o_shippriority": cudf.Series(sp_t),
    })
