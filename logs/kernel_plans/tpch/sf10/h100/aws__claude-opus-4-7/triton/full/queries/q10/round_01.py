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
        for bs in [2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
)
@triton.jit
def _filter_orders_kernel(
    orderdate_ptr,        # int32 epoch days
    orderkey_ptr,         # int64
    custkey_ptr,          # int64
    date_lo,
    date_hi,
    out_orderkey_ptr,     # int64
    out_custkey_ptr,      # int64
    out_count_ptr,        # int64 (single)
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    od = tl.load(orderdate_ptr + offs, mask=mask, other=date_hi)
    keep = mask & (od >= date_lo) & (od < date_hi)

    # block-level prefix sum to compact
    keep_i = keep.to(tl.int32)
    # number of kept lanes in this block
    block_count = tl.sum(keep_i, axis=0)
    # global offset for this block
    base = tl.atomic_add(out_count_ptr, block_count.to(tl.int64))
    # exclusive prefix within block
    prefix = tl.cumsum(keep_i, axis=0) - keep_i
    write_idx = base + prefix.to(tl.int64)

    ok = tl.load(orderkey_ptr + offs, mask=keep, other=0)
    ck = tl.load(custkey_ptr + offs, mask=keep, other=0)
    tl.store(out_orderkey_ptr + write_idx, ok, mask=keep)
    tl.store(out_custkey_ptr + write_idx, ck, mask=keep)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
)
@triton.jit
def _filter_lineitem_kernel(
    returnflag_ptr,       # uint8 (1 if 'R' else 0) precomputed
    orderkey_ptr,         # int64
    price_ptr,            # float64
    discount_ptr,         # float64
    out_orderkey_ptr,     # int64
    out_revenue_ptr,      # float64
    out_count_ptr,        # int64 (single)
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    rf = tl.load(returnflag_ptr + offs, mask=mask, other=0)
    keep = mask & (rf != 0)

    keep_i = keep.to(tl.int32)
    block_count = tl.sum(keep_i, axis=0)
    base = tl.atomic_add(out_count_ptr, block_count.to(tl.int64))
    prefix = tl.cumsum(keep_i, axis=0) - keep_i
    write_idx = base + prefix.to(tl.int64)

    ok = tl.load(orderkey_ptr + offs, mask=keep, other=0)
    pr = tl.load(price_ptr + offs, mask=keep, other=0.0)
    dc = tl.load(discount_ptr + offs, mask=keep, other=0.0)
    rev = pr * (1.0 - dc)
    tl.store(out_orderkey_ptr + write_idx, ok, mask=keep)
    tl.store(out_revenue_ptr + write_idx, rev, mask=keep)
'''


def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q10_triton_")
    path = os.path.join(tmpdir, "_q10_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q10_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _filter_orders(
    orderdate_days: torch.Tensor,
    orderkey: torch.Tensor,
    custkey: torch.Tensor,
    date_lo: int,
    date_hi: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    n = orderdate_days.numel()
    device = orderdate_days.device
    out_ok = torch.empty(n, dtype=torch.int64, device=device)
    out_ck = torch.empty(n, dtype=torch.int64, device=device)
    out_count = torch.zeros(1, dtype=torch.int64, device=device)
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._filter_orders_kernel[grid](
        orderdate_days, orderkey, custkey,
        date_lo, date_hi,
        out_ok, out_ck, out_count, n,
    )
    cnt = int(out_count.item())
    return out_ok[:cnt], out_ck[:cnt]


def _filter_lineitem(
    returnflag_mask: torch.Tensor,
    orderkey: torch.Tensor,
    price: torch.Tensor,
    discount: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    n = orderkey.numel()
    device = orderkey.device
    out_ok = torch.empty(n, dtype=torch.int64, device=device)
    out_rev = torch.empty(n, dtype=torch.float64, device=device)
    out_count = torch.zeros(1, dtype=torch.int64, device=device)
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._filter_lineitem_kernel[grid](
        returnflag_mask, orderkey, price, discount,
        out_ok, out_rev, out_count, n,
    )
    cnt = int(out_count.item())
    return out_ok[:cnt], out_rev[:cnt]


def run_query(
    tables: dict[str, cudf.DataFrame],
    orderdate_lo: str = "1993-10-01",
    orderdate_hi: str = "1994-01-01",
    returnflag_val: str = "R",
    top_n: int = 20,
) -> cudf.DataFrame:
    """
    SQL: SELECT c_custkey, c_name, sum(l_extendedprice*(1-l_discount)) AS revenue,
         c_acctbal, n_name, c_address, c_phone, c_comment ...
         (TPC-H Q10)

    Description:
        Hot-path strategy:
          - Triton kernel #1: filter `orders` by orderdate range and compact
            (o_orderkey, o_custkey) into dense output buffers in one fused pass.
          - Triton kernel #2: filter `lineitem` by returnflag == 'R', compute
            l_extendedprice * (1 - l_discount), and compact (l_orderkey, revenue).
          Both kernels do block-level prefix-sum compaction with a single
          atomic_add to a global counter (one HBM pass each, very low overhead).
        After the two compactions, the data volumes shrink dramatically:
          - orders: ~15M -> ~570k (one quarter)
          - lineitem: ~60M -> ~15M (R rows)
          - then the date-filter join cuts lineitem to ~1.5M rows
        cuDF then performs the (already small) joins with customer/nation,
        the per-customer aggregation, ORDER BY revenue DESC, LIMIT 20, and
        attaches descriptive string columns (which Triton can't handle).

    Params:
        orderdate_lo (str): inclusive lower bound for o_orderdate.
        orderdate_hi (str): exclusive upper bound for o_orderdate.
        returnflag_val (str): lineitem return flag filter.
        top_n (int): number of top customers to return.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]
    df_nation = tables["nation"]

    lo_days = int(pd.to_datetime(orderdate_lo).timestamp() // 86400)
    hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)

    # ---- Tensorize orders columns ----
    o_days_t = torch.as_tensor(
        ((df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    o_orderkey_t = torch.as_tensor(df_orders["o_orderkey"].to_cupy(), dtype=torch.int64)
    o_custkey_t = torch.as_tensor(df_orders["o_custkey"].to_cupy(), dtype=torch.int64)

    f_orderkey, f_custkey = _filter_orders(
        o_days_t, o_orderkey_t, o_custkey_t, lo_days, hi_days
    )

    orders_f = cudf.DataFrame({
        "o_orderkey": cudf.Series(f_orderkey),
        "o_custkey": cudf.Series(f_custkey),
    })

    # ---- Tensorize lineitem columns ----
    # Build returnflag mask in cuDF (string compare), then ship as uint8 tensor.
    rf_mask_series = (df_lineitem["l_returnflag"] == returnflag_val).astype("uint8")
    rf_mask_t = torch.as_tensor(rf_mask_series.to_cupy(), dtype=torch.uint8)
    l_orderkey_t = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64)
    l_price_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_disc_t = torch.as_tensor(df_lineitem["l_discount"].to_cupy(), dtype=torch.float64)

    f_l_orderkey, f_l_revenue = _filter_lineitem(
        rf_mask_t, l_orderkey_t, l_price_t, l_disc_t
    )

    lineitem_f = cudf.DataFrame({
        "l_orderkey": cudf.Series(f_l_orderkey),
        "revenue_row": cudf.Series(f_l_revenue),
    })

    # ---- Join filtered lineitem with filtered orders ----
    lo = lineitem_f.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")

    # Aggregate revenue by o_custkey
    agg = lo.groupby("o_custkey", as_index=False)["revenue_row"].sum()
    agg = agg.rename(columns={"o_custkey": "c_custkey", "revenue_row": "revenue"})

    # Top-N (sort + head)
    agg = agg.sort_values("revenue", ascending=False).head(int(top_n))

    # Join back with customer for descriptive cols
    cust_cols = df_customer[
        ["c_custkey", "c_name", "c_acctbal", "c_phone", "c_address", "c_comment", "c_nationkey"]
    ]
    agg_df = agg.merge(cust_cols, on="c_custkey")
    agg_df = agg_df.merge(df_nation[["n_nationkey", "n_name"]],
                          left_on="c_nationkey", right_on="n_nationkey")
    agg_df = agg_df.sort_values("revenue", ascending=False).head(int(top_n))

    result = cudf.DataFrame({
        "c_custkey": agg_df["c_custkey"].reset_index(drop=True),
        "c_name": agg_df["c_name"].reset_index(drop=True),
        "revenue": agg_df["revenue"].reset_index(drop=True),
        "c_acctbal": agg_df["c_acctbal"].reset_index(drop=True),
        "n_name": agg_df["n_name"].reset_index(drop=True),
        "c_address": agg_df["c_address"].reset_index(drop=True),
        "c_phone": agg_df["c_phone"].reset_index(drop=True),
        "c_comment": agg_df["c_comment"].reset_index(drop=True),
    })
    return result
