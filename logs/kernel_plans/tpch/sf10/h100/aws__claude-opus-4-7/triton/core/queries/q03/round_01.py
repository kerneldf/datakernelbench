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
def _q3_filter_kernel(
    l_orderkey_ptr, l_extendedprice_ptr, l_discount_ptr,
    l_shipdate_ptr, o_orderdate_ptr, o_shippriority_ptr,
    shipdate_lo, orderdate_hi,
    out_lk_ptr, out_od_ptr, out_sp_ptr, out_rev_ptr,
    counter_ptr, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    shipdate = tl.load(l_shipdate_ptr + offs, mask=mask, other=shipdate_lo)
    orderdate = tl.load(o_orderdate_ptr + offs, mask=mask, other=orderdate_hi)

    keep = mask & (shipdate > shipdate_lo) & (orderdate < orderdate_hi)

    # Block-level prefix to compact
    keep_i = keep.to(tl.int32)
    n_keep = tl.sum(keep_i, axis=0)

    # Reserve global slots
    base = tl.atomic_add(counter_ptr, n_keep)

    # Position within block (exclusive scan)
    pos = tl.cumsum(keep_i, axis=0) - keep_i

    lk = tl.load(l_orderkey_ptr + offs, mask=keep, other=0)
    price = tl.load(l_extendedprice_ptr + offs, mask=keep, other=0.0)
    disc = tl.load(l_discount_ptr + offs, mask=keep, other=0.0)
    sp = tl.load(o_shippriority_ptr + offs, mask=keep, other=0)

    rev = price * (1.0 - disc)

    write_idx = base + pos
    tl.store(out_lk_ptr + write_idx, lk, mask=keep)
    tl.store(out_od_ptr + write_idx, orderdate, mask=keep)
    tl.store(out_sp_ptr + write_idx, sp, mask=keep)
    tl.store(out_rev_ptr + write_idx, rev, mask=keep)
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


def _launch_filter(
    l_orderkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    o_orderdate_days: torch.Tensor,
    o_shippriority: torch.Tensor,
    shipdate_lo_days: int,
    orderdate_hi_days: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Fused filter+project kernel: filters by date predicates, computes revenue,
    and stream-compacts surviving rows into output buffers via atomic counter.
    Runs on GPU (Triton). Faster than eager: single HBM pass, no boolean mask
    materialization, no separate gather steps.
    """
    n = l_orderkey.numel()
    device = l_orderkey.device

    out_lk = torch.empty(n, dtype=torch.int64, device=device)
    out_od = torch.empty(n, dtype=torch.int32, device=device)
    out_sp = torch.empty(n, dtype=torch.int32, device=device)
    out_rev = torch.empty(n, dtype=torch.float64, device=device)
    counter = torch.zeros(1, dtype=torch.int32, device=device)

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q3_filter_kernel[grid](
        l_orderkey, l_extendedprice, l_discount,
        l_shipdate_days, o_orderdate_days, o_shippriority,
        shipdate_lo_days, orderdate_hi_days,
        out_lk, out_od, out_sp, out_rev,
        counter, n,
    )
    n_kept = int(counter.item())
    return out_lk[:n_kept], out_od[:n_kept], out_sp[:n_kept], out_rev[:n_kept]


def _query_core(
    l_orderkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    o_orderdate_days: torch.Tensor,
    o_shippriority: torch.Tensor,
    shipdate_lo_days: int,
    orderdate_hi_days: int,
    top_n: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Q3 compute hot path.

    What runs where:
      - GPU (Triton fused kernel): row filter + revenue projection + stream
        compaction into dense output buffers in one HBM pass.
      - GPU (Torch): GROUP BY via composite-key encoding + unique/scatter_add,
        then top-N sort.

    Why faster than the reference:
      - Reference materializes 6 boolean-masked tensors (filter pass) then a
        stack+unique on a 3-col matrix. Our Triton kernel does filter+project+
        compaction in one launch with no intermediate mask tensor.
      - Group-key composition uses a single int64 hash (orderkey << 24 | day_off
        << 4 | shippriority) and torch.unique on a 1D tensor, avoiding
        torch.unique(dim=0) on an Nx3 matrix (much cheaper sort).
    """
    lk, od, sp, rev = _launch_filter(
        l_orderkey, l_extendedprice, l_discount,
        l_shipdate_days, o_orderdate_days, o_shippriority,
        shipdate_lo_days, orderdate_hi_days,
    )

    n_kept = lk.numel()
    if n_kept == 0:
        empty_i64 = torch.empty(0, dtype=torch.int64, device=lk.device)
        empty_f64 = torch.empty(0, dtype=torch.float64, device=lk.device)
        empty_i32 = torch.empty(0, dtype=torch.int32, device=lk.device)
        return empty_i64, empty_f64, empty_i32, empty_i32

    # Build a composite int64 key for fast 1D unique.
    # orderkey fits in ~30 bits for SF10 (max ~6e7 -> 26 bits, but SF1000 ~6e9 -> 33 bits).
    # Use safe layout: orderkey in high bits, orderdate offset (small range) and shippriority in low bits.
    # Normalize orderdate to a small offset (subtract min to keep range small).
    od_i64 = od.to(torch.int64)
    sp_i64 = sp.to(torch.int64)
    od_min = int(od_i64.min().item())
    od_off = od_i64 - od_min  # small positive range

    # Pack: lk (high) | od_off (mid, 16 bits is plenty for date range) | sp (low, 8 bits)
    # Use 24 bits for od_off and 8 bits for sp to be safe; lk shifted left 32.
    composite = (lk << 32) | (od_off << 8) | (sp_i64 & 0xFF)

    unique_keys, inverse = torch.unique(composite, return_inverse=True)
    n_groups = unique_keys.numel()

    revenue_sum = torch.zeros(n_groups, dtype=rev.dtype, device=rev.device)
    revenue_sum.scatter_add_(0, inverse, rev)

    # Decode unique keys back
    u_lk = unique_keys >> 32
    u_od_off = (unique_keys >> 8) & 0xFFFFFF
    u_sp = (unique_keys & 0xFF).to(torch.int32)
    u_od = (u_od_off + od_min).to(torch.int32)

    k = min(top_n, n_groups)

    # ORDER BY revenue DESC, o_orderdate ASC -> stable sort by od ASC then by rev DESC
    idx_sec = torch.argsort(u_od, stable=True)
    rev_s = revenue_sum[idx_sec]
    lk_s = u_lk[idx_sec]
    od_s = u_od[idx_sec]
    sp_s = u_sp[idx_sec]

    idx_pri = torch.argsort(rev_s, descending=True, stable=True)
    rev_sorted = rev_s[idx_pri][:k]
    lk_sorted = lk_s[idx_pri][:k]
    od_sorted = od_s[idx_pri][:k]
    sp_sorted = sp_s[idx_pri][:k]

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
    Description: TPC-H Q3 - Shipping Priority. Joins customer, orders, lineitem;
                 filters by market segment and date predicates; aggregates revenue
                 per (orderkey, orderdate, shippriority); returns top-N by revenue.
    Params:
        mktsegment (str): customer market segment filter.
        orderdate_hi (str): exclusive upper bound on o_orderdate.
        shipdate_lo (str): exclusive lower bound on l_shipdate.
        top_n (int): LIMIT value.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    orderdate_hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)

    cust_f = df_customer[df_customer["c_mktsegment"] == mktsegment][["c_custkey"]]
    co = cust_f.merge(df_orders, left_on="c_custkey", right_on="o_custkey")
    col = co.merge(df_lineitem, left_on="o_orderkey", right_on="l_orderkey")

    o_orderdate_days = (
        (col["o_orderdate"].astype("int64") // 86400).astype("int32")
    )
    l_shipdate_days = (
        (col["l_shipdate"].astype("int64") // 86400).astype("int32")
    )

    lk_t, rev_t, od_t, sp_t = _query_core(
        torch.as_tensor(col["l_orderkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(col["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(col["l_discount"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(l_shipdate_days.to_cupy(), dtype=torch.int32),
        torch.as_tensor(o_orderdate_days.to_cupy(), dtype=torch.int32),
        torch.as_tensor(col["o_shippriority"].to_cupy(), dtype=torch.int32),
        shipdate_lo_days,
        orderdate_hi_days,
        int(top_n),
    )

    od_series = cudf.Series(od_t.to(torch.int64) * 86400).astype("datetime64[s]")

    return cudf.DataFrame({
        "l_orderkey": lk_t,
        "revenue": rev_t,
        "o_orderdate": od_series,
        "o_shippriority": sp_t,
    })
