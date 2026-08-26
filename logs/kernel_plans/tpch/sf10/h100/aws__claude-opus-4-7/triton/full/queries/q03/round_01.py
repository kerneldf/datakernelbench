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
def _q3_filter_project_kernel(
    # inputs
    l_orderkey_ptr,
    l_extendedprice_ptr,
    l_discount_ptr,
    l_shipdate_ptr,
    o_orderdate_ptr,
    o_shippriority_ptr,
    # filter bounds
    shipdate_lo,
    orderdate_hi,
    # outputs
    out_lk_ptr,
    out_od_ptr,
    out_sp_ptr,
    out_rev_ptr,
    counter_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    in_bounds = offs < n_elements

    # Load filter columns first (cheap int32)
    shipdate = tl.load(l_shipdate_ptr + offs, mask=in_bounds, other=shipdate_lo)
    orderdate = tl.load(o_orderdate_ptr + offs, mask=in_bounds, other=orderdate_hi)

    keep = in_bounds & (shipdate > shipdate_lo) & (orderdate < orderdate_hi)

    # Compute per-block compaction via prefix sum on keep flags
    keep_i = keep.to(tl.int32)
    local_idx = tl.cumsum(keep_i, axis=0) - keep_i
    n_keep = tl.sum(keep_i, axis=0)

    # Reserve a slot range in output via atomic add (one per block)
    base = tl.atomic_add(counter_ptr, n_keep)

    # Conditionally load the remaining columns
    lk = tl.load(l_orderkey_ptr + offs, mask=keep, other=0)
    sp = tl.load(o_shippriority_ptr + offs, mask=keep, other=0)
    price = tl.load(l_extendedprice_ptr + offs, mask=keep, other=0.0)
    disc = tl.load(l_discount_ptr + offs, mask=keep, other=0.0)
    rev = price * (1.0 - disc)

    out_offs = base + local_idx
    tl.store(out_lk_ptr + out_offs, lk, mask=keep)
    tl.store(out_od_ptr + out_offs, orderdate, mask=keep)
    tl.store(out_sp_ptr + out_offs, sp, mask=keep)
    tl.store(out_rev_ptr + out_offs, rev, mask=keep)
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


def _launch_filter_project(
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
    Single fused Triton pass:
      * applies both date predicates,
      * computes revenue = price * (1 - discount),
      * compacts surviving rows into dense output buffers,
      * uses one atomic counter for stable per-block slot assignment.

    Returns dense (lk, od, sp, rev) tensors of length = number of survivors.
    """
    n = l_orderkey.numel()
    device = l_orderkey.device

    # Worst-case sized buffers; trimmed after launch.
    out_lk = torch.empty(n, dtype=torch.int64, device=device)
    out_od = torch.empty(n, dtype=torch.int32, device=device)
    out_sp = torch.empty(n, dtype=torch.int32, device=device)
    out_rev = torch.empty(n, dtype=torch.float64, device=device)
    counter = torch.zeros(1, dtype=torch.int32, device=device)

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q3_filter_project_kernel[grid](
        l_orderkey,
        l_extendedprice,
        l_discount,
        l_shipdate_days,
        o_orderdate_days,
        o_shippriority,
        int(shipdate_lo_days),
        int(orderdate_hi_days),
        out_lk,
        out_od,
        out_sp,
        out_rev,
        counter,
        n,
    )
    n_keep = int(counter.item())
    return (
        out_lk[:n_keep],
        out_od[:n_keep],
        out_sp[:n_keep],
        out_rev[:n_keep],
    )


def _aggregate_and_topk(
    lk: torch.Tensor,
    od: torch.Tensor,
    sp: torch.Tensor,
    rev: torch.Tensor,
    top_n: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Aggregate revenue per (lk, od, sp) group and return top-N.

    Runs on cuDF (groupby is heavily optimized there). Input is the dense
    survivor set produced by the fused Triton pass, which is already much
    smaller than the joined table (filter typically keeps ~25% of rows).
    """
    if lk.numel() == 0:
        empty_lk = torch.empty(0, dtype=torch.int64, device=lk.device)
        empty_rev = torch.empty(0, dtype=torch.float64, device=lk.device)
        empty_od = torch.empty(0, dtype=torch.int32, device=lk.device)
        empty_sp = torch.empty(0, dtype=torch.int32, device=lk.device)
        return empty_lk, empty_rev, empty_od, empty_sp

    df = cudf.DataFrame(
        {
            "lk": cudf.Series(lk),
            "od": cudf.Series(od),
            "sp": cudf.Series(sp),
            "rev": cudf.Series(rev),
        }
    )
    g = df.groupby(["lk", "od", "sp"], as_index=False, sort=False).agg({"rev": "sum"})
    # ORDER BY revenue DESC, o_orderdate ASC LIMIT top_n
    g = g.sort_values(["rev", "od"], ascending=[False, True]).head(top_n)

    lk_out = torch.as_tensor(g["lk"].to_cupy(), dtype=torch.int64)
    od_out = torch.as_tensor(g["od"].to_cupy(), dtype=torch.int32)
    sp_out = torch.as_tensor(g["sp"].to_cupy(), dtype=torch.int32)
    rev_out = torch.as_tensor(g["rev"].to_cupy(), dtype=torch.float64)
    return lk_out, rev_out, od_out, sp_out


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
        TPC-H Q3 — Shipping Priority. Joins are still performed by cuDF
        (string predicate on c_mktsegment, two int64 hash joins). The hot
        post-join scan is replaced by a single fused Triton kernel that:
          * applies both date predicates,
          * computes revenue = l_extendedprice * (1 - l_discount),
          * stream-compacts the surviving rows into dense output buffers
            via a per-block prefix-sum + one atomic slot reservation.
        This avoids the reference's 4 separate boolean indexings and the
        unique/scatter_add path. The dense survivor set is then aggregated
        with cuDF groupby (highly tuned hash-agg) and a small sort/head
        produces the top-N. Net effect: one HBM scan of the joined columns
        instead of many, far less temporary memory traffic.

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

    # cuDF: customer filter + two hash joins (kept on cuDF: it's the best tool here).
    cust_f = df_customer[df_customer["c_mktsegment"] == mktsegment][["c_custkey"]]
    co = cust_f.merge(
        df_orders[["o_orderkey", "o_custkey", "o_orderdate", "o_shippriority"]],
        left_on="c_custkey",
        right_on="o_custkey",
    )
    col = co.merge(
        df_lineitem[["l_orderkey", "l_extendedprice", "l_discount", "l_shipdate"]],
        left_on="o_orderkey",
        right_on="l_orderkey",
    )

    # Encode dates as int32 epoch days for the kernel.
    o_orderdate_days = (col["o_orderdate"].astype("int64") // 86400).astype("int32")
    l_shipdate_days = (col["l_shipdate"].astype("int64") // 86400).astype("int32")

    lk_t = torch.as_tensor(col["l_orderkey"].to_cupy(), dtype=torch.int64)
    price_t = torch.as_tensor(col["l_extendedprice"].to_cupy(), dtype=torch.float64)
    disc_t = torch.as_tensor(col["l_discount"].to_cupy(), dtype=torch.float64)
    ship_t = torch.as_tensor(l_shipdate_days.to_cupy(), dtype=torch.int32)
    odate_t = torch.as_tensor(o_orderdate_days.to_cupy(), dtype=torch.int32)
    sp_t = torch.as_tensor(col["o_shippriority"].to_cupy(), dtype=torch.int32)

    # Fused filter + project + compact (Triton).
    lk_d, od_d, sp_d, rev_d = _launch_filter_project(
        lk_t,
        price_t,
        disc_t,
        ship_t,
        odate_t,
        sp_t,
        shipdate_lo_days,
        orderdate_hi_days,
    )

    # Group-by + top-N (cuDF).
    lk_out, rev_out, od_out, sp_out = _aggregate_and_topk(
        lk_d, od_d, sp_d, rev_d, int(top_n)
    )

    od_series = cudf.Series(od_out.to(torch.int64) * 86400).astype("datetime64[s]")

    return cudf.DataFrame(
        {
            "l_orderkey": lk_out,
            "revenue": rev_out,
            "o_orderdate": od_series,
            "o_shippriority": sp_out,
        }
    )
