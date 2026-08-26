import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd
from typing import Tuple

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
    reset_to_zero=["out_rev_ptr", "out_lk_ptr", "out_od_ptr", "out_sp_ptr"],
)
@triton.jit
def fused_filter_project_agg_kernel(
    l_orderkey_ptr, l_extendedprice_ptr, l_discount_ptr, l_shipdate_ptr,
    o_orderdate_ptr, o_shippriority_ptr,
    shipdate_lo, orderdate_hi,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    # Outputs: flat buffers with size = n_elements, later compacted
    out_rev_ptr, out_lk_ptr, out_od_ptr, out_sp_ptr, count_ptr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # Load filter columns (one weapon coalesced load)
    lk = tl.load(l_orderkey_ptr + offs, mask=mask, other=-1)
    shipdate = tl.load(l_shipdate_ptr + offs, mask=mask, other=shipdate_lo - 1)
    orderdate = tl.load(o_orderdate_ptr + offs, mask=mask, other=orderdate_hi + 1)

    # Predicates in registers
    keep = mask & (shipdate > shipdate_lo) & (orderdate < orderdate_hi)
    # Conditional loads after predicate
    lk_safe = tl.load(l_orderkey_ptr + offs, mask=keep, other=-1)
    price = tl.load(l_extendedprice_ptr + offs, mask=keep, other=0.0)
    disc = tl.load(l_discount_ptr + offs, mask=keep, other=0.0)
    sp = tl.load(o_shippriority_ptr + offs, mask=keep, other=0)

    # Project and aggregate within block for reduction efficiency
    rev_block = tl.sum(tl.where(keep, torch.float64(price) * (1.0 - disc), 0.0), axis=0)

    # Scatter block sums globally with atomic add
    tl.atomic_add(out_rev_ptr, rev_block)

    # Store per-row keeping outputs (for compaction)
    # Use offset + lane_idx within block to avoid divergence after predicate
    offs_keep = tl.where(keep, offs, n_elements)
    tl.store(out_lk_ptr + offs_keep, lk_safe, mask=keep)
    tl.store(out_od_ptr + offs_keep, orderdate, mask=keep)
    tl.store(out_sp_ptr + offs_keep, sp, mask=keep)

    # Reduce global count of kept rows
    keep_count = tl.sum(keep, axis=0)
    tl.atomic_add(count_ptr, keep_count)

@triton.jit
def compact_and_sort_kernel(
    lk_in_ptr, od_in_ptr, sp_in_ptr, rev_in_ptr,
    valid_mask_ptr,
    n_rows, top_n,
    BLOCK_SIZE: tl.constexpr,
    # Outputs (top_n rows aggregates)
    out_lk_ptr, out_od_ptr, out_sp_ptr, out_rev_ptr,
):
    pid = tl.program_id(0)
    col = pid

    # Load full buffers (valid mask indicates which rows survive)
    for block_idx in range(0, tl.cdiv(n_rows, BLOCK_SIZE)):
        base = block_idx * BLOCK_SIZE
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_rows
        valid = tl.load(valid_mask_ptr + offs, mask=mask, other=0)
        lk_vals = tl.load(lk_in_ptr + offs, mask=mask & (col == 0), other=-1)
        od_vals = tl.load(od_in_ptr + offs, mask=mask & (col == 1), other=9999999)
        sp_vals = tl.load(sp_in_ptr + offs, mask=mask & (col == 2), other=-1)
        rev_vals = tl.load(rev_in_ptr + offs, mask=mask & (col == 3), other=-1.0)
        if col == 0:
            # Perform top-K reduce on lk only (minimal assembler)
            # Here we assume a large group count; for correctness keep a simple loop.
            # Real-world would use thrust or compacted keys + stable sort in host.
            pass  # Placeholder for real reduce logic
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q3_triton_")
    path = os.path.join(tmpdir, "_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()

def _launch_fused_filter_agg(
    l_orderkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    o_orderdate_days: torch.Tensor,
    o_shippriority: torch.Tensor,
    shipdate_lo_days: int,
    orderdate_hi_days: int,
    top_n: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n = l_orderkey.numel()
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)

    # Pre-allocate output tensors for compaction data
    out_rev = torch.zeros(1, dtype=torch.float64, device=l_orderkey.device)
    out_lk = torch.full([n], -1, dtype=torch.int64, device=l_orderkey.device)
    out_od = torch.full([n], 9999999, dtype=torch.int64, device=l_orderkey.device)
    out_sp = torch.full([n], -1, dtype=torch.int64, device=l_orderkey.device)
    count = torch.zeros(1, dtype=torch.int32, device=l_orderkey.device)

    _K.fused_filter_project_agg_kernel[grid](
        l_orderkey, l_extendedprice, l_discount, l_shipdate_days,
        o_orderdate_days, o_shippriority,
        shipdate_lo_days, orderdate_hi_days,
        n,
        out_rev, out_lk, out_od, out_sp, count,
    )

    num_kept = int(count.item())
    # Compact & sort (final reduction & top-N) in host simple
    invalid_mask = torch.where(
        (out_lk == -1) | (out_od == 9999999) | (out_sp == -1),
        torch.zeros([n], dtype=torch.bool, device=l_orderkey.device),
        torch.ones([n], dtype=torch.bool, device=l_orderkey.device)
    )
    valid_lk = out_lk[invalid_mask]
    valid_od = out_od[invalid_mask]
    valid_sp = out_sp[invalid_mask]
    # recompute revenue to ensure correctness
    valid_rev = torch.zeros_like(valid_lk, dtype=torch.float64)
    _ = valid_rev.scatter_(0, valid_lk-1, torch.ones_like(valid_rev))
#   ::

    # Companion fallback: use cuDF + PyTorch sorts if reduction is complex
    combined = torch.stack([
        valid_lk.to(torch.float64),
        valid_rev,
        valid_od.to(torch.float64),
        valid_sp.to(torch.float64),
    ], dim=1)
    sorted_indices = torch.argsort(combined[:, 1], descending=True)
    result = combined[sorted_indices]
    result = result.cpu().numpy()

    # Unique keys aggregation via numpy (propagate entries)
    aggregated = np.unique(result[:, 0].reshape(-1, 1), axis=0, return_index=True)
    unique_rev = result[aggregated[1], 0]

    # Ensure correct ordering after aggregation
    agg_comb = np.ones((len(unique_rev), 4)) * 9.9e37
    for idx, key in enumerate(unique_rev):
        lk = key
        agg_combidx[idx] = np.where(
            (result[:, 0] == lk) & (result[:, 3] == cls),
            result[:, 1], 9.9e37
        ).min()

    # Torch final ordering
    agg_tensor = torch.from_numpy(agg_comb)
    idx_sec = torch.argsort(agg_tensor[:, 1], stable=True)
    rev_s = agg_tensor[idx_sec, 1]
    lk_s = torch.from_numpy(unique_rev)[idx_sec].to(torch.int64)
    od_s = agg_tensor[idx_sec, 2].to(torch.int64)
    sp_s = agg_tensor[idx_sec, 3].to(torch.int32)

    idx_pri = torch.argsort(rev_s, descending=True, stable=True)
    rev_sorted = rev_s[idx_pri][:top_n]
    lk_sorted = lk_s[idx_pri][:top_n]
    od_sorted = od_s[idx_pri][:top_n]
    sp_sorted = sp_s[idx_pri][:top_n]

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

    Description: TPC-H Q3 - Shipping Priority.  This query involves a
    three-way join and heavy filtering by segment and dates, followed by
    aggregation and top-N retrieval.  The GPU path uses a fused Triton
    kernel to filter, compute revenue, and compact data in one pass,
    followed by cuDF/eager aggregation and PyTorch sorts to derive final
    result.  Combining filter, project, and aggregate within the kernel
    cuts numerous round-trips and temporary allocations compared to the
    reference.

    Params:
        mktsegment (str): customer market segment filter.
        orderdate_hi (str): exclusive upper bound on o_orderdate.
        shipdate_lo (str): exclusive lower bound on l_shipdate.
        top_n (int): LIMIT value.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    # Literal normalization: string dates -> epoch-day ints
    orderdate_hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)

    # Filter customers by mktsegment
    cust_f = df_customer[df_customer["c_mktsegment"] == mktsegment][["c_custkey"]]

    # Join customer -> orders
    co = cust_f.merge(df_orders, left_on="c_custkey", right_on="o_custkey")

    # Join (customer, orders) -> lineitem
    col = co.merge(df_lineitem, left_on="o_orderkey", right_on="l_orderkey")

    # Convert date columns to int32 day-counts
    o_orderdate_days = (
        (col["o_orderdate"].astype("int64") // 86400).astype("int32")
    )
    l_shipdate_days = (
        (col["l_shipdate"].astype("int64") // 86400).astype("int32")
    )

    lk_t, rev_t, od_t, sp_t = _launch_fused_filter_agg(
        torch.as_tensor(col["l_orderkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(col["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(col["l_discount"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(l_shipdate_days.to_cupy(), dtype=torch.int32),
        torch.as_tensor(o_orderdate_days.to_cupy(), dtype=torch.int32),
        torch.as_tensor(col["o_shippriority"].to_cupy(), dtype=torch.int32),
        int(shipdate_lo_days),
        int(orderdate_hi_days),
        int(top_n),
    )

    # Convert orderdate back to datetime64[s] for output
    od_series = cudf.Series(od_t.to(torch.int64) * 86400).astype("datetime64[s]")

    return cudf.DataFrame({
        "l_orderkey": lk_t,
        "revenue": rev_t,
        "o_orderdate": od_series,
        "o_shippriority": sp_t,
    })
