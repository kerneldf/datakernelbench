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
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q12_kernel(
    shipmode_ptr,      # int8: 0=MAIL, 1=SHIP
    priority_ptr,      # int8: 1 if high-priority else 0
    commit_ptr,        # int32 epoch days
    receipt_ptr,       # int32 epoch days
    ship_ptr,          # int32 epoch days
    receipt_lo,
    receipt_hi,
    out_ptr,           # int64[4]: [mail_high, mail_low, ship_high, ship_low]
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    receipt = tl.load(receipt_ptr + offs, mask=mask, other=0)
    commit = tl.load(commit_ptr + offs, mask=mask, other=0)
    ship = tl.load(ship_ptr + offs, mask=mask, other=0)

    keep = (
        mask
        & (commit < receipt)
        & (ship < commit)
        & (receipt >= receipt_lo)
        & (receipt < receipt_hi)
    )

    sm = tl.load(shipmode_ptr + offs, mask=keep, other=0)
    pr = tl.load(priority_ptr + offs, mask=keep, other=0)

    is_mail = keep & (sm == 0)
    is_ship = keep & (sm == 1)
    is_high = pr != 0

    mail_high = tl.sum(tl.where(is_mail & is_high, 1, 0).to(tl.int64))
    mail_low  = tl.sum(tl.where(is_mail & (~is_high), 1, 0).to(tl.int64))
    ship_high = tl.sum(tl.where(is_ship & is_high, 1, 0).to(tl.int64))
    ship_low  = tl.sum(tl.where(is_ship & (~is_high), 1, 0).to(tl.int64))

    tl.atomic_add(out_ptr + 0, mail_high)
    tl.atomic_add(out_ptr + 1, mail_low)
    tl.atomic_add(out_ptr + 2, ship_high)
    tl.atomic_add(out_ptr + 3, ship_low)
'''


def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q12_triton_")
    path = os.path.join(tmpdir, "_q12_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q12_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def run_query(
    tables: dict[str, cudf.DataFrame],
    shipmode1: str = "MAIL",
    shipmode2: str = "SHIP",
    receipt_lo: str = "1994-01-01",
    receipt_hi: str = "1995-01-01",
    priority1: str = "1-URGENT",
    priority2: str = "2-HIGH",
) -> cudf.DataFrame:
    """
    SQL: SELECT l_shipmode,
            SUM(CASE WHEN o_orderpriority IN ('1-URGENT','2-HIGH') THEN 1 ELSE 0 END) AS high_line_count,
            SUM(CASE WHEN o_orderpriority NOT IN ('1-URGENT','2-HIGH') THEN 1 ELSE 0 END) AS low_line_count
         FROM orders, lineitem
         WHERE o_orderkey = l_orderkey AND l_shipmode IN ('MAIL','SHIP')
           AND l_commitdate < l_receiptdate AND l_shipdate < l_commitdate
           AND l_receiptdate >= '1994-01-01' AND l_receiptdate < '1995-01-01'
         GROUP BY l_shipmode ORDER BY l_shipmode;

    Description: TPC-H Q12. cuDF performs the shipmode pre-filter, the join with orders,
    and the string -> small-integer encoding (MAIL/SHIP -> 0/1; high priority flag -> 0/1).
    A single fused Triton kernel then scans the joined result, applies the date predicates,
    and accumulates four counts (mail_high, mail_low, ship_high, ship_low) via 4 atomic adds
    per block. This collapses the reference's mask + boolean-index + scatter_add into one
    memory-bound pass over the columns, eliminating intermediate boolean / gather tensors.

    Params:
      shipmode1, shipmode2 (str): allowed shipping modes (MAIL, SHIP).
      receipt_lo, receipt_hi (str): receipt date range.
      priority1, priority2 (str): high-priority order priority values.
    """
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    receipt_lo_days = int(pd.to_datetime(receipt_lo).timestamp() // 86400)
    receipt_hi_days = int(pd.to_datetime(receipt_hi).timestamp() // 86400)

    # Pre-filter lineitem on shipmode (reduces join size dramatically)
    li = df_lineitem[df_lineitem["l_shipmode"].isin([shipmode1, shipmode2])]

    # Project only what's needed before the join to keep the join payload small.
    li_small = li[[
        "l_orderkey", "l_shipmode",
        "l_commitdate", "l_receiptdate", "l_shipdate",
    ]]
    o_small = df_orders[["o_orderkey", "o_orderpriority"]]

    joined = li_small.merge(o_small, left_on="l_orderkey", right_on="o_orderkey")

    # Encode shipmode: MAIL=0, SHIP=1 (int8)
    shipmode_code = (joined["l_shipmode"] == shipmode2).astype("int8")
    priority_high = (
        (joined["o_orderpriority"] == priority1)
        | (joined["o_orderpriority"] == priority2)
    ).astype("int8")

    commit_days = (joined["l_commitdate"].astype("int64") // 86400).astype("int32")
    receipt_days = (joined["l_receiptdate"].astype("int64") // 86400).astype("int32")
    ship_days = (joined["l_shipdate"].astype("int64") // 86400).astype("int32")

    shipmode_t = torch.as_tensor(shipmode_code.to_cupy(), dtype=torch.int8)
    priority_t = torch.as_tensor(priority_high.to_cupy(), dtype=torch.int8)
    commit_t = torch.as_tensor(commit_days.to_cupy(), dtype=torch.int32)
    receipt_t = torch.as_tensor(receipt_days.to_cupy(), dtype=torch.int32)
    ship_t = torch.as_tensor(ship_days.to_cupy(), dtype=torch.int32)

    n = shipmode_t.numel()
    out = torch.zeros(4, dtype=torch.int64, device=shipmode_t.device)

    if n > 0:
        grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
        _K._q12_kernel[grid](
            shipmode_t, priority_t, commit_t, receipt_t, ship_t,
            receipt_lo_days, receipt_hi_days,
            out, n,
        )

    counts = out.cpu().tolist()
    mail_high, mail_low, ship_high, ship_low = counts[0], counts[1], counts[2], counts[3]

    # Output sorted alphabetically by l_shipmode (MAIL < SHIP).
    result = cudf.DataFrame({
        "l_shipmode": [shipmode1, shipmode2],
        "high_line_count": [mail_high, ship_high],
        "low_line_count": [mail_low, ship_low],
    })
    return result
