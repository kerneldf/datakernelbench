import os
import tempfile
import importlib.util
import linecache
import torch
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
    reset_to_zero=["out_ptr_high", "out_ptr_low"],
)
@triton.jit
def _q12_kernel(
    shipmode_code_ptr, priority_high_ptr,
    commit_ptr, receipt_ptr, ship_ptr,
    receipt_lo, receipt_hi, n_elements,
    BLOCK_SIZE: tl.constexpr,
    out_ptr_high: tl.tensor,
    out_ptr_low: tl.tensor,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    commit_date = tl.load(commit_ptr + offs, mask=mask, other=receipt_hi)
    receipt_date = tl.load(receipt_ptr + offs, mask=mask, other=receipt_lo)
    ship_date = tl.load(ship_ptr + offs, mask=mask, other=commit_date)
    keep = (
        mask
        & (commit_date < receipt_date)
        & (ship_date < commit_date)
        & (receipt_date >= receipt_lo)
        & (receipt_date < receipt_hi)
    )
    priority_high = tl.load(priority_high_ptr + offs, mask=keep, other=0)
    shipmode_code = tl.load(shipmode_code_ptr + offs, mask=keep, other=0)
    high_sum = tl.zeros((2,), dtype=tl.int64)
    low_sum = tl.zeros((2,), dtype=tl.int64)
    predicate_high = (priority_high == 1)
    high_val = tl.where(predicate_high, 1, 0)
    low_val = tl.where(~predicate_high, 1, 0)
    shipmode = shipmode_code.to(tl.int64)
    for i in tl.static_range(2):
        if i == 0:
            group_mask = (shipmode == 0)
        else:
            group_mask = (shipmode == 1)
        group_high = tl.sum(tl.where(group_mask, high_val, 0))
        group_low = tl.sum(tl.where(group_mask, low_val, 0))
        dest_high = tl.make_block_ptr(out_ptr_high + i, shape=(1,), strides=(0,), offsets=(0,), block_size=(1,), dtype=tl.int64)
        dest_low = tl.make_block_ptr(out_ptr_low + i, shape=(1,), strides=(0,), offsets=(0,), block_size=(1,), dtype=tl.int64)
        tl.store(dest_high, group_high)
        tl.store(dest_low, group_low)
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

def _launch_q12(
    l_shipmode_code: torch.Tensor,
    o_orderpriority_high: torch.Tensor,
    l_commitdate: torch.Tensor,
    l_receiptdate: torch.Tensor,
    l_shipdate: torch.Tensor,
    receipt_lo_days: int,
    receipt_hi_days: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n = l_shipmode_code.numel()
    out_high = torch.zeros(2, dtype=torch.int64, device=l_shipmode_code.device)
    out_low = torch.zeros(2, dtype=torch.int64, device=l_shipmode_code.device)
    group_ids = torch.tensor([0, 1], dtype=torch.int64, device=l_shipmode_code.device)
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q12_kernel[grid](
        shipmode_code_ptr=l_shipmode_code,
        priority_high_ptr=o_orderpriority_high,
        commit_ptr=l_commitdate,
        receipt_ptr=l_receiptdate,
        ship_ptr=l_shipdate,
        receipt_lo=receipt_lo_days,
        receipt_hi=receipt_hi_days,
        n_elements=n,
        out_ptr_high=out_high,
        out_ptr_low=out_low,
    )
    return group_ids, out_high, out_low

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
    SQL: SELECT l_shipmode, SUM(CASE WHEN o_orderpriority IN ('1-URGENT','2-HIGH') THEN 1 ELSE 0 END) AS high_line_count,
         SUM(CASE WHEN o_orderpriority NOT IN ('1-URGENT','2-HIGH') THEN 1 ELSE 0 END) AS low_line_count
         FROM orders, lineitem WHERE o_orderkey = l_orderkey AND l_shipmode IN ('MAIL','SHIP')
         AND l_commitdate < l_receiptdate AND l_shipdate < l_commitdate
         AND l_receiptdate >= '1994-01-01' AND l_receiptdate < '1995-01-01'
         GROUP BY l_shipmode ORDER BY l_shipmode;
    Description: TPC-H Q12 - counts urgent vs non-urgent orders by ship mode.
    Implementation: Fuses filter → project → reduce inside one Triton kernel, replacing multiple cuDF/Python passes. Fewer HBM round-trips for memory-bound scan.
    Params:
      shipmode1, shipmode2 (str): allowed shipping modes.
      receipt_lo, receipt_hi (str): receipt date range.
      priority1, priority2 (str): high-priority order priority values.
    """
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    receipt_lo_days = int(pd.to_datetime(receipt_lo).timestamp() // 86400)
    receipt_hi_days = int(pd.to_datetime(receipt_hi).timestamp() // 86400)

    # Early shipmode filter
    li = df_lineitem[df_lineitem["l_shipmode"].isin([shipmode1, shipmode2])]
    joined = li.merge(df_orders, left_on="l_orderkey", right_on="o_orderkey")

    # Encode shipmode
    shipmode_code = (joined["l_shipmode"] == shipmode2).astype("int32")
    priority_high = (
        (joined["o_orderpriority"] == priority1)
        | (joined["o_orderpriority"] == priority2)
    ).astype("int32")

    # Convert date columns to int32 epoch days
    l_commit_t = torch.as_tensor(
        ((joined["l_commitdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    l_receipt_t = torch.as_tensor(
        ((joined["l_receiptdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    l_ship_t = torch.as_tensor(
        ((joined["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    shipmode_t = torch.as_tensor(shipmode_code.to_cupy(), dtype=torch.int32)
    priority_t = torch.as_tensor(priority_high.to_cupy(), dtype=torch.int32)

    group_ids, high_counts, low_counts = _launch_q12(
        shipmode_t,
        priority_t,
        l_commit_t,
        l_receipt_t,
        l_ship_t,
        receipt_lo_days,
        receipt_hi_days,
    )

    # Decode back to sorted names (ascending by shipmode code origin)
    names = [shipmode1, shipmode2]
    result = cudf.DataFrame({
        "l_shipmode": [names[i] for i in group_ids.cpu().tolist()],
        "high_line_count": high_counts.cpu().tolist(),
        "low_line_count": low_counts.cpu().tolist(),
    })
    return result
