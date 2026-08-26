import os
import tempfile
import importlib.util
import linecache
from typing import Any

import torch
import triton
import cudf
import pandas as pd


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _q12_count_kernel(
    shipmode_code_ptr,
    priority_high_ptr,
    commit_days_ptr,
    receipt_days_ptr,
    ship_days_ptr,
    receipt_lo_days,
    receipt_hi_days,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    in_bounds = offs < n_elements

    commit_days = tl.load(commit_days_ptr + offs, mask=in_bounds, other=0)
    receipt_days = tl.load(receipt_days_ptr + offs, mask=in_bounds, other=receipt_lo_days - 1)
    ship_days = tl.load(ship_days_ptr + offs, mask=in_bounds, other=0)

    keep = (
        in_bounds
        & (commit_days < receipt_days)
        & (ship_days < commit_days)
        & (receipt_days >= receipt_lo_days)
        & (receipt_days < receipt_hi_days)
    )

    shipmode_code = tl.load(shipmode_code_ptr + offs, mask=keep, other=0)
    priority_high = tl.load(priority_high_ptr + offs, mask=keep, other=0)

    one = tl.full((BLOCK_SIZE,), 1, tl.int64)
    zero = tl.full((BLOCK_SIZE,), 0, tl.int64)

    is_mode0 = shipmode_code == 0
    is_mode1 = shipmode_code == 1
    is_high = priority_high != 0

    high0 = tl.sum(tl.where(keep & is_mode0 & is_high, one, zero))
    high1 = tl.sum(tl.where(keep & is_mode1 & is_high, one, zero))
    low0 = tl.sum(tl.where(keep & is_mode0 & (~is_high), one, zero))
    low1 = tl.sum(tl.where(keep & is_mode1 & (~is_high), one, zero))

    tl.atomic_add(out_ptr + 0, high0)
    tl.atomic_add(out_ptr + 1, high1)
    tl.atomic_add(out_ptr + 2, low0)
    tl.atomic_add(out_ptr + 3, low1)
'''


def _load_kernels() -> Any:
    """Write Triton kernels to a real Python file and import them for JIT compilation."""
    tmpdir = tempfile.mkdtemp(prefix="q12_triton_")
    path = os.path.join(tmpdir, "_q12_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q12_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to create import spec for Triton kernels")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _launch_q12_count(
    shipmode_code: torch.Tensor,
    priority_high: torch.Tensor,
    commit_days: torch.Tensor,
    receipt_days: torch.Tensor,
    ship_days: torch.Tensor,
    receipt_lo_days: int,
    receipt_hi_days: int,
) -> torch.Tensor:
    """
    GPU/Triton launcher for the Q12 post-join scan.

    Runs one fused Triton pass over joined numeric columns: date predicates, shipmode
    grouping, priority projection, and four global count reductions are evaluated in
    registers. This avoids PyTorch eager mask materialization, filtered gathers, and
    scatter_add temporaries for the memory-bound scan.
    """
    n_elements = int(shipmode_code.numel())
    out = torch.zeros(4, dtype=torch.int64, device=shipmode_code.device)
    if n_elements == 0:
        return out

    block_size = 2048
    grid = (triton.cdiv(n_elements, block_size),)
    _K._q12_count_kernel[grid](
        shipmode_code,
        priority_high,
        commit_days,
        receipt_days,
        ship_days,
        int(receipt_lo_days),
        int(receipt_hi_days),
        out,
        n_elements,
        BLOCK_SIZE=block_size,
        num_warps=8,
    )
    return out


def _query_core(
    l_shipmode_code: torch.Tensor,
    o_orderpriority_high: torch.Tensor,
    l_commitdate: torch.Tensor,
    l_receiptdate: torch.Tensor,
    l_shipdate: torch.Tensor,
    receipt_lo_days: int,
    receipt_hi_days: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    GPU/Triton core for Q12 aggregation.

    Inputs are already joined and encoded numeric GPU tensors. Triton performs the
    memory-bound filter/project/aggregate in one fused kernel, returning the same
    group ids and int64 counts as the reference PyTorch core.
    """
    counts = _launch_q12_count(
        l_shipmode_code,
        o_orderpriority_high,
        l_commitdate,
        l_receiptdate,
        l_shipdate,
        receipt_lo_days,
        receipt_hi_days,
    )
    group_ids = torch.arange(2, device=l_shipmode_code.device, dtype=torch.int64)
    high_counts = counts[0:2]
    low_counts = counts[2:4]
    return group_ids, high_counts, low_counts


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
    SQL:
      SELECT
          l_shipmode,
          SUM(CASE WHEN o_orderpriority = '1-URGENT'
                    OR o_orderpriority = '2-HIGH' THEN 1 ELSE 0 END) AS high_line_count,
          SUM(CASE WHEN o_orderpriority <> '1-URGENT'
                    AND o_orderpriority <> '2-HIGH' THEN 1 ELSE 0 END) AS low_line_count
      FROM orders, lineitem
      WHERE o_orderkey = l_orderkey
        AND l_shipmode IN ('MAIL', 'SHIP')
        AND l_commitdate < l_receiptdate
        AND l_shipdate < l_commitdate
        AND l_receiptdate >= CAST('1994-01-01' AS date)
        AND l_receiptdate < CAST('1995-01-01' AS date)
      GROUP BY l_shipmode
      ORDER BY l_shipmode;

    Description:
      TPC-H Q12. cuDF performs string work, encoding, and the hash join on reduced
      numeric payloads. The hot post-join scan runs in a fused Triton GPU kernel:
      it applies all date predicates and computes high/low counts for the two fixed
      shipmode groups in one coalesced pass, reducing temporary masks/gathers and
      PyTorch scatter overhead.

    Params:
      tables: Dictionary containing cuDF DataFrames "orders" and "lineitem".
      shipmode1, shipmode2: Allowed shipping modes; encoded as group 0 and group 1.
      receipt_lo, receipt_hi: Inclusive/exclusive receipt date bounds.
      priority1, priority2: Order priorities counted as high priority.
    """
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    receipt_lo_days = int(pd.to_datetime(receipt_lo).timestamp() // 86400)
    receipt_hi_days = int(pd.to_datetime(receipt_hi).timestamp() // 86400)

    ship_mask = (df_lineitem["l_shipmode"] == shipmode1) | (df_lineitem["l_shipmode"] == shipmode2)
    li = df_lineitem.loc[
        ship_mask,
        ["l_orderkey", "l_shipmode", "l_shipdate", "l_commitdate", "l_receiptdate"],
    ]

    li_small = cudf.DataFrame()
    li_small["l_orderkey"] = li["l_orderkey"]
    li_small["_shipmode_code"] = (li["l_shipmode"] == shipmode2).astype("int32")
    li_small["_ship_days"] = ((li["l_shipdate"].astype("int64") // 86400).astype("int32"))
    li_small["_commit_days"] = ((li["l_commitdate"].astype("int64") // 86400).astype("int32"))
    li_small["_receipt_days"] = ((li["l_receiptdate"].astype("int64") // 86400).astype("int32"))

    orders_small = cudf.DataFrame()
    orders_small["o_orderkey"] = df_orders["o_orderkey"]
    orders_small["_priority_high"] = (
        (df_orders["o_orderpriority"] == priority1)
        | (df_orders["o_orderpriority"] == priority2)
    ).astype("int32")

    joined = li_small.merge(
        orders_small,
        left_on="l_orderkey",
        right_on="o_orderkey",
        how="inner",
    )

    shipmode_t = torch.as_tensor(joined["_shipmode_code"].to_cupy(), dtype=torch.int32)
    priority_t = torch.as_tensor(joined["_priority_high"].to_cupy(), dtype=torch.int32)
    commit_t = torch.as_tensor(joined["_commit_days"].to_cupy(), dtype=torch.int32)
    receipt_t = torch.as_tensor(joined["_receipt_days"].to_cupy(), dtype=torch.int32)
    ship_t = torch.as_tensor(joined["_ship_days"].to_cupy(), dtype=torch.int32)

    _, high_counts, low_counts = _query_core(
        shipmode_t,
        priority_t,
        commit_t,
        receipt_t,
        ship_t,
        receipt_lo_days,
        receipt_hi_days,
    )

    names = [shipmode1, shipmode2]
    ordered = sorted(range(2), key=lambda i: names[i])
    high_host = high_counts.cpu().tolist()
    low_host = low_counts.cpu().tolist()

    return cudf.DataFrame(
        {
            "l_shipmode": [names[i] for i in ordered],
            "high_line_count": [high_host[i] for i in ordered],
            "low_line_count": [low_host[i] for i in ordered],
        }
    )
