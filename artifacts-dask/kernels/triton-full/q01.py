import os
import tempfile
import importlib.util
import linecache
from types import ModuleType
from typing import Any

import torch
import triton
import cudf
import dask_cudf
import pandas as pd


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _q1_kernel(
    shipday_ptr,
    is_a_ptr,
    is_n_ptr,
    is_r_ptr,
    is_f_ptr,
    is_o_ptr,
    qty_ptr,
    price_ptr,
    discount_ptr,
    tax_ptr,
    sum_out_ptr,
    count_out_ptr,
    cutoff_day,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    lane_mask = offs < n_elements

    shipday = tl.load(shipday_ptr + offs, mask=lane_mask, other=cutoff_day + 1)
    is_a = tl.load(is_a_ptr + offs, mask=lane_mask, other=0) != 0
    is_n = tl.load(is_n_ptr + offs, mask=lane_mask, other=0) != 0
    is_r = tl.load(is_r_ptr + offs, mask=lane_mask, other=0) != 0
    is_f = tl.load(is_f_ptr + offs, mask=lane_mask, other=0) != 0
    is_o = tl.load(is_o_ptr + offs, mask=lane_mask, other=0) != 0

    ret_code = tl.full((BLOCK_SIZE,), -32, tl.int32)
    ret_code = tl.where(is_a, 0, ret_code)
    ret_code = tl.where(is_n, 2, ret_code)
    ret_code = tl.where(is_r, 4, ret_code)

    stat_code = tl.full((BLOCK_SIZE,), -32, tl.int32)
    stat_code = tl.where(is_f, 0, stat_code)
    stat_code = tl.where(is_o, 1, stat_code)

    bucket = ret_code + stat_code
    keep_base = lane_mask & (shipday <= cutoff_day) & (bucket >= 0) & (bucket < 6)

    zero = tl.full((BLOCK_SIZE,), 0.0, tl.float64)
    one = tl.full((BLOCK_SIZE,), 1.0, tl.float64)

    qty = tl.load(qty_ptr + offs, mask=keep_base, other=0.0)
    price = tl.load(price_ptr + offs, mask=keep_base, other=0.0)
    disc = tl.load(discount_ptr + offs, mask=keep_base, other=0.0)
    tax = tl.load(tax_ptr + offs, mask=keep_base, other=0.0)

    disc_price = price * (one - disc)
    charge = disc_price * (one + tax)

    for b in tl.static_range(0, 6):
        g = keep_base & (bucket == b)

        sum_qty = tl.sum(tl.where(g, qty, zero))
        sum_base = tl.sum(tl.where(g, price, zero))
        sum_disc_price = tl.sum(tl.where(g, disc_price, zero))
        sum_charge = tl.sum(tl.where(g, charge, zero))
        sum_disc = tl.sum(tl.where(g, disc, zero))
        cnt = tl.sum(tl.where(g, 1, 0)).to(tl.int64)

        tl.atomic_add(sum_out_ptr + b, sum_qty)
        tl.atomic_add(sum_out_ptr + 6 + b, sum_base)
        tl.atomic_add(sum_out_ptr + 12 + b, sum_disc_price)
        tl.atomic_add(sum_out_ptr + 18 + b, sum_charge)
        tl.atomic_add(sum_out_ptr + 24 + b, sum_disc)
        tl.atomic_add(count_out_ptr + b, cnt)
'''


_KERNEL_MODULE: ModuleType | None = None


def _load_kernels() -> ModuleType:
    """Write Triton kernels to a real temporary Python file and import them for JIT compilation."""
    tmpdir = tempfile.mkdtemp(prefix="q1_triton_")
    path = os.path.join(tmpdir, "_q1_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)

    spec = importlib.util.spec_from_file_location("_q1_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to create import spec for Triton Q1 kernels")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _get_kernels() -> ModuleType:
    """Lazy-load the on-disk Triton module on each dask worker; only compiled kernels are cached."""
    global _KERNEL_MODULE
    if _KERNEL_MODULE is None:
        _KERNEL_MODULE = _load_kernels()
    return _KERNEL_MODULE


def _launch_q1_kernel(
    l_shipday: torch.Tensor,
    is_return_a: torch.Tensor,
    is_return_n: torch.Tensor,
    is_return_r: torch.Tensor,
    is_status_f: torch.Tensor,
    is_status_o: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_tax: torch.Tensor,
    cutoff_day: int,
    block_size: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    GPU tensor layer: launch one fused Triton scan over a partition/chunk.

    The kernel loads date and precomputed one-byte string predicates, filters rows, computes the
    three projected expressions in registers, and atomically accumulates the six fixed Q1 groups.
    This replaces multiple Torch boolean masks, gathers, and reductions with one coalesced pass.
    """
    n_elements = int(l_quantity.numel())
    device = l_quantity.device

    sum_out = torch.zeros(30, dtype=torch.float64, device=device)
    count_out = torch.zeros(6, dtype=torch.int64, device=device)

    if n_elements == 0:
        return (
            sum_out[0:6],
            sum_out[6:12],
            sum_out[12:18],
            sum_out[18:24],
            sum_out[24:30],
            count_out,
        )

    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _get_kernels()._q1_kernel[grid](
        l_shipday,
        is_return_a,
        is_return_n,
        is_return_r,
        is_status_f,
        is_status_o,
        l_quantity,
        l_extendedprice,
        l_discount,
        l_tax,
        sum_out,
        count_out,
        int(cutoff_day),
        n_elements,
        BLOCK_SIZE=block_size,
        num_warps=8,
        num_stages=4,
    )

    return (
        sum_out[0:6],
        sum_out[6:12],
        sum_out[12:18],
        sum_out[18:24],
        sum_out[24:30],
        count_out,
    )


def _query_core_main(
    l_shipday: torch.Tensor,
    is_return_a: torch.Tensor,
    is_return_n: torch.Tensor,
    is_return_r: torch.Tensor,
    is_status_f: torch.Tensor,
    is_status_o: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_tax: torch.Tensor,
    cutoff_day: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Pure GPU tensor core for Q1.

    This function contains no cuDF/dask work. It delegates the memory-bound filter/project/group
    aggregation to the fused Triton kernel, reducing HBM traffic and temporary tensors versus the
    eager Torch reference.
    """
    return _launch_q1_kernel(
        l_shipday,
        is_return_a,
        is_return_n,
        is_return_r,
        is_status_f,
        is_status_o,
        l_quantity,
        l_extendedprice,
        l_discount,
        l_tax,
        cutoff_day,
    )


def _partial_frame_from_tensors(
    sum_qty: torch.Tensor,
    sum_base_price: torch.Tensor,
    sum_disc_price: torch.Tensor,
    sum_charge: torch.Tensor,
    sum_disc: torch.Tensor,
    count_order: torch.Tensor,
) -> cudf.DataFrame:
    """Create the six-row partition partial cuDF frame after synchronizing tiny GPU outputs."""
    return cudf.DataFrame(
        {
            "l_returnflag": cudf.Series(["A", "A", "N", "N", "R", "R"], dtype="object"),
            "l_linestatus": cudf.Series(["F", "O", "F", "O", "F", "O"], dtype="object"),
            "sum_qty_part": cudf.Series(sum_qty.detach().cpu().numpy(), dtype="float64"),
            "sum_base_price_part": cudf.Series(sum_base_price.detach().cpu().numpy(), dtype="float64"),
            "sum_disc_price_part": cudf.Series(sum_disc_price.detach().cpu().numpy(), dtype="float64"),
            "sum_charge_part": cudf.Series(sum_charge.detach().cpu().numpy(), dtype="float64"),
            "sum_disc_part": cudf.Series(sum_disc.detach().cpu().numpy(), dtype="float64"),
            "count_order_part": cudf.Series(count_order.detach().cpu().numpy(), dtype="int64"),
        }
    )


def _process_partition(
    df_part: cudf.DataFrame,
    cutoff_day: int,
    chunk_rows: int,
) -> cudf.DataFrame:
    """
    Partition cuDF layer.

    dask-cuDF sends one materialized lineitem partition here. cuDF performs only column extraction,
    datetime normalization to epoch days, and single-character string comparisons into compact bool
    vectors. The bulk numeric scan and all fixed-bucket aggregation run in the Triton tensor core.
    The function returns only six partial rows, so dask shuffles/reduces a tiny result.
    """
    n_rows = int(df_part.shape[0])
    if n_rows == 0:
        zf = torch.zeros(6, dtype=torch.float64)
        zi = torch.zeros(6, dtype=torch.int64)
        return _partial_frame_from_tensors(zf, zf, zf, zf, zf, zi)

    with torch.no_grad():
        l_shipday = (df_part["l_shipdate"].astype("int64") // 86400).astype("int32")

        sum_qty, sum_base_price, sum_disc_price, sum_charge, sum_disc, count_order = _query_core_main(
            torch.as_tensor(l_shipday.to_cupy(), dtype=torch.int32),
            torch.as_tensor((df_part["l_returnflag"] == "A").astype("int8").to_cupy(), dtype=torch.bool),
            torch.as_tensor((df_part["l_returnflag"] == "N").astype("int8").to_cupy(), dtype=torch.bool),
            torch.as_tensor((df_part["l_returnflag"] == "R").astype("int8").to_cupy(), dtype=torch.bool),
            torch.as_tensor((df_part["l_linestatus"] == "F").astype("int8").to_cupy(), dtype=torch.bool),
            torch.as_tensor((df_part["l_linestatus"] == "O").astype("int8").to_cupy(), dtype=torch.bool),
            torch.as_tensor(df_part["l_quantity"].to_cupy(), dtype=torch.float64),
            torch.as_tensor(df_part["l_extendedprice"].to_cupy(), dtype=torch.float64),
            torch.as_tensor(df_part["l_discount"].to_cupy(), dtype=torch.float64),
            torch.as_tensor(df_part["l_tax"].to_cupy(), dtype=torch.float64),
            cutoff_day,
        )

    return _partial_frame_from_tensors(
        sum_qty,
        sum_base_price,
        sum_disc_price,
        sum_charge,
        sum_disc,
        count_order,
    )


def _empty_output() -> cudf.DataFrame:
    """Return an empty Q1 result with the exact output schema."""
    return cudf.DataFrame(
        {
            "l_returnflag": cudf.Series([], dtype="object"),
            "l_linestatus": cudf.Series([], dtype="object"),
            "sum_qty": cudf.Series([], dtype="float64"),
            "sum_base_price": cudf.Series([], dtype="float64"),
            "sum_disc_price": cudf.Series([], dtype="float64"),
            "sum_charge": cudf.Series([], dtype="float64"),
            "avg_qty": cudf.Series([], dtype="float64"),
            "avg_price": cudf.Series([], dtype="float64"),
            "avg_disc": cudf.Series([], dtype="float64"),
            "count_order": cudf.Series([], dtype="int64"),
        }
    )


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    cutoff_date: str = "1998-09-02",
    chunk_rows: int = 1_048_576,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            l_returnflag,
            l_linestatus,
            sum(l_quantity) AS sum_qty,
            sum(l_extendedprice) AS sum_base_price,
            sum(l_extendedprice * (1 - l_discount)) AS sum_disc_price,
            sum(l_extendedprice * (1 - l_discount) * (1 + l_tax)) AS sum_charge,
            avg(l_quantity) AS avg_qty,
            avg(l_extendedprice) AS avg_price,
            avg(l_discount) AS avg_disc,
            count(*) AS count_order
        FROM lineitem
        WHERE l_shipdate <= CAST('1998-09-02' AS date)
        GROUP BY l_returnflag, l_linestatus
        ORDER BY l_returnflag, l_linestatus;

    Description:
        Full Triton rewrite of TPC-H Q1. The dask layer lazily prunes lineitem columns and maps
        each cuDF partition to a six-row partial aggregate. Inside each partition, cuDF only
        prepares epoch-day and compact bool predicate columns for the one-character string keys.
        The hot path is a single fused Triton kernel over GPU tensors: date filter, fixed six-bucket
        group classification, projected arithmetic, and FP64/int64 reductions happen in one pass.
        This is faster for the memory-bound scan because it avoids Torch's repeated boolean masks,
        gathers, and per-group reductions, and returns only tiny partials for the final cuDF reduce.

    Params:
        cutoff_date (str): inclusive upper bound for l_shipdate. Defaults to '1998-09-02'.
        chunk_rows (int): compatibility parameter from the reference API; partitions are processed
            by the fused Triton path without row-expanded aggregate intermediates.
    """
    cutoff_day = int(pd.to_datetime(cutoff_date).value // 86_400_000_000_000)

    df_lineitem = tables["lineitem"][
        [
            "l_returnflag",
            "l_linestatus",
            "l_quantity",
            "l_extendedprice",
            "l_discount",
            "l_tax",
            "l_shipdate",
        ]
    ]

    meta = cudf.DataFrame(
        {
            "l_returnflag": cudf.Series([], dtype="object"),
            "l_linestatus": cudf.Series([], dtype="object"),
            "sum_qty_part": cudf.Series([], dtype="float64"),
            "sum_base_price_part": cudf.Series([], dtype="float64"),
            "sum_disc_price_part": cudf.Series([], dtype="float64"),
            "sum_charge_part": cudf.Series([], dtype="float64"),
            "sum_disc_part": cudf.Series([], dtype="float64"),
            "count_order_part": cudf.Series([], dtype="int64"),
        }
    )

    partials = df_lineitem.map_partitions(
        _process_partition,
        cutoff_day,
        chunk_rows,
        meta=meta,
    )

    partials_host = partials.compute()

    if partials_host.shape[0] == 0:
        return _empty_output()

    totals = (
        partials_host.groupby(["l_returnflag", "l_linestatus"], sort=False)[
            [
                "sum_qty_part",
                "sum_base_price_part",
                "sum_disc_price_part",
                "sum_charge_part",
                "sum_disc_part",
                "count_order_part",
            ]
        ]
        .sum()
        .reset_index()
    )

    totals = totals[totals["count_order_part"] > 0].reset_index(drop=True)
    if totals.shape[0] == 0:
        return _empty_output()

    out = cudf.DataFrame()
    out["l_returnflag"] = totals["l_returnflag"]
    out["l_linestatus"] = totals["l_linestatus"]
    out["sum_qty"] = totals["sum_qty_part"]
    out["sum_base_price"] = totals["sum_base_price_part"]
    out["sum_disc_price"] = totals["sum_disc_price_part"]
    out["sum_charge"] = totals["sum_charge_part"]
    out["avg_qty"] = totals["sum_qty_part"] / totals["count_order_part"]
    out["avg_price"] = totals["sum_base_price_part"] / totals["count_order_part"]
    out["avg_disc"] = totals["sum_disc_part"] / totals["count_order_part"]
    out["count_order"] = totals["count_order_part"].astype("int64")

    return out.sort_values(["l_returnflag", "l_linestatus"]).reset_index(drop=True)
