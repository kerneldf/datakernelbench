import gc
import os
import tempfile
import importlib.util
import linecache
from types import ModuleType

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
    l_shipday_ptr,
    is_return_a_ptr,
    is_return_n_ptr,
    is_return_r_ptr,
    is_status_f_ptr,
    is_status_o_ptr,
    l_quantity_ptr,
    l_extendedprice_ptr,
    l_discount_ptr,
    l_tax_ptr,
    cutoff_day,
    sum_qty_ptr,
    sum_base_price_ptr,
    sum_disc_price_ptr,
    sum_charge_ptr,
    sum_disc_ptr,
    count_order_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    shipday = tl.load(l_shipday_ptr + offs, mask=mask, other=2147483647)
    return_a = tl.load(is_return_a_ptr + offs, mask=mask, other=0)
    return_n = tl.load(is_return_n_ptr + offs, mask=mask, other=0)
    return_r = tl.load(is_return_r_ptr + offs, mask=mask, other=0)
    status_f = tl.load(is_status_f_ptr + offs, mask=mask, other=0)
    status_o = tl.load(is_status_o_ptr + offs, mask=mask, other=0)

    keep_date = mask & (shipday <= cutoff_day)
    keep_any = keep_date & (return_a | return_n | return_r) & (status_f | status_o)

    qty = tl.load(l_quantity_ptr + offs, mask=keep_any, other=0.0)
    base_price = tl.load(l_extendedprice_ptr + offs, mask=keep_any, other=0.0)
    discount = tl.load(l_discount_ptr + offs, mask=keep_any, other=0.0)
    tax = tl.load(l_tax_ptr + offs, mask=keep_any, other=0.0)

    disc_price = base_price * (1.0 - discount)
    charge = disc_price * (1.0 + tax)

    for bucket in tl.static_range(0, 6):
        if bucket == 0:
            group_mask = keep_date & return_a & status_f
        elif bucket == 1:
            group_mask = keep_date & return_a & status_o
        elif bucket == 2:
            group_mask = keep_date & return_n & status_f
        elif bucket == 3:
            group_mask = keep_date & return_n & status_o
        elif bucket == 4:
            group_mask = keep_date & return_r & status_f
        else:
            group_mask = keep_date & return_r & status_o

        sum_qty_val = tl.sum(tl.where(group_mask, qty, 0.0))
        sum_base_price_val = tl.sum(tl.where(group_mask, base_price, 0.0))
        sum_disc_price_val = tl.sum(tl.where(group_mask, disc_price, 0.0))
        sum_charge_val = tl.sum(tl.where(group_mask, charge, 0.0))
        sum_disc_val = tl.sum(tl.where(group_mask, discount, 0.0))
        count_val = tl.sum(tl.where(group_mask, 1, 0)).to(tl.int64)

        tl.atomic_add(sum_qty_ptr + bucket, sum_qty_val, sem="relaxed")
        tl.atomic_add(sum_base_price_ptr + bucket, sum_base_price_val, sem="relaxed")
        tl.atomic_add(sum_disc_price_ptr + bucket, sum_disc_price_val, sem="relaxed")
        tl.atomic_add(sum_charge_ptr + bucket, sum_charge_val, sem="relaxed")
        tl.atomic_add(sum_disc_ptr + bucket, sum_disc_val, sem="relaxed")
        tl.atomic_add(count_order_ptr + bucket, count_val, sem="relaxed")
'''


_KERNEL_MODULE: ModuleType | None = None


def _load_kernels() -> ModuleType:
    """Write Triton JIT source to a real temporary Python file and import it on demand."""
    tmpdir = tempfile.mkdtemp(prefix="q1_triton_")
    path = os.path.join(tmpdir, "_q1_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q1_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to create Triton kernel module spec")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _get_kernels() -> ModuleType:
    """Lazily load the on-disk Triton kernel module; only compiled-kernel state is cached."""
    global _KERNEL_MODULE
    if _KERNEL_MODULE is None:
        _KERNEL_MODULE = _load_kernels()
    return _KERNEL_MODULE


def _launch_q1(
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
    block_size: int = 1024,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """
    GPU tensor launcher for the fused Triton partition-core scan.

    Runs entirely on GPU tensors. It performs the date filter, six fixed
    returnflag/linestatus bucket tests, projected price expressions, and all
    per-bucket reductions in one Triton pass over the input columns. This avoids
    the reference hot path's repeated Torch boolean masking, row-compacting
    temporaries, and six separate aggregate scans.
    """
    n_elements = int(l_quantity.numel())
    device = l_quantity.device

    sum_qty = torch.zeros(6, dtype=torch.float64, device=device)
    sum_base_price = torch.zeros(6, dtype=torch.float64, device=device)
    sum_disc_price = torch.zeros(6, dtype=torch.float64, device=device)
    sum_charge = torch.zeros(6, dtype=torch.float64, device=device)
    sum_disc = torch.zeros(6, dtype=torch.float64, device=device)
    count_order = torch.zeros(6, dtype=torch.int64, device=device)

    if n_elements == 0:
        return sum_qty, sum_base_price, sum_disc_price, sum_charge, sum_disc, count_order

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
        cutoff_day,
        sum_qty,
        sum_base_price,
        sum_disc_price,
        sum_charge,
        sum_disc,
        count_order,
        n_elements,
        BLOCK_SIZE=block_size,
        num_warps=8,
    )

    return sum_qty, sum_base_price, sum_disc_price, sum_charge, sum_disc, count_order


def _query_core(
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
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """
    Tensor-level TPC-H Q1 hot path.

    Inputs are 1D GPU tensors prepared by the cuDF partition wrapper. The work
    runs in one fused Triton kernel: filter by shipdate, map rows into the six
    fixed groups, compute discounted price/charge in registers, and atomically
    accumulate six small aggregate vectors. This is faster for the memory-bound
    scan than constructing multiple Torch masks and compacted temporary tensors.
    """
    return _launch_q1(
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


def _process_partition(
    df_part: cudf.DataFrame,
    cutoff_day: int,
    chunk_rows: int,
) -> cudf.DataFrame:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    total_sum_qty: torch.Tensor | None = None
    total_sum_base_price: torch.Tensor | None = None
    total_sum_disc_price: torch.Tensor | None = None
    total_sum_charge: torch.Tensor | None = None
    total_sum_disc: torch.Tensor | None = None
    total_count_order: torch.Tensor | None = None

    n_rows = int(df_part.shape[0])

    with torch.no_grad():
        for start in range(0, n_rows, chunk_rows):
            stop = min(start + chunk_rows, n_rows)
            df_chunk = df_part.iloc[start:stop]

            l_shipday = (df_chunk["l_shipdate"].astype("int64") // 86400).astype("int32")

            (
                sum_qty_t,
                sum_base_price_t,
                sum_disc_price_t,
                sum_charge_t,
                sum_disc_t,
                count_order_t,
            ) = _query_core(
                torch.as_tensor(l_shipday.to_cupy(), dtype=torch.int32),
                torch.as_tensor(
                    (df_chunk["l_returnflag"] == "A").astype("int8").to_cupy(),
                    dtype=torch.bool,
                ),
                torch.as_tensor(
                    (df_chunk["l_returnflag"] == "N").astype("int8").to_cupy(),
                    dtype=torch.bool,
                ),
                torch.as_tensor(
                    (df_chunk["l_returnflag"] == "R").astype("int8").to_cupy(),
                    dtype=torch.bool,
                ),
                torch.as_tensor(
                    (df_chunk["l_linestatus"] == "F").astype("int8").to_cupy(),
                    dtype=torch.bool,
                ),
                torch.as_tensor(
                    (df_chunk["l_linestatus"] == "O").astype("int8").to_cupy(),
                    dtype=torch.bool,
                ),
                torch.as_tensor(df_chunk["l_quantity"].to_cupy(), dtype=torch.float64),
                torch.as_tensor(df_chunk["l_extendedprice"].to_cupy(), dtype=torch.float64),
                torch.as_tensor(df_chunk["l_discount"].to_cupy(), dtype=torch.float64),
                torch.as_tensor(df_chunk["l_tax"].to_cupy(), dtype=torch.float64),
                cutoff_day,
            )

            if total_sum_qty is None:
                total_sum_qty = sum_qty_t
                total_sum_base_price = sum_base_price_t
                total_sum_disc_price = sum_disc_price_t
                total_sum_charge = sum_charge_t
                total_sum_disc = sum_disc_t
                total_count_order = count_order_t
            else:
                total_sum_qty += sum_qty_t
                total_sum_base_price += sum_base_price_t
                total_sum_disc_price += sum_disc_price_t
                total_sum_charge += sum_charge_t
                total_sum_disc += sum_disc_t
                total_count_order += count_order_t

            del (
                df_chunk,
                l_shipday,
                sum_qty_t,
                sum_base_price_t,
                sum_disc_price_t,
                sum_charge_t,
                sum_disc_t,
                count_order_t,
            )

    if total_sum_qty is None:
        total_sum_qty = torch.zeros(6, dtype=torch.float64)
        total_sum_base_price = torch.zeros(6, dtype=torch.float64)
        total_sum_disc_price = torch.zeros(6, dtype=torch.float64)
        total_sum_charge = torch.zeros(6, dtype=torch.float64)
        total_sum_disc = torch.zeros(6, dtype=torch.float64)
        total_count_order = torch.zeros(6, dtype=torch.int64)

    sum_qty_host = total_sum_qty.detach().cpu().numpy()
    sum_base_price_host = total_sum_base_price.detach().cpu().numpy()
    sum_disc_price_host = total_sum_disc_price.detach().cpu().numpy()
    sum_charge_host = total_sum_charge.detach().cpu().numpy()
    sum_disc_host = total_sum_disc.detach().cpu().numpy()
    count_order_host = total_count_order.detach().cpu().numpy()

    del (
        total_sum_qty,
        total_sum_base_price,
        total_sum_disc_price,
        total_sum_charge,
        total_sum_disc,
        total_count_order,
    )

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    return cudf.DataFrame(
        {
            "l_returnflag": cudf.Series(["A", "A", "N", "N", "R", "R"], dtype="object"),
            "l_linestatus": cudf.Series(["F", "O", "F", "O", "F", "O"], dtype="object"),
            "sum_qty_part": cudf.Series(sum_qty_host, dtype="float64"),
            "sum_base_price_part": cudf.Series(sum_base_price_host, dtype="float64"),
            "sum_disc_price_part": cudf.Series(sum_disc_price_host, dtype="float64"),
            "sum_charge_part": cudf.Series(sum_charge_host, dtype="float64"),
            "sum_disc_part": cudf.Series(sum_disc_host, dtype="float64"),
            "count_order_part": cudf.Series(count_order_host, dtype="int64"),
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
        Memory-bounded Torch plan for TPC-H Q1. The dask layer only prunes required columns;
        the date predicate and six fixed returnflag/linestatus aggregate buckets are evaluated
        in Torch inside each partition. Each cuDF partition is processed in row chunks to avoid
        constructing full-partition Torch tensors or row-expanded intermediate aggregate columns.
        Each partition returns only six partial rows, which are materialized and reduced as a
        small cuDF result.

    Params:
        cutoff_date (str): inclusive upper bound for l_shipdate. Defaults to '1998-09-02'.
        chunk_rows (int): maximum rows converted to Torch at once per partition.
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

    totals = (
        partials_host.groupby(["l_returnflag", "l_linestatus"], sort=False)
        [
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
