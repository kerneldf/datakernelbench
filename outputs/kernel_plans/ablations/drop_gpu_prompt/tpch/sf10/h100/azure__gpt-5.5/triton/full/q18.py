import os
import tempfile
import importlib.util
import linecache
import types
from typing import Any

import cudf
import torch
import triton


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _zero_f64_kernel(
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    z = tl.zeros((BLOCK_SIZE,), dtype=tl.float64)
    tl.store(out_ptr + offs, z, mask=mask)


@triton.jit
def _q18_dense_atomic_sum_kernel(
    l_orderkey_ptr,
    l_quantity_ptr,
    dense_sum_ptr,
    n_lineitems,
    dense_size,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_lineitems

    key = tl.load(l_orderkey_ptr + offs, mask=mask, other=0)
    qty = tl.load(l_quantity_ptr + offs, mask=mask, other=0.0)

    valid = mask & (key >= 0) & (key < dense_size)
    tl.atomic_add(dense_sum_ptr + key, qty, sem="relaxed", mask=valid)


@triton.jit
def _q18_gather_order_sums_kernel(
    o_orderkey_ptr,
    dense_sum_ptr,
    out_sum_ptr,
    keep_ptr,
    threshold_ptr,
    n_orders,
    dense_size,
    BLOCK_SIZE: tl.constexpr,
):
    threshold = tl.load(threshold_ptr)

    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_orders

    key = tl.load(o_orderkey_ptr + offs, mask=mask, other=0)
    valid_key = mask & (key >= 0) & (key < dense_size)
    summed_qty = tl.load(dense_sum_ptr + key, mask=valid_key, other=0.0)

    keep = mask & (summed_qty > threshold)
    tl.store(out_sum_ptr + offs, summed_qty, mask=mask)
    tl.store(keep_ptr + offs, keep, mask=mask)
'''


def _load_kernels() -> types.ModuleType:
    """
    Writes Triton kernels to a real temporary Python file and imports them.

    Triton JIT compilation runs from that on-disk module, while this host module
    keeps cuDF table orchestration and PyTorch tensor wrapping outside the JIT
    source. This avoids validator/import issues with in-memory @triton.jit code.
    """
    tmpdir = tempfile.mkdtemp(prefix="q18_triton_")
    path = os.path.join(tmpdir, "_q18_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)

    spec = importlib.util.spec_from_file_location("_q18_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("failed to create import spec for Triton kernel module")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _empty_result(df_customer: cudf.DataFrame, df_orders: cudf.DataFrame) -> cudf.DataFrame:
    """
    Builds an empty cuDF result with the exact SQL output column names/order.

    This path runs in cuDF only and is used for degenerate empty inputs.
    """
    return cudf.DataFrame(
        {
            "c_name": df_customer["c_name"].head(0).reset_index(drop=True),
            "c_custkey": df_customer["c_custkey"].head(0).reset_index(drop=True),
            "o_orderkey": df_orders["o_orderkey"].head(0).reset_index(drop=True),
            "o_orderdate": df_orders["o_orderdate"].head(0).reset_index(drop=True),
            "o_totalprice": df_orders["o_totalprice"].head(0).reset_index(drop=True),
            "sum(l_quantity)": cudf.Series([], dtype="float64"),
        }
    )


def _launch_q18_quantity_sums(
    l_orderkey: torch.Tensor,
    l_quantity: torch.Tensor,
    o_orderkey: torch.Tensor,
    qty_threshold: float,
    dense_size: int,
    atomic_block_size: int,
    gather_block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Runs the GPU hot path in Triton.

    Triton first zeros a dense order-key accumulator, then performs one fused
    lineitem scan that atomically adds l_quantity into dense_sum[l_orderkey].
    A second Triton scan gathers each order's precomputed sum and emits a bool
    keep mask for the HAVING predicate. This avoids torch.unique/scatter and the
    associated large sort/inverse temporary traffic from the reference plan.
    """
    n_lineitems = int(l_orderkey.numel())
    n_orders = int(o_orderkey.numel())

    dense_sum = torch.empty((dense_size,), dtype=torch.float64, device=l_quantity.device)
    order_sum = torch.empty((n_orders,), dtype=torch.float64, device=l_quantity.device)
    keep = torch.empty((n_orders,), dtype=torch.bool, device=l_quantity.device)

    if dense_size > 0:
        zero_grid = (triton.cdiv(dense_size, 1024),)
        _K._zero_f64_kernel[zero_grid](
            dense_sum,
            dense_size,
            BLOCK_SIZE=1024,
        )

    if n_lineitems > 0:
        atomic_grid = (triton.cdiv(n_lineitems, atomic_block_size),)
        _K._q18_dense_atomic_sum_kernel[atomic_grid](
            l_orderkey,
            l_quantity,
            dense_sum,
            n_lineitems,
            dense_size,
            BLOCK_SIZE=atomic_block_size,
        )

    threshold = torch.tensor([qty_threshold], dtype=torch.float64, device=l_quantity.device)

    if n_orders > 0:
        gather_grid = (triton.cdiv(n_orders, gather_block_size),)
        _K._q18_gather_order_sums_kernel[gather_grid](
            o_orderkey,
            dense_sum,
            order_sum,
            keep,
            threshold,
            n_orders,
            dense_size,
            BLOCK_SIZE=gather_block_size,
        )

    return order_sum, keep


def run_query(
    tables: dict[str, cudf.DataFrame],
    qty_threshold: float = 300.0,
    limit: int = 100,
    atomic_block_size: int = 256,
    gather_block_size: int = 1024,
) -> cudf.DataFrame:
    """
    SQL:
      SELECT c_name, c_custkey, o_orderkey, o_orderdate, o_totalprice, sum(l_quantity)
      FROM customer, orders, lineitem
      WHERE o_orderkey IN (
          SELECT l_orderkey
          FROM lineitem
          GROUP BY l_orderkey
          HAVING sum(l_quantity) > 300)
        AND c_custkey = o_custkey
        AND o_orderkey = l_orderkey
      GROUP BY c_name, c_custkey, o_orderkey, o_orderdate, o_totalprice
      ORDER BY o_totalprice DESC, o_orderdate
      LIMIT 100;

    Description:
      TPC-H Q18. The large lineitem aggregation hot path runs on the GPU in
      Triton: a dense order-key accumulator is initialized, lineitem is scanned
      once with atomic fp64 additions, and orders are scanned once to gather the
      sum(l_quantity) plus the HAVING mask. cuDF then handles the relational
      pieces that are better left to the dataframe engine: boolean filtering,
      customer join including strings, sorting, and final projection. This is
      faster than the reference Torch plan because it avoids torch.unique over
      ~60M order keys and avoids materializing inverse indices/scatter
      temporaries.

    Params:
      tables: dict containing cuDF DataFrames "customer", "orders", "lineitem".
      qty_threshold: HAVING threshold for sum(l_quantity).
      limit: number of rows returned after ORDER BY.
      atomic_block_size: Triton block size for the lineitem atomic aggregation.
      gather_block_size: Triton block size for the orders gather/filter scan.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    if len(df_customer) == 0 or len(df_orders) == 0 or len(df_lineitem) == 0:
        return _empty_result(df_customer, df_orders).head(limit)

    max_order_key = int(df_orders["o_orderkey"].max())
    max_line_key = int(df_lineitem["l_orderkey"].max())
    dense_size = max(max_order_key, max_line_key) + 1

    l_orderkey_t = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    o_orderkey_t = torch.as_tensor(df_orders["o_orderkey"].to_cupy(), dtype=torch.int64)

    order_sums_t, keep_t = _launch_q18_quantity_sums(
        l_orderkey=l_orderkey_t,
        l_quantity=l_quantity_t,
        o_orderkey=o_orderkey_t,
        qty_threshold=float(qty_threshold),
        dense_size=int(dense_size),
        atomic_block_size=int(atomic_block_size),
        gather_block_size=int(gather_block_size),
    )

    torch.cuda.current_stream(device=order_sums_t.device).synchronize()

    orders_work = df_orders[
        ["o_orderkey", "o_custkey", "o_orderdate", "o_totalprice"]
    ].reset_index(drop=True)
    orders_work["sum_qty"] = cudf.Series(order_sums_t)

    orders_filtered = orders_work[cudf.Series(keep_t)]

    joined = orders_filtered.merge(
        df_customer[["c_custkey", "c_name"]],
        left_on="o_custkey",
        right_on="c_custkey",
        how="inner",
    )

    joined = joined.sort_values(
        by=["o_totalprice", "o_orderdate"],
        ascending=[False, True],
    ).head(limit)

    result = cudf.DataFrame(
        {
            "c_name": joined["c_name"].reset_index(drop=True),
            "c_custkey": joined["c_custkey"].reset_index(drop=True),
            "o_orderkey": joined["o_orderkey"].reset_index(drop=True),
            "o_orderdate": joined["o_orderdate"].reset_index(drop=True),
            "o_totalprice": joined["o_totalprice"].reset_index(drop=True),
            "sum(l_quantity)": joined["sum_qty"].reset_index(drop=True),
        }
    )
    return result
