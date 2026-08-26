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
def _groupsum_kernel(
    orderkey_ptr, quantity_ptr, sums_ptr, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Per-row scatter-add of l_quantity into sums[l_orderkey - 1].
    Orderkeys in TPC-H are 1..N (sparse but bounded), so we use a dense
    array sized to max(orderkey) and atomic-add. This is one fused pass.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    ok = tl.load(orderkey_ptr + offs, mask=mask, other=0)
    qty = tl.load(quantity_ptr + offs, mask=mask, other=0.0)
    # subtract 1 (orderkeys are 1-indexed) -> bucket index
    idx = ok - 1
    tl.atomic_add(sums_ptr + idx, qty, mask=mask)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_orders"],
)
@triton.jit
def _filter_big_kernel(
    sums_ptr, orderkeys_ptr, big_keys_ptr, big_sums_ptr, counter_ptr,
    threshold, n_orders,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Scan dense sums[]; for orders whose sum > threshold, append (key, sum)
    to output arrays via a single global counter atomic.
    orderkeys_ptr[i] = i + 1 conceptually (1-indexed).
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_orders
    s = tl.load(sums_ptr + offs, mask=mask, other=0.0)
    keep = mask & (s > threshold)
    # We emit (orderkey = offs + 1, sum)
    # Use atomic_add per lane only if keep; otherwise lanes do nothing.
    # Triton: use tl.atomic_add on counter to reserve one slot per lane.
    n_keep = tl.sum(keep.to(tl.int32), axis=0)
    # Each kept lane needs its own slot; we do per-lane atomic for simplicity.
    # Use a scalar atomic per kept lane -> serialized within block but across blocks parallel.
    # Implement by lane-prefix using tl.cumsum.
    keep_i = keep.to(tl.int32)
    prefix = tl.cumsum(keep_i, axis=0) - keep_i  # exclusive prefix
    # Reserve block-wide slot
    base = tl.atomic_add(counter_ptr, n_keep)
    pos = base + prefix
    key_val = offs.to(tl.int64) + 1
    tl.store(big_keys_ptr + pos, key_val, mask=keep)
    tl.store(big_sums_ptr + pos, s, mask=keep)
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q18_triton_")
    path = os.path.join(tmpdir, "_q18_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q18_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()


def _compute_big_orders(
    l_orderkey: torch.Tensor,
    l_quantity: torch.Tensor,
    max_orderkey: int,
    qty_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Two-pass fused Triton:
      pass 1: dense scatter-add quantity into sums[max_orderkey]
      pass 2: filter sums > threshold, gather (key, sum) into output arrays
    Avoids torch.unique / scatter_add over a permuted index space.
    """
    device = l_orderkey.device
    n = l_orderkey.numel()

    # Dense sums array: index = orderkey - 1
    sums = torch.zeros(max_orderkey, dtype=torch.float64, device=device)

    grid1 = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._groupsum_kernel[grid1](l_orderkey, l_quantity, sums, n)

    # Allocate worst-case output and a counter
    # Upper bound: any order with sum > threshold; in practice << max_orderkey.
    # Allocate max_orderkey-sized buffers (still cheaper than torch.unique).
    big_keys = torch.empty(max_orderkey, dtype=torch.int64, device=device)
    big_sums = torch.empty(max_orderkey, dtype=torch.float64, device=device)
    counter = torch.zeros(1, dtype=torch.int32, device=device)

    grid2 = lambda meta: (triton.cdiv(max_orderkey, meta["BLOCK_SIZE"]),)
    _K._filter_big_kernel[grid2](
        sums, sums, big_keys, big_sums, counter,
        float(qty_threshold), max_orderkey,
    )

    n_big = int(counter.item())
    return big_keys[:n_big].contiguous(), big_sums[:n_big].contiguous()


def run_query(
    tables: dict[str, cudf.DataFrame],
    qty_threshold: float = 300.0,
    limit: int = 100,
) -> cudf.DataFrame:
    """
    SQL:
      SELECT c_name, c_custkey, o_orderkey, o_orderdate, o_totalprice, sum(l_quantity)
      FROM customer, orders, lineitem
      WHERE o_orderkey IN (
          SELECT l_orderkey FROM lineitem GROUP BY l_orderkey HAVING sum(l_quantity) > 300)
        AND c_custkey = o_custkey
        AND o_orderkey = l_orderkey
      GROUP BY c_name, c_custkey, o_orderkey, o_orderdate, o_totalprice
      ORDER BY o_totalprice DESC, o_orderdate
      LIMIT 100;

    Description:
      TPC-H Q18. Hot path is the per-orderkey sum on lineitem (60M rows).
      Triton fused path: a dense scatter-add into sums[max_orderkey]
      (avoids torch.unique / inverse mapping), then a fused filter+compact
      kernel emits (orderkey, sum) for orders > threshold via a single
      cumulative-prefix atomic.
      Joins (orders ⋈ big, ⋈ customer) and final sort/limit run in cuDF
      since they are string- and key-merge-bound.

    Params:
      qty_threshold (float): HAVING sum(l_quantity) > threshold.
      limit (int): number of rows to return.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    # Tensorize lineitem hot columns
    l_orderkey_t = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)

    # Bound for dense buckets: max orderkey across orders & lineitem.
    # In TPC-H, o_orderkey is sparse 1..4N but bounded; use orders' max.
    o_orderkey_t = torch.as_tensor(df_orders["o_orderkey"].to_cupy(), dtype=torch.int64)
    max_ok_orders = int(o_orderkey_t.max().item())
    max_ok_line = int(l_orderkey_t.max().item())
    max_orderkey = max(max_ok_orders, max_ok_line)

    big_keys_t, big_sums_t = _compute_big_orders(
        l_orderkey_t, l_quantity_t, max_orderkey, float(qty_threshold)
    )

    # Build cuDF frame of qualifying orderkeys + sums
    df_big = cudf.DataFrame({
        "o_orderkey": cudf.Series(big_keys_t),
        "sum_qty": cudf.Series(big_sums_t),
    })

    # Joins in cuDF
    orders_filtered = df_orders.merge(
        df_big, left_on="o_orderkey", right_on="o_orderkey", how="inner"
    )
    joined = orders_filtered.merge(
        df_customer[["c_custkey", "c_name"]],
        left_on="o_custkey", right_on="c_custkey", how="inner",
    )

    joined = joined.sort_values(
        by=["o_totalprice", "o_orderdate"], ascending=[False, True]
    ).head(limit)

    result = cudf.DataFrame({
        "c_name": joined["c_name"].reset_index(drop=True),
        "c_custkey": joined["c_custkey"].reset_index(drop=True),
        "o_orderkey": joined["o_orderkey"].reset_index(drop=True),
        "o_orderdate": joined["o_orderdate"].reset_index(drop=True),
        "o_totalprice": joined["o_totalprice"].reset_index(drop=True),
        "sum(l_quantity)": joined["sum_qty"].reset_index(drop=True),
    })
    return result
