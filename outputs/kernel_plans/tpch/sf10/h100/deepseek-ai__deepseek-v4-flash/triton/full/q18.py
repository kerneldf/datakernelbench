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

@triton.jit
def _aggregate_kernel(
    l_orderkey_ptr, l_quantity_ptr,
    unique_keys_ptr, unique_sums_ptr,
    n_elements, n_unique,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    key = tl.load(l_orderkey_ptr + offs, mask=mask, other=-1)
    qty = tl.load(l_quantity_ptr + offs, mask=mask, other=0.0)
    
    lo = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
    hi = tl.full([BLOCK_SIZE], n_unique, dtype=tl.int32)
    
    for _ in range(32):
        mid = (lo + hi) // 2
        mid_key = tl.load(unique_keys_ptr + mid, mask=mask, other=-1)
        lo = tl.where(mid_key <= key, mid, lo)
        hi = tl.where(mid_key <= key, hi, mid)
    
    idx = lo
    valid = mask & (key >= 0)
    idx = tl.where(valid, idx, 0)
    
    tl.atomic_add(unique_sums_ptr + idx, tl.where(valid, qty, 0.0))


@triton.jit
def _filter_kernel(
    unique_keys_ptr, unique_sums_ptr,
    qty_threshold_ptr, out_keys_ptr, out_sums_ptr, out_count_ptr,
    n_unique,
    BLOCK_SIZE: tl.constexpr,
):
    qty_threshold = tl.load(qty_threshold_ptr)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_unique
    
    key = tl.load(unique_keys_ptr + offs, mask=mask, other=0)
    total_qty = tl.load(unique_sums_ptr + offs, mask=mask, other=0.0)
    
    keep = mask & (total_qty > qty_threshold)
    
    # Compute prefix sum of keep within block (exclusive) using cumsum
    keep_int = keep.to(tl.int64)
    inclusive_sum = tl.cumsum(keep_int, axis=0)
    local_pos = inclusive_sum - keep_int
    
    # Total kept in this block
    block_keep = tl.sum(keep_int)
    
    # Atomic reserve space - use first valid lane via argmin trick
    # Since block_keep > 0, there is at least one kept lane
    # Use tl.where and min to find first kept lane
    lane_id = tl.arange(0, BLOCK_SIZE)
    first_idx = tl.min(tl.where(keep, lane_id, BLOCK_SIZE), axis=0)
    
    # All lanes need the base offset - only lane first_idx does the atomic
    # In Triton, we can use a helper variable with tl.atomic_add and broadcast
    # The safest approach: have the first kept lane do atomic_add, others get it from a temporary
    base = tl.full([BLOCK_SIZE], 0, dtype=tl.int64)
    if first_idx >= 0 and block_keep > 0:
        # All lanes compute, but only first_idx's atomic_add affects global memory
        base_val = tl.atomic_add(out_count_ptr, block_keep)
        base = tl.full([BLOCK_SIZE], base_val, dtype=tl.int64)
    
    write_mask = keep
    global_pos = local_pos + base
    tl.store(out_keys_ptr + global_pos, key, mask=write_mask)
    tl.store(out_sums_ptr + global_pos, total_qty, mask=write_mask)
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


def _launch_aggregate(
    l_orderkey: torch.Tensor,
    l_quantity: torch.Tensor,
    unique_keys: torch.Tensor,
) -> torch.Tensor:
    n = l_orderkey.numel()
    n_unique = unique_keys.numel()
    sums = torch.zeros(n_unique, dtype=torch.float64, device=l_orderkey.device)
    
    BLOCK_SIZE = 4096
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._aggregate_kernel[grid](
        l_orderkey, l_quantity,
        unique_keys, sums,
        n, n_unique,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return sums


def _launch_filter(
    unique_keys: torch.Tensor,
    sums: torch.Tensor,
    threshold: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    n_unique = unique_keys.numel()
    out_keys = torch.zeros(n_unique, dtype=torch.int64, device=unique_keys.device)
    out_sums = torch.zeros(n_unique, dtype=torch.float64, device=unique_keys.device)
    out_count = torch.zeros(1, dtype=torch.int64, device=unique_keys.device)
    
    thresh_t = torch.tensor([threshold], dtype=torch.float64, device=unique_keys.device)
    
    BLOCK_SIZE = 4096
    n_blocks = triton.cdiv(n_unique, BLOCK_SIZE)
    _K._filter_kernel[(n_blocks,)](
        unique_keys, sums,
        thresh_t, out_keys, out_sums, out_count,
        n_unique,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    
    count = out_count.item()
    return out_keys[:count].clone(), out_sums[:count].clone()


def _query_core(
    l_orderkey: torch.Tensor,
    l_quantity: torch.Tensor,
    qty_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    unique_keys = torch.unique(l_orderkey)
    sums = _launch_aggregate(l_orderkey, l_quantity, unique_keys)
    big_keys, big_sums = _launch_filter(unique_keys, sums, qty_threshold)
    return big_keys, big_sums, unique_keys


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
      LIMIT 100
    
    Description: TPC-H Q18 using Triton kernels for lineitem aggregation and filtering.
    
    Params:
      qty_threshold: HAVING sum(l_quantity) > threshold
      limit: number of rows to return
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    l_orderkey_t = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64).contiguous()

    big_keys_t, big_sums_t, _ = _query_core(
        l_orderkey_t, l_quantity_t, float(qty_threshold)
    )

    df_big = cudf.DataFrame({
        "o_orderkey": cudf.Series(big_keys_t),
        "sum_qty": cudf.Series(big_sums_t),
    })

    orders_filtered = df_orders.merge(
        df_big, left_on="o_orderkey", right_on="o_orderkey", how="inner"
    )
    joined = orders_filtered.merge(
        df_customer[["c_custkey", "c_name"]],
        left_on="o_custkey", right_on="c_custkey", how="inner"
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
