import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import triton.language as tl
import cudf
import pandas as pd

_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [4096, 8192, 16384, 32768]
        for w in [16, 32]
        for s in [5, 6, 7]
    ],
    key=["n_elements"],
    reset_to_zero=["sum_ptr"],
)
@triton.jit
def _orderkey_sum_kernel(
    quantity_ptr,
    inverse_ptr,
    sum_ptr,
    n_elements,
    n_unique,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Computes per-orderkey sum of quantity using inverse indices.
    H100-optimized: large blocks (4K-32K), high warp count (16-32), deep pipeline (5-7 stages).
    Maximizes memory throughput on H100's 3.35 TB/s bandwidth.
    """
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = tl.arange(0, BLOCK_SIZE)
    mask = (block_start + offs) < n_elements
    
    # Coalesced loads
    group_idx = tl.load(inverse_ptr + block_start + offs, mask=mask, other=0)
    qty = tl.load(quantity_ptr + block_start + offs, mask=mask, other=0.0)
    
    # Atomic add - H100 has excellent atomic throughput
    tl.atomic_add(sum_ptr + group_idx, qty, mask=mask)


@triton.jit
def _filter_kernel(
    unique_keys_ptr,
    sums_ptr,
    out_keys_ptr,
    out_sums_ptr,
    out_count_ptr,
    n_unique,
    threshold,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Filters orderkeys where sum > threshold.
    Writes compact output using atomic counter for positioning.
    """
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = tl.arange(0, BLOCK_SIZE)
    mask = (block_start + offs) < n_unique
    
    sum_vals = tl.load(sums_ptr + block_start + offs, mask=mask, other=0.0)
    keep = (sum_vals > threshold) & mask
    
    # Count keeps
    keep_count = tl.sum(keep.to(tl.int32))
    
    if keep_count > 0:
        # Get output position atomically
        base_idx = tl.atomic_add(out_count_ptr, keep_count)
        
        # Write filtered results
        out_offs = base_idx - keep_count + tl.arange(0, BLOCK_SIZE)
        valid_out = (out_offs < n_unique) & keep
        
        tl.store(out_keys_ptr + out_offs,
                 tl.load(unique_keys_ptr + block_start + offs, mask=mask, other=0),
                 mask=valid_out)
        tl.store(out_sums_ptr + out_offs, sum_vals, mask=valid_out)
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q18_triton_")
    path = os.path.join(tmpdir, "_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()


def _query_core(
    l_orderkey: torch.Tensor,
    l_quantity: torch.Tensor,
    qty_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Computes per-order sum of l_quantity using Triton, then filters orders where
    summed quantity exceeds threshold. Returns big order keys, their sums, and all unique keys.
    
    GPU: Triton kernels for aggregation and filtering (H100-optimized)
    cuDF: None (all tensor operations)
    
    Why faster: Triton kernel with H100-optimized parameters (BLOCK_SIZE 4K-32K,
    warps 16-32, stages 5-7) maximizes memory throughput on H100's 3.35 TB/s bandwidth.
    Larger blocks reduce kernel launch overhead. Deep pipeline stages hide memory latency.
    Fused filter kernel avoids intermediate tensor creation and host round-trip.
    """
    unique_keys, inverse = torch.unique(l_orderkey, return_inverse=True)
    n_unique = unique_keys.numel()
    n_elements = l_orderkey.numel()
    
    sums = torch.zeros(n_unique, dtype=torch.float64, device=l_quantity.device)
    
    # Aggregation kernel
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _K._orderkey_sum_kernel[grid](
        l_quantity,
        inverse,
        sums,
        n_elements,
        n_unique,
    )
    
    # Filter kernel (GPU-side, avoids host round-trip)
    out_count = torch.zeros(1, dtype=torch.int32, device=sums.device)
    out_keys = torch.zeros(n_unique, dtype=unique_keys.dtype, device=unique_keys.device)
    out_sums = torch.zeros(n_unique, dtype=sums.dtype, device=sums.device)
    
    filter_grid = lambda meta: (triton.cdiv(n_unique, meta["BLOCK_SIZE"]),)
    _K._filter_kernel[filter_grid](
        unique_keys,
        sums,
        out_keys,
        out_sums,
        out_count,
        n_unique,
        qty_threshold,
    )
    
    # Extract compact results
    count = int(out_count.item())
    big_keys = out_keys[:count]
    big_sums = out_sums[:count]
    
    return big_keys, big_sums, unique_keys


def run_query(tables: dict[str, cudf.DataFrame], qty_threshold: float = 300.0, limit: int = 100) -> cudf.DataFrame:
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
    
    Description: TPC-H Q18 — finds top 100 customers with largest-quantity orders.
    Uses Triton for lineitem aggregation (60M rows), cuDF for joins and sorting.
    
    GPU: Triton kernels for aggregation (BLOCK_SIZE 4K-32K, warps 16-32, stages 5-7)
         and filtering (avoids host round-trip for mask application)
    cuDF: Joins (orders ↔ big_orderkeys, orders ↔ customer), sorting, final projection
    
    Why faster: H100-optimized Triton parameters maximize 3.35 TB/s memory bandwidth.
    Large blocks (4K-32K) reduce kernel launch overhead. Deep pipeline (5-7 stages)
    hides memory latency. Fused filter kernel eliminates intermediate tensor creation
    and host-device synchronization for mask application. cuDF handles strings/joins.
    
    Params:
      tables (dict[str, cudf.DataFrame]): Input tables (customer, orders, lineitem).
      qty_threshold (float): HAVING sum(l_quantity) > threshold (default 300).
      limit (int): Number of rows to return (default 100).
    
    Returns:
      cudf.DataFrame: Result with columns c_name, c_custkey, o_orderkey, o_orderdate,
                      o_totalprice, sum(l_quantity).
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    l_orderkey_t = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)

    big_keys_t, big_sums_t, _ = _query_core(l_orderkey_t, l_quantity_t, float(qty_threshold))

    df_big = cudf.DataFrame({
        "o_orderkey": cudf.Series(big_keys_t),
        "sum_qty": cudf.Series(big_sums_t),
    })

    orders_filtered = df_orders.merge(df_big, left_on="o_orderkey", right_on="o_orderkey", how="inner")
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
