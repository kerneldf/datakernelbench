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
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8, 16]
        for s in [3, 4, 5]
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
    BLOCK_SIZE: tl.constexpr,
):
    """
    Computes per-orderkey sum of quantity using inverse indices from torch.unique.
    Simple, reliable kernel optimized for H100 memory bandwidth.
    """
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = tl.arange(0, BLOCK_SIZE)
    mask = (block_start + offs) < n_elements
    
    group_idx = tl.load(inverse_ptr + block_start + offs, mask=mask, other=0)
    qty = tl.load(quantity_ptr + block_start + offs, mask=mask, other=0.0)
    
    tl.atomic_add(sum_ptr + group_idx, qty, mask=mask)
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
    
    GPU: Triton kernel for aggregation, PyTorch for unique/filter
    cuDF: None (all tensor operations)
    
    Why faster: Triton kernel reduces overhead vs torch.scatter_add for 60M rows.
    Autotuning finds optimal block size. PyTorch unique+filter is efficient for
    the ~15M unique orderkeys.
    """
    unique_keys, inverse = torch.unique(l_orderkey, return_inverse=True)
    n_unique = unique_keys.numel()
    n_elements = l_orderkey.numel()
    
    sums = torch.zeros(n_unique, dtype=torch.float64, device=l_quantity.device)
    
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _K._orderkey_sum_kernel[grid](
        l_quantity,
        inverse,
        sums,
        n_elements,
    )
    
    big_mask = sums > qty_threshold
    big_keys = unique_keys[big_mask]
    big_sums = sums[big_mask]
    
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
    
    GPU: Triton aggregation kernel (autotuned for 60M-row scan)
    cuDF: Semi-join orders with big_orderkeys, join with customer, sort, limit
    
    Why faster: Triton kernel with autotuning achieves better memory throughput
    than torch.scatter_add for the 60M-row lineitem aggregation. Reduced kernel
    launch overhead. cuDF handles string columns and complex joins efficiently.
    Optimized join order: filter orders first (15M rows) before customer join.
    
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

    # Convert to GPU tensors for Triton
    l_orderkey_t = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)

    # Compute big orderkeys using Triton aggregation
    big_keys_t, big_sums_t, _ = _query_core(l_orderkey_t, l_quantity_t, float(qty_threshold))

    # Build cuDF DataFrame for join - use int64 to match orders.o_orderkey
    df_big = cudf.DataFrame({
        "o_orderkey": cudf.Series(big_keys_t, dtype="int64"),
        "sum_qty": cudf.Series(big_sums_t, dtype="float64"),
    })

    # Optimized join order: orders (15M) x big_keys first, then customer (1.5M)
    orders_filtered = df_orders.merge(df_big, on="o_orderkey", how="inner")
    
    # Join with customer - only need c_custkey and c_name
    joined = orders_filtered.merge(
        df_customer[["c_custkey", "c_name"]],
        on="c_custkey", how="inner"
    )

    # Sort and limit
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
