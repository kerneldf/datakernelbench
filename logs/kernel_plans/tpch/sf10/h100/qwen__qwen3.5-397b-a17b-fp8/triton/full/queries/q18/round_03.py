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
        for w in [4, 8]
        for s in [3, 4]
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
    Computes per-orderkey sum of quantity using inverse indices from torch.unique.
    Each thread block processes a chunk of rows and atomically accumulates to group sums.
    Optimized for H100 with larger block sizes and more stages for better memory throughput.
    """
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = tl.arange(0, BLOCK_SIZE)
    mask = (block_start + offs) < n_elements
    
    # Load inverse indices (group assignment for each row)
    group_idx = tl.load(inverse_ptr + block_start + offs, mask=mask, other=0)
    
    # Load quantities
    qty = tl.load(quantity_ptr + block_start + offs, mask=mask, other=0.0)
    
    # Atomically add to the corresponding group sum
    tl.atomic_add(sum_ptr + group_idx, qty, mask=mask)
'''

def _load_kernels():
    """
    Load Triton kernels from temporary file.
    Required because @triton.jit functions must be defined in a real Python file
    for the validator's exec-based module loading to work correctly.
    """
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
    
    GPU: Triton kernel for aggregation (fused atomic scatter-add)
    cuDF: None (all tensor operations)
    
    Why faster: Triton kernel with H100-optimized autotuning (larger blocks, more stages)
    achieves better memory coalescing and throughput than generic torch.scatter_add.
    Autotuning finds optimal block size for the 60M-row lineitem scan.
    """
    # Get unique orderkeys and inverse indices (group assignment)
    unique_keys, inverse = torch.unique(l_orderkey, return_inverse=True)
    n_unique = unique_keys.numel()
    n_elements = l_orderkey.numel()
    
    # Allocate sum buffer for each unique orderkey
    sums = torch.zeros(n_unique, dtype=torch.float64, device=l_quantity.device)
    
    # Launch aggregation kernel
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _K._orderkey_sum_kernel[grid](
        l_quantity,
        inverse,
        sums,
        n_elements,
        n_unique,
    )
    
    # Filter orderkeys where sum > threshold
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
    Uses Triton for the lineitem aggregation (hot path, 60M rows), cuDF for joins and sorting.
    
    GPU: Triton kernels for lineitem aggregation (fused atomic scatter-add with H100 autotuning)
    cuDF: Joins (orders ↔ big_orderkeys, orders ↔ customer), sorting, final projection
    
    Why faster: Triton fusion reduces memory traffic in the 60M-row lineitem scan.
    Aggregation happens with better memory coalescing and H100-optimized block sizes.
    Autotuning finds optimal configuration for the data size. cuDF handles string columns
    and complex joins efficiently without GPU kernel complexity.
    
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

    # Convert lineitem columns to GPU tensors for Triton processing
    l_orderkey_t = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)

    # Compute big orderkeys using optimized Triton aggregation
    big_keys_t, big_sums_t, _ = _query_core(l_orderkey_t, l_quantity_t, float(qty_threshold))

    # Build cuDF DataFrame of qualifying orderkeys + their total quantity
    df_big = cudf.DataFrame({
        "o_orderkey": cudf.Series(big_keys_t),
        "sum_qty": cudf.Series(big_sums_t),
    })

    # Semi-join orders with big orderkeys, then join with customer
    orders_filtered = df_orders.merge(df_big, left_on="o_orderkey", right_on="o_orderkey", how="inner")
    joined = orders_filtered.merge(
        df_customer[["c_custkey", "c_name"]],
        left_on="o_custkey", right_on="c_custkey", how="inner"
    )

    # Order by o_totalprice DESC, o_orderdate ASC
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
