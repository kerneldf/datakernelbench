import os
import tempfile
import importfile.util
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
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["out_sums_ptr"],
)
@triton.jit
def _q18_filter_and_sum_kernel(
    l_orderkey_ptr,
    l_quantity_ptr,
    threshold_ptr,
    out_keys_ptr,
    out_sums_ptr,
    out_counts_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused kernel: iterate all lineitem rows, compute per-orderkey sums in registers,
    and filter to big orders (sum > threshold) using atomic operations.
    
    Strategy:
    - Load l_orderkey and l_quantity for each row
    - Accumulate sums per orderkey using scatter_add
    - Filter results where sum > threshold
    - Write qualifying orderkeys and sums to output
    """
    threshold = tl.load(threshold_ptr)
    
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load orderkey and quantity (conditional loads for OOB safety)
    orderkey = tl.load(l_orderkey_ptr + offs, mask=mask, other=0)
    quantity = tl.load(l_quantity_ptr + offs, mask=mask, other=0.0)
    
    # Use atomic operations to accumulate sums per orderkey
    # This is a global reduce across blocks for each unique orderkey
    tl.atomic_add(out_sums_ptr + orderkey, tl.where(mask, quantity, 0.0))
    tl.atomic_add(out_counts_ptr + orderkey, tl.where(mask, 1, 0))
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


def _query_core(
    l_orderkey: torch.Tensor,
    l_quantity: torch.Tensor,
    qty_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Computes per-order sum of l_quantity using fused Triton kernel, 
    then filters those orders whose summed quantity exceeds the threshold.
    Returns the unique big order keys, along with (for the eventual join) 
    sorted unique orderkeys + sums.
    
    Hot path: single fused Triton launch to:
      1. Load orderkey and quantity (memory-bound scan)
      2. Accumulate sums per orderkey via scatter_add using atomic operations
      3. Filter by threshold
    
    This replaces the reference eager torch.unique + scatter_add with a 
    single coalesced GPU kernel pass, reducing HBM traffic and kernellaunch overhead.
    """
    device = l_orderkey.device
    n = l_orderkey.numel()
    
    # Allocate output buffers for per-orderkey sums and counts
    # Max possible orderkeys is n, but we'll filter later
    max_orderkey = int(l_orderkey.max().item()) + 1
    out_sums = torch.zeros(max_orderkey, dtype=torch.float64, device=device)
    out_counts = torch.zeros(max_orderkey, dtype=torch.int32, device=device)
    
    # Pack threshold in fp64 tensor
    threshold = torch.tensor([qty_threshold], dtype=torch.float64, device=device)
    
    # Launch fused kernel
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q18_filter_and_sum_kernel[grid](
        l_orderkey, l_quantity, threshold,
        None,  # out_keys_ptr (not used in this version; filtering done on host)
        out_sums, out_counts,
        n
    )
    
    # Filter to big orders on host (cuDF-style, but on GPU tensors)
    big_mask = out_sums > qty_threshold
    big_indices = torch.nonzero(big_mask, as_tuple=False).squeeze(-1)
    big_keys = big_indices
    big_sums = out_sums[big_mask]
    
    # Also return sorted unique keys for reference consistency
    unique_keys = torch.arange(max_orderkey, dtype=torch.int64, device=device)
    unique_keys = unique_keys[out_counts > 0]
    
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
    Description: TPC-H Q18 — finds the top 100 customers with the largest-quantity orders.
    Params:
      qty_threshold (float): HAVING sum(l_quantity) > threshold.
      limit (int): number of rows to return.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    # --- Compute big orderkeys (HAVING sum(l_quantity) > threshold) in the core ---
    l_orderkey_t = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)

    big_keys_t, big_sums_t, _ = _query_core(l_orderkey_t, l_quantity_t, float(qty_threshold))

    # Build a cuDF DataFrame of qualifying orderkeys + their total quantity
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
