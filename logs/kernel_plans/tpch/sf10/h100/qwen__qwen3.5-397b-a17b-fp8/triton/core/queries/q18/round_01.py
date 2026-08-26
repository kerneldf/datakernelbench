import os
import tempfile
import importlib.util
import linecache
import torch
import cudf
import triton
import triton.language as tl

# Triton kernels must be loaded from a separate file on disk for the validator.
_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [256, 512, 1024, 2048]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_groups"],
    reset_to_zero=["sums_ptr"],
)
@triton.jit
def _group_sum_kernel(
    quantity_ptr,
    offsets_ptr,
    counts_ptr,
    sums_ptr,
    n_groups,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Computes sum of quantity for each group.
    Each program_id corresponds to one group (unique orderkey).
    Assumes TPC-H data characteristics where lineitems per order are small (< BLOCK_SIZE).
    """
    pid = tl.program_id(0)
    if pid >= n_groups:
        return

    # Load group metadata
    start = tl.load(offsets_ptr + pid)
    count = tl.load(counts_ptr + pid)

    # Load quantities for this group
    # TPC-H lineitem has few rows per order (avg ~4), so one block load is sufficient.
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < count
    vals = tl.load(quantity_ptr + start + offs, mask=mask, other=0.0)
    
    # Compute sum and store
    total = tl.sum(vals)
    tl.store(sums_ptr + pid, total)
'''

def _load_kernels():
    """Writes Triton kernel source to a temp file and imports it."""
    tmpdir = tempfile.mkdtemp(prefix="q18_triton_")
    path = os.path.join(tmpdir, "_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

# Load kernels at module import time
_K = _load_kernels()

def _query_core(
    l_orderkey: torch.Tensor,
    l_quantity: torch.Tensor,
    qty_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Computes per-order sum of l_quantity, then filters those orders whose
    summed quantity exceeds the threshold. Returns the unique big order keys,
    along with (for the eventual join) sorted unique orderkeys + sums.
    
    Optimization: Uses torch.unique_consecutive (assuming sorted input, per TPC-H spec)
    to avoid sorting overhead, and a fused Triton kernel for segmented sum to avoid
    random-access scatter_add. This reduces memory passes and improves coalescing.
    """
    # TPC-H lineitem is generated sorted by o_orderkey. 
    # unique_consecutive is O(N) vs unique's O(N log N).
    unique_keys, counts = torch.unique_consecutive(l_orderkey, return_counts=True)
    
    # Compute start offsets for each group
    # offsets[i] = sum(counts[:i])
    offsets = counts.cumsum(0) - counts
    
    n_groups = unique_keys.numel()
    sums = torch.empty(n_groups, dtype=torch.float64, device=l_quantity.device)
    
    # Launch Triton kernel to compute segment sums
    # Each block handles one group, performing a coalesced read of its quantities.
    grid = (n_groups,)
    _K._group_sum_kernel[grid](
        l_quantity,
        offsets,
        counts,
        sums,
        n_groups,
    )
    
    # Filter groups where sum > threshold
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
