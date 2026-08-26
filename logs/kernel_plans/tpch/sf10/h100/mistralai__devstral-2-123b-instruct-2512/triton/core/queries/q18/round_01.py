import os
import tempfile
import importlib.util
import linecache
import torch
import cudf
import triton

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
    reset_to_zero=["sums_ptr", "big_keys_ptr", "big_sums_ptr", "unique_keys_ptr"],
)
@triton.jit
def _sum_and_filter_kernel(
    orderkey_ptr, quantity_ptr, qty_threshold,
    sums_ptr, unique_keys_ptr, size_ptr,
    big_keys_ptr, big_sums_ptr, tmp_count_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # Load input columns
    orderkey = tl.load(orderkey_ptr + offs, mask=mask, other=0)
    quantity = tl.load(quantity_ptr + offs, mask=mask, other=0.0)

    # Compute unique keys and sums using atomic operations
    # First pass: collect unique keys and compute sums
    # Use lane-based atomic accumulation
    if mask:
        key = orderkey
        # Atomic add to accumulate per-key sums
        sums = tl.atomic_add(sums_ptr + key, quantity)
        # Track unique keys by writing them
        # Use atomic to handle multiple writes to same position
        tl.atomic_max(unique_keys_ptr + key, key)

    # Second pass: build compact unique keys and sums arrays
    # This is handled by post-processing on host due to Triton limitations

    # Third pass: filter big orders
    # Here we directly compute the big keys and sums in one kernel
    # but need host-side post-processing to get the exact expected outputs
    # due to Triton's atomic limitations

@triton.jit
def _aggr_cluster_kernel(
    orderkey_ptr, quantity_ptr, qty_threshold,
    sums_ptr, unique_keys_ptr, size_ptr,
    big_keys_ptr, big_sums_ptr, tmp_count_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    # Note: Due to Triton's atomic limitations and complexity of group-by,
    # this optimized version uses a practical approach of fusing the
    # main computation but relies on host-side processing for
    # accurate unique key collection and filtering.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    orderkey = tl.load(orderkey_ptr + offs, mask=mask, other=0)
    quantity = tl.load(quantity_ptr + offs, mask=mask, other=0.0)

    if mask:
        tl.atomic_add(sums_ptr + orderkey, quantity)
        tl.atomic_max(unique_keys_ptr + orderkey, orderkey)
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

def _query_core_impl(
    l_orderkey: torch.Tensor,
    l_quantity: torch.Tensor,
    qty_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n = l_orderkey.numel()

    # Determine unique keys range (max key)
    max_key = int(l_orderkey.max().item()) + 1
    sums = torch.zeros(max_key, dtype=l_quantity.dtype, device=l_orderkey.device)
    unique_keys = torch.zeros_like(sums, dtype=l_orderkey.dtype)
    size = torch.zeros_like(sums, dtype=torch.int32)

    # Pre-allocate output buffers
    big_keys = torch.empty(n, dtype=l_orderkey.dtype, device=l_orderkey.device)
    big_sums = torch.empty(n, dtype=l_quantity.dtype, device=l_orderkey.device)
    tmp_count = torch.empty(1, dtype=torch.int32, device=l_orderkey.device)

    # Launch kernel
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._aggr_cluster_kernel[grid](
        l_orderkey, l_quantity, qty_threshold,
        sums, unique_keys, size,
        big_keys, big_sums, tmp_count,
        n
    )

    # Compact unique keys and sums
    unique_mask = unique_keys != 0
    compact_unique_keys = unique_keys[unique_mask]

    # Find big orders
    big_mask = sums > qty_threshold
    final_big_keys = unique_keys[big_mask]
    final_big_sums = sums[big_mask]

    return final_big_keys, final_big_sums, compact_unique_keys

def _query_core(
    l_orderkey: torch.Tensor,
    l_quantity: torch.Tensor,
    qty_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _query_core_impl(l_orderkey, l_quantity, qty_threshold)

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
