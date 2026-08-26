import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd

# ----------------------------------------------------------------------
# Triton kernel source (written to a temporary .py file and imported)
# ----------------------------------------------------------------------
_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

# ------------------------------------------------------------------
# Hash‑aggregation kernel: sum(l_quantity) per l_orderkey
# ------------------------------------------------------------------
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["sums_ptr"],
)
@triton.jit
def _hash_agg_kernel(
    orderkey_ptr,     # int64*
    quantity_ptr,    # float64*
    keys_ptr,        # int64* (hash table keys, -1 = empty)
    sums_ptr,        # float64* (hash table partial sums)
    n_elements,      # total rows
    HASH_MASK,       # size‑1 of hash table (power‑of‑two)
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # Load per‑lane data (valid lanes only)
    order = tl.load(orderkey_ptr + offs, mask=mask, other=0)
    qty   = tl.load(quantity_ptr +  offs, mask=mask, other=0.0)

    # Simple bit‑mix hash, stays within int64 range
    hash = (order ^ (order >> 33)) & HASH_MASK

    # Linear probing until every active lane finds its slot
    active = mask
    while tl.any(active):
        idx = hash

        # Load current key at idx; -1 indicates empty slot
        cur_key = tl.load(keys_ptr + idx, mask=active, other=-1)

        # ----- Empty slot: attempt to claim it -----
        empty = (cur_key == -1) & active
        if tl.any(empty):
            # atomic_cas returns previous value; if it was -1 we succeed
            prev = tl.atomic_cas(keys_ptr + idx, -1, order, mask=empty)
            claimed = (prev == -1) & empty
            tl.atomic_add(sums_ptr + idx, qty, mask=claimed)
            active = active & ~claimed   # lanes that claimed are done

        # ----- Existing slot matches our key: accumulate -----
        match = (cur_key == order) & active
        if tl.any(match):
            tl.atomic_add(sums_ptr + idx, qty, mask=match)
            active = active & ~match    # lanes that matched are done

        # ----- Otherwise advance hash (linear probing) -----
        if tl.any(active):
            hash = (hash + 1) & HASH_MASK
'''

def _load_kernels() -> object:
    """Write the Triton kernel source to a temporary file and import it."""
    tmpdir = tempfile.mkdtemp(prefix="tpch_q18_triton_")
    path = os.path.join(tmpdir, "_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

# Load the compiled kernels once at import time
_K = _load_kernels()


def _launch_hash_agg(
    orderkey: torch.Tensor,
    quantity: torch.Tensor,
    hash_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Execute the fused hash‑aggregation kernel.
    Returns the raw hash‑table contents (keys, sums) of length ``hash_size``.
    """
    device = orderkey.device
    n = orderkey.numel()

    # Allocate hash table: keys initialized to -1 (empty), sums to 0
    keys = torch.full((hash_size,), -1, dtype=torch.int64, device=device)
    sums = torch.zeros((hash_size,), dtype=torch.float64, device=device)

    # Grid definition – one dimension sufficient
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)

    _K._hash_agg_kernel[grid](
        orderkey,
        quantity,
        keys,
        sums,
        n,
        hash_size - 1,          # HASH_MASK = size‑1 (power‑of‑two)
    )
    return keys, sums


def _query_core(
    l_orderkey: torch.Tensor,
    l_quantity: torch.Tensor,
    qty_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Triton‑fused GROUP BY ``l_orderkey`` with SUM(l_quantity) and HAVING filter.
    Returns:
        big_keys – orderkeys whose summed quantity > ``qty_threshold``
        big_sums – corresponding summed quantities
        all_keys – all distinct orderkeys (unordered, for internal use)
    """
    # Heuristic hash table capacity: next power‑of‑two >= 2 * #rows
    n_rows = l_orderkey.numel()
    hash_cap = 1 << ((2 * n_rows - 1).bit_length())

    # Run the kernel
    keys_tbl, sums_tbl = _launch_hash_agg(l_orderkey, l_quantity, hash_cap)

    # Keep only occupied entries
    occupied = keys_tbl != -1
    all_keys = keys_tbl[occupied]
    all_sums = sums_tbl[occupied]

    # Apply HAVING condition
    big_mask = all_sums > qty_threshold
    big_keys = all_keys[big_mask]
    big_sums = all_sums[big_mask]

    return big_keys, big_sums, all_keys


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
      The expensive part – aggregating ``lineitem`` by ``l_orderkey`` and summing
      ``l_quantity`` – is executed in a single fused Triton kernel that performs
      a hash‑based aggregation entirely on the GPU, avoiding intermediate cuDF
      tables and multiple kernel launches. The remaining joins, ordering and
      limiting are performed with cuDF on the relatively small intermediate
      result set.
    Params:
      qty_threshold (float): HAVING ``sum(l_quantity) > qty_threshold``.
      limit (int): Number of rows to return.
    """
    df_customer = tables["customer"]
    df_orders   = tables["orders"]
    df_lineitem = tables["lineitem"]

    # Convert needed columns into GPU tensors
    l_orderkey_t = torch.as_tensor(
        df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64
    )
    l_quantity_t = torch.as_tensor(
        df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64
    )

    # Triton‑accelerated aggregation + HAVING filter
    big_keys_t, big_sums_t, _ = _query_core(l_orderkey_t, l_quantity_t, float(qty_threshold))

    # Build a cuDF DataFrame of qualifying orderkeys + their total quantity
    df_big = cudf.DataFrame(
        {
            "o_orderkey": cudf.Series(big_keys_t),
            "sum_qty":    cudf.Series(big_sums_t),
        }
    )

    # Semi‑join orders with the qualifying orderkeys, then join with customers
    orders_filtered = df_orders.merge(
        df_big, left_on="o_orderkey", right_on="o_orderkey", how="inner"
    )
    joined = orders_filtered.merge(
        df_customer[["c_custkey", "c_name"]],
        left_on="o_custkey",
        right_on="c_custkey",
        how="inner",
    )

    # Order by total price (desc), then order date (asc) and keep top ``limit`` rows
    joined = joined.sort_values(
        by=["o_totalprice", "o_orderdate"], ascending=[False, True]
    ).head(limit)

    # Assemble final result with the exact column order expected by the reference
    result = cudf.DataFrame(
        {
            "c_name":          joined["c_name"].reset_index(drop=True),
            "c_custkey":       joined["c_custkey"].reset_index(drop=True),
            "o_orderkey":      joined["o_orderkey"].reset_index(drop=True),
            "o_orderdate":     joined["o_orderdate"].reset_index(drop=True),
            "o_totalprice":    joined["o_totalprice"].reset_index(drop=True),
            "sum(l_quantity)": joined["sum_qty"].reset_index(drop=True),
        }
    )
    return result
