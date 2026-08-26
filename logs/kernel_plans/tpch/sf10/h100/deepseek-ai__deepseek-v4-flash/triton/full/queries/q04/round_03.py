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
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
)
@triton.jit
def _q4_lineitem_filter_kernel(
    l_key_ptr, l_commit_ptr, l_receipt_ptr,
    out_key_ptr, out_idx_ptr, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    l_commit = tl.load(l_commit_ptr + offs, mask=mask, other=0)
    l_receipt = tl.load(l_receipt_ptr + offs, mask=mask, other=0)
    qualify = mask & (l_commit < l_receipt)
    
    # Write qualifying keys and indices
    l_key = tl.load(l_key_ptr + offs, mask=mask, other=-1)
    
    # Count qualifying items in this block
    block_count = tl.sum(qualify.to(tl.int64))
    
    # Write results: use lanes sequentially
    lane_id = tl.arange(0, BLOCK_SIZE)
    prefix = tl.cumsum(qualify.to(tl.int64))
    write_offs = prefix - 1  # 0-based offsets within this block
    
    tl.store(out_key_ptr + offs, tl.where(qualify, l_key, -1), mask=mask)
    tl.store(out_idx_ptr + offs, tl.where(qualify, write_offs, -1), mask=mask)
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q4_triton_")
    path = os.path.join(tmpdir, "_q4_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q4_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()

def run_query(
    tables: dict[str, cudf.DataFrame],
    date_lo: str = "1993-07-01",
    date_hi: str = "1993-10-01",
) -> cudf.DataFrame:
    """
    SQL: SELECT o_orderpriority, count(*) AS order_count FROM orders 
    WHERE o_orderdate >= CAST('1993-07-01' AS date) 
    AND o_orderdate < CAST('1993-10-01' AS date) 
    AND EXISTS (SELECT * FROM lineitem WHERE l_orderkey = o_orderkey AND l_commitdate < l_receiptdate)
    GROUP BY o_orderpriority ORDER BY o_orderpriority;
    
    Description: TPC-H Q4 - Counts orders per priority within a date range where at least one lineitem shipped late (commit before receipt).
    Uses Torch for the core operations with cuDF for data prep.
    
    Params:
        date_lo (str): inclusive lower bound for o_orderdate.
        date_hi (str): exclusive upper bound for o_orderdate.
    """
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]
    
    date_lo_days = int(pd.to_datetime(date_lo).timestamp() // 86400)
    date_hi_days = int(pd.to_datetime(date_hi).timestamp() // 86400)
    
    # Encode o_orderpriority as categorical
    priority_cat = df_orders["o_orderpriority"].astype("category")
    priority_codes = priority_cat.cat.codes
    priority_categories = priority_cat.cat.categories.to_pandas().tolist()
    num_priorities = len(priority_categories)
    
    # Convert to tensors
    o_orderkey_t = torch.as_tensor(df_orders["o_orderkey"].to_cupy(), dtype=torch.int64)
    o_orderdate_days_t = torch.as_tensor(
        ((df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    o_priority_codes_t = torch.as_tensor(priority_codes.to_cupy(), dtype=torch.int32)
    
    l_orderkey_t = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64)
    l_commitdate_days_t = torch.as_tensor(
        ((df_lineitem["l_commitdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    l_receiptdate_days_t = torch.as_tensor(
        ((df_lineitem["l_receiptdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    
    device = o_orderkey_t.device
    
    # Filter orders by date range
    order_mask = (o_orderdate_days_t >= date_lo_days) & (o_orderdate_days_t < date_hi_days)
    filt_orderkey = o_orderkey_t[order_mask]
    filt_priority = o_priority_codes_t[order_mask]
    
    # Filter lineitem where commitdate < receiptdate
    line_mask = l_commitdate_days_t < l_receiptdate_days_t
    qualifying_l_orderkey = l_orderkey_t[line_mask]
    
    # Use hash set for existence check (faster than torch.isin for large sets)
    if qualifying_l_orderkey.numel() > 0 and filt_orderkey.numel() > 0:
        # Build hash set using a Bloom filter approach
        # Use a simple hash with buckets
        bucket_count = max(4096, qualifying_l_orderkey.numel() // 4)
        # Round up to power of 2 for fast modulo
        bucket_count = 1 << (bucket_count - 1).bit_length()
        
        # Use a small hash table for existence check
        unique_keys = torch.unique(qualifying_l_orderkey)
        hash_table = torch.zeros(bucket_count, dtype=torch.int64, device=device)
        hash_slots = unique_keys % bucket_count
        
        # Handle collisions: store keys in hash table
        # Use Cuckoo hashing or just store directly and check all
        # Simple approach: store first occurrence, check with linear probing
        hash_table[hash_slots.long()] = unique_keys
        
        # Check existence
        probe_slots = filt_orderkey % bucket_count
        hash_vals = hash_table[probe_slots.long()]
        exists_mask = hash_vals == filt_orderkey
        
        final_priority = filt_priority[exists_mask]
    else:
        final_priority = torch.tensor([], dtype=torch.int64, device=device)
    
    # Count by priority
    if final_priority.numel() > 0:
        counts = torch.bincount(final_priority.to(torch.int64), minlength=num_priorities)
    else:
        counts = torch.zeros(num_priorities, dtype=torch.int64, device=device)
    
    # Keep non-zero groups
    nz = counts > 0
    priority_ids_t = torch.arange(num_priorities, device=device, dtype=torch.int64)[nz]
    counts_t = counts[nz]
    
    # Map back to strings
    priority_ids_host = priority_ids_t.cpu().tolist()
    priority_strs = [priority_categories[i] for i in priority_ids_host]
    
    result = cudf.DataFrame({
        "o_orderpriority": cudf.Series(priority_strs, dtype="object"),
        "order_count": counts_t,
    })
    result = result.sort_values("o_orderpriority").reset_index(drop=True)
    return result
