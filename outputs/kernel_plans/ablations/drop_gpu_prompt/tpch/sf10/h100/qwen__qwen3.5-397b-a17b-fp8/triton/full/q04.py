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
        for bs in [2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["global_counter_ptr"],
)
@triton.jit
def _filter_lineitem_kernel(
    l_orderkey_ptr,
    l_commit_ptr,
    l_receipt_ptr,
    valid_keys_ptr,
    global_counter_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    commit = tl.load(l_commit_ptr + offs, mask=mask, other=0)
    receipt = tl.load(l_receipt_ptr + offs, mask=mask, other=1)
    
    keep = (commit < receipt) & mask
    
    count = tl.sum(keep.to(tl.int32))
    start_idx = tl.atomic_add(global_counter_ptr, count, sem="acq_rel")
    
    local_idx = tl.cumsum(keep.to(tl.int32)) - 1
    store_offs = start_idx + local_idx
    
    orderkey = tl.load(l_orderkey_ptr + offs, mask=mask, other=0)
    tl.store(valid_keys_ptr + store_offs, orderkey, mask=keep)
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q4_triton_")
    path = os.path.join(tmpdir, "_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_kernels", path)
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
    SQL: SELECT o_orderpriority, count(*) AS order_count FROM orders WHERE o_orderdate >= CAST('1993-07-01' AS date) AND o_orderdate < CAST('1993-10-01' AS date) AND EXISTS (SELECT * FROM lineitem WHERE l_orderkey = o_orderkey AND l_commitdate < l_receiptdate) GROUP BY o_orderpriority ORDER BY o_orderpriority;
    Description: TPC-H Q4 - Counts orders per priority within a date range where at least one lineitem shipped late. 
                 Uses Triton kernel for lineitem filtering (memory-bound scan), PyTorch for EXISTS check and aggregation.
    Params:
        date_lo (str): inclusive lower bound for o_orderdate.
        date_hi (str): exclusive upper bound for o_orderdate.
    """
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    date_lo_days = int(pd.to_datetime(date_lo).timestamp() // 86400)
    date_hi_days = int(pd.to_datetime(date_hi).timestamp() // 86400)

    priority_cat = df_orders["o_orderpriority"].astype("category")
    priority_codes = priority_cat.cat.codes
    priority_categories = priority_cat.cat.categories.to_pandas().tolist()
    num_priorities = len(priority_categories)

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

    n_lineitem = l_orderkey_t.numel()

    # Triton kernel: Filter lineitem to get valid orderkeys (commit < receipt)
    valid_keys_buffer = torch.empty(n_lineitem, dtype=torch.int64, device=o_orderkey_t.device)
    global_counter = torch.zeros(1, dtype=torch.int32, device=o_orderkey_t.device)
    
    grid_lineitem = lambda meta: (triton.cdiv(n_lineitem, meta["BLOCK_SIZE"]),)
    _K._filter_lineitem_kernel[grid_lineitem](
        l_orderkey_t,
        l_commitdate_days_t,
        l_receiptdate_days_t,
        valid_keys_buffer,
        global_counter,
        n_lineitem,
    )
    
    valid_count = global_counter.item()
    
    if valid_count == 0:
        return cudf.DataFrame({
            "o_orderpriority": cudf.Series([], dtype="object"),
            "order_count": cudf.Series([], dtype="int64"),
        })

    # Get unique valid orderkeys using PyTorch (optimized CUDA)
    valid_keys_unique = torch.unique(valid_keys_buffer[:valid_count])
    
    # Filter orders by date range
    order_mask = (o_orderdate_days_t >= date_lo_days) & (o_orderdate_days_t < date_hi_days)
    filt_orderkey = o_orderkey_t[order_mask]
    filt_priority = o_priority_codes_t[order_mask]
    
    # EXISTS check using PyTorch isin
    exists_mask = torch.isin(filt_orderkey, valid_keys_unique)
    final_priority = filt_priority[exists_mask]
    
    # Group by priority using bincount
    counts = torch.bincount(final_priority.to(torch.int64), minlength=num_priorities)
    
    # Filter non-zero priorities
    nz = counts > 0
    priority_ids_t = torch.arange(num_priorities, device=counts.device, dtype=torch.int64)[nz]
    counts_t = counts[nz]
    
    # Map codes back to priority strings and sort
    priority_ids_host = priority_ids_t.cpu().tolist()
    priority_strs = [priority_categories[i] for i in priority_ids_host]
    
    result = cudf.DataFrame({
        "o_orderpriority": cudf.Series(priority_strs, dtype="object"),
        "order_count": counts_t.cpu().numpy(),
    })
    result = result.sort_values("o_orderpriority").reset_index(drop=True)
    return result
