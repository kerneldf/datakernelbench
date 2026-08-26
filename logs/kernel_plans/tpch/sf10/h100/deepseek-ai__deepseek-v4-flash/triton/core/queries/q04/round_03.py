import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd

_KERNEL_SOURCE_EXISTS = r'''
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
def _exists_kernel(
    l_orderkey_ptr, l_commitdate_ptr, l_receiptdate_ptr,
    out_exists_ptr, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    cdate = tl.load(l_commitdate_ptr + offs, mask=mask, other=0)
    rdate = tl.load(l_receiptdate_ptr + offs, mask=mask, other=1)
    lkey = tl.load(l_orderkey_ptr + offs, mask=mask, other=0)
    
    keep = mask & (cdate < rdate)
    lkey_int = lkey.to(tl.int64)
    tl.atomic_add(out_exists_ptr + lkey_int, tl.where(keep, 1, 0))
'''

_KERNEL_SOURCE_MARK = r'''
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
def _mark_and_count_kernel(
    o_orderkey_ptr, o_orderdate_ptr, o_priority_ptr,
    l_exists_ptr,
    date_lo, date_hi,
    out_priority_counts, 
    n_o, num_priorities,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_o
    
    o_date = tl.load(o_orderdate_ptr + offs, mask=mask, other=date_hi)
    o_key = tl.load(o_orderkey_ptr + offs, mask=mask, other=0)
    o_priority = tl.load(o_priority_ptr + offs, mask=mask, other=0)
    
    keep = mask & (o_date >= date_lo) & (o_date < date_hi)
    
    o_key_int = o_key.to(tl.int64)
    exists = tl.load(l_exists_ptr + o_key_int, mask=keep, other=0)
    final_keep = keep & (exists > 0)
    
    priority_idx = tl.where(final_keep, o_priority, num_priorities)
    tl.atomic_add(out_priority_counts + priority_idx, tl.where(final_keep, 1, 0))
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q4_triton_")
    
    path = os.path.join(tmpdir, "_kernels.py")
    combined = _KERNEL_SOURCE_EXISTS + "\n" + _KERNEL_SOURCE_MARK
    with open(path, "w") as f:
        f.write(combined)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()

def _query_core(
    o_orderkey: torch.Tensor,
    o_orderdate_days: torch.Tensor,
    o_orderpriority_codes: torch.Tensor,
    l_orderkey: torch.Tensor,
    l_commitdate_days: torch.Tensor,
    l_receiptdate_days: torch.Tensor,
    date_lo_days: int,
    date_hi_days: int,
    num_priorities: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = o_orderkey.device
    n_l = l_orderkey.numel()
    n_o = o_orderkey.numel()
    
    # Find max key across both tables
    max_key = max(o_orderkey.max().item(), l_orderkey.max().item())
    # Ensure we have room for all valid keys
    exists_arr = torch.zeros(max_key + 1, dtype=torch.int32, device=device)
    
    # Step 1: Mark qualifying lineitems
    grid_exists = lambda meta: (triton.cdiv(n_l, meta["BLOCK_SIZE"]),)
    _K._exists_kernel[grid_exists](
        l_orderkey, l_commitdate_days, l_receiptdate_days,
        exists_arr, n_l,
    )
    
    # Step 2: Filter orders and count per priority
    out_counts = torch.zeros(num_priorities + 1, dtype=torch.int64, device=device)
    
    grid_mark = lambda meta: (triton.cdiv(n_o, meta["BLOCK_SIZE"]),)
    _K._mark_and_count_kernel[grid_mark](
        o_orderkey, o_orderdate_days, o_orderpriority_codes,
        exists_arr,
        date_lo_days, date_hi_days,
        out_counts, n_o, num_priorities,
    )
    
    # Extract non-zero groups
    counts_host = out_counts[:num_priorities].cpu()
    nz_mask = counts_host > 0
    priority_ids = torch.arange(num_priorities, device='cpu', dtype=torch.int64)[nz_mask]
    counts = counts_host[nz_mask]
    
    return priority_ids, counts.to(torch.int64)


def run_query(
    tables: dict[str, cudf.DataFrame],
    date_lo: str = "1993-07-01",
    date_hi: str = "1993-10-01",
) -> cudf.DataFrame:
    """
    SQL: SELECT o_orderpriority, count(*) AS order_count FROM orders WHERE o_orderdate >= CAST('1993-07-01' AS date) AND o_orderdate < CAST('1993-10-01' AS date) AND EXISTS (SELECT * FROM lineitem WHERE l_orderkey = o_orderkey AND l_commitdate < l_receiptdate) GROUP BY o_orderpriority ORDER BY o_orderpriority;
    Description: TPC-H Q4 - Counts orders per priority within a date range where at least one lineitem shipped late (commit before receipt).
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

    priority_ids_t, counts_t = _query_core(
        o_orderkey_t,
        o_orderdate_days_t,
        o_priority_codes_t,
        l_orderkey_t,
        l_commitdate_days_t,
        l_receiptdate_days_t,
        date_lo_days,
        date_hi_days,
        num_priorities,
    )

    priority_ids_host = priority_ids_t.cpu().tolist()
    priority_strs = [priority_categories[i] for i in priority_ids_host]

    result = cudf.DataFrame({
        "o_orderpriority": cudf.Series(priority_strs, dtype="object"),
        "order_count": counts_t,
    })
    result = result.sort_values("o_orderpriority").reset_index(drop=True)
    return result
