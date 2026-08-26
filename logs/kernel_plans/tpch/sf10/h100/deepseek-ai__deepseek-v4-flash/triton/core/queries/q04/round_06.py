import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd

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
def _mark_lineitems_kernel(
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
    # Use atomic max to set flag (1 if any qualifying lineitem exists)
    tl.atomic_max(out_exists_ptr + lkey_int, tl.where(keep, 1, 0))
'''

_KERNEL_SOURCE_FILTER = r'''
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
def _filter_and_count_kernel(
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
    
    # Only count each qualifying order once per priority
    priority_idx = o_priority.to(tl.int64)
    tl.atomic_add(out_priority_counts + priority_idx, tl.where(final_keep, 1, 0))
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q4_triton_")
    
    path1 = os.path.join(tmpdir, "_mark_kernels.py")
    with open(path1, "w") as f:
        f.write(_KERNEL_SOURCE_MARK)
    linecache.checkcache(path1)
    spec1 = importlib.util.spec_from_file_location("_mark_kernels", path1)
    mod1 = importlib.util.module_from_spec(spec1)
    spec1.loader.exec_module(mod1)
    
    path2 = os.path.join(tmpdir, "_filter_kernels.py")
    with open(path2, "w") as f:
        f.write(_KERNEL_SOURCE_FILTER)
    linecache.checkcache(path2)
    spec2 = importlib.util.spec_from_file_location("_filter_kernels", path2)
    mod2 = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(mod2)
    
    return mod1, mod2

_K_mark, _K_filter = _load_kernels()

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
    
    max_key = max(o_orderkey.max().item(), l_orderkey.max().item())
    # Use int32 for exists array - atomic max works with int32
    exists_arr = torch.zeros(max_key + 1, dtype=torch.int32, device=device)
    
    grid_mark = lambda meta: (triton.cdiv(n_l, meta["BLOCK_SIZE"]),)
    _K_mark._mark_lineitems_kernel[grid_mark](
        l_orderkey, l_commitdate_days, l_receiptdate_days,
        exists_arr, n_l,
    )
    
    out_counts = torch.zeros(num_priorities, dtype=torch.int64, device=device)
    
    grid_filter = lambda meta: (triton.cdiv(n_o, meta["BLOCK_SIZE"]),)
    _K_filter._filter_and_count_kernel[grid_filter](
        o_orderkey, o_orderdate_days, o_orderpriority_codes,
        exists_arr,
        date_lo_days, date_hi_days,
        out_counts, n_o, num_priorities,
    )
    
    counts = out_counts.cpu()
    priority_ids = torch.arange(num_priorities, device='cpu', dtype=torch.int64)
    nz_mask = counts > 0
    
    return priority_ids[nz_mask], counts[nz_mask].to(torch.int64)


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
