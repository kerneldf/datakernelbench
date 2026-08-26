import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd
import numpy as np

_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.jit
def _q13_histogram_kernel(
    c_count_ptr,
    histogram_ptr,
    n_elements,
    max_count,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    count_val = tl.load(c_count_ptr + offs, mask=mask, other=0)
    tl.atomic_add(histogram_ptr + count_val, 1, mask=mask)
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q13_triton_")
    path = os.path.join(tmpdir, "_q13_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q13_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()

@torch.no_grad()
def _query_core(
    c_custkey: torch.Tensor,
    o_custkey_filtered: torch.Tensor,
    num_customers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = c_custkey.device
    
    # Step 1: Count orders per customer using scatter_add
    order_counts = torch.zeros(num_customers + 1, dtype=torch.int64, device=device)
    ones = torch.ones_like(o_custkey_filtered, dtype=torch.int64)
    order_counts.scatter_add_(0, o_custkey_filtered.to(torch.int64), ones)
    
    # Gather counts for each customer
    c_count = order_counts[c_custkey.to(torch.int64)]
    
    # Step 2: Build histogram using bincount
    histogram = torch.bincount(c_count)
    
    # Step 3: Sort by custdist DESC, c_count DESC
    max_count = histogram.numel() - 1
    idx = torch.arange(max_count + 1, device=device, dtype=torch.int64)
    scale = max_count + 1
    composite_key = histogram.long() * scale + idx
    sort_idx = torch.argsort(composite_key, descending=True)
    
    sorted_hist = histogram[sort_idx]
    sorted_idx = idx[sort_idx]
    mask = sorted_hist > 0
    return sorted_idx[mask], sorted_hist[mask]

@torch.no_grad()
def run_query(
    tables: dict[str, cudf.DataFrame],
    comment_pattern: str = "%special%requests%",
) -> cudf.DataFrame:
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    
    regex_pattern = comment_pattern.replace("%", ".*")
    mask = ~df_orders["o_comment"].str.contains(regex_pattern, regex=True)
    filtered_orders = df_orders[mask]
    
    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    o_custkey_t = torch.as_tensor(filtered_orders["o_custkey"].to_cupy(), dtype=torch.int64)
    
    num_customers = int(df_customer["c_custkey"].max())
    c_count_t, custdist_t = _query_core(c_custkey_t, o_custkey_t, num_customers)
    
    result = cudf.DataFrame()
    result["c_count"] = cudf.Series(c_count_t.to("cpu"))
    result["custdist"] = cudf.Series(custdist_t.to("cpu"))
    return result
