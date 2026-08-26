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

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 8192, "num_warps": 8, "num_stages": 2}),
        triton.Config({"BLOCK_SIZE": 16384, "num_warps": 8, "num_stages": 2}),
        triton.Config({"BLOCK_SIZE": 32768, "num_warps": 8, "num_stages": 2}),
    ],
    key=["n_elements"],
    reset_to_zero=["histogram_ptr"],
)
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
def _query_core(c_custkey, o_custkey_filtered, num_customers):
    device = c_custkey.device
    
    # Count orders per customer - scatter_add is fast on GPU
    order_counts = torch.zeros(num_customers + 1, dtype=torch.int64, device=device)
    torch.scatter_add(order_counts, 0, o_custkey_filtered, torch.ones_like(o_custkey_filtered))
    
    c_count = order_counts[c_custkey]
    
    # Build histogram - use Torch bincount which is highly optimized
    histogram = torch.bincount(c_count)
    
    # Sort results
    idx = torch.arange(histogram.numel(), device=device, dtype=torch.int64)
    scale = histogram.numel() + 1
    key = histogram.long() * scale + idx
    sort_idx = torch.argsort(key, descending=True)
    
    sorted_hist = histogram[sort_idx]
    sorted_idx = idx[sort_idx]
    mask = sorted_hist > 0
    
    return sorted_idx[mask], sorted_hist[mask]

@torch.no_grad()
def run_query(tables, comment_pattern="%special%requests%"):
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    
    # Fast string filter with cuDF
    regex_pattern = comment_pattern.replace("%", ".*")
    mask = ~df_orders["o_comment"].str.contains(regex_pattern, regex=True)
    filtered_orders = df_orders[mask]
    
    # Async tensor conversion
    c_custkey_t = torch.as_tensor(
        df_customer["c_custkey"].to_cupy(), dtype=torch.int64, device="cuda"
    )
    o_custkey_t = torch.as_tensor(
        filtered_orders["o_custkey"].to_cupy(), dtype=torch.int64, device="cuda"
    )
    
    num_customers = int(df_customer["c_custkey"].max())
    c_count_t, custdist_t = _query_core(c_custkey_t, o_custkey_t, num_customers)
    
    result = cudf.DataFrame()
    result["c_count"] = cudf.Series(c_count_t.cpu())
    result["custdist"] = cudf.Series(custdist_t.cpu())
    return result
