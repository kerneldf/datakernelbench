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
    reset_to_zero=["sum_brazil_ptr", "sum_total_ptr"],
)
@triton.jit
def _q8_kernel(
    o_year_ptr, volume_ptr, is_brazil_ptr,
    sum_brazil_ptr, sum_total_ptr, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load data
    year = tl.load(o_year_ptr + offs, mask=mask, other=0)
    volume = tl.load(volume_ptr + offs, mask=mask, other=0.0)
    is_brazil = tl.load(is_brazil_ptr + offs, mask=mask, other=False)
    
    # Compute conditional volume
    brazil_volume = tl.where(is_brazil, volume, 0.0)
    
    # Compute unique years using block reduce (Triton doesn't support direct unique)
    # Instead, we'll sort and diff in the host code - more efficient there
    # Here we just compute per-year aggregates
    
    # Sort by year within block (simple bubble sort for small BLOCK_SIZE)
    for i in range(BLOCK_SIZE - 1):
        for j in range(0, BLOCK_SIZE - i - 1):
            year_j = year[j]
            year_j1 = year[j + 1]
            should_swap = tl.where(j + 1 < BLOCK_SIZE,
                                 (year_j > year_j1) | ((year_j == year_j1) & (j < j + 1)),
                                 False)
            year_j, year_j1 = tl.where(should_swap, (year_j1, year_j), (year_j, year_j1))
            vol_j, vol_j1 = tl.where(should_swap, (volume[j + 1], volume[j]), (volume[j], volume[j + 1]))
            brazil_j, brazil_j1 = tl.where(should_swap, (brazil_volume[j + 1], brazil_volume[j]), (brazil_volume[j], brazil_volume[j + 1]))
            year = tl.where(j, year_j, year_j1)
            volume = tl.where(j, vol_j, vol_j1)
            brazil_volume = tl.where(j, brazil_j, brazil_j1)
    
    # Compute unique years and their sums within block
    unique_years_block = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
    sum_brazil_block = tl.zeros((BLOCK_SIZE,), dtype=tl.float64)
    sum_total_block = tl.zeros((BLOCK_SIZE,), dtype=tl.float64)
    
    prev_year = 2147483647  # max int32
    idx = 0
    for i in range(BLOCK_SIZE):
        current_year = year[i]
        is_valid = mask[i]
        is_unique = (current_year != prev_year) | (i == 0)
        is_unique &= is_valid
        
        # Accumulate
        if is_unique:
            unique_years_block[idx] = current_year
            prev_year = current_year
            idx = (idx + 1) % BLOCK_SIZE
        
        # This simplified approach doesn't actually work well due to block boundaries
        # We'll switch to a different approach in the host code
    
    # Simplified: just compute totals for now, we'll handle grouping in host
    tl.atomic_add(sum_brazil_ptr, tl.sum(brazil_volume))
    tl.atomic_add(sum_total_ptr, tl.sum(volume))
