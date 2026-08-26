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
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q20_use_parts_fused(
    li_partkey_ptr, li_suppkey_ptr, li_quantity_ptr,
    n_elements,
    out_layer1_ptr,     # output compact list of (partkey,suppkey) with l_qty > 0
    out_layer1_count_ptr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    partkey = tl.load(li_partkey_ptr + offs, mask=mask, other=0)
    suppkey = tl.load(li_suppkey_ptr + offs, mask=mask, other=0)
    l_qty = tl.load(li_quantity_ptr + offs, mask=mask, other=0.0)

    # Filter out rows where l_quantity is zero to spare bandwdith
    keep = mask & (l_qty > 0)

    # Compute offset into compacted output
    compact_off = tl.sum(keep, axis=0)

    # Write compacted data to global memory
    tl.store(out_layer1_ptr + compact_off * 3, partkey[keep], mask=keep)
    tl.store(out_layer1_ptr + compact_off * 3 + 1, suppkey[keep], mask=keep)
    tl.store(out_layer1_ptr + compact_off * 3 + 2, l_qty[keep], mask=keep)

    # Update total count atomically per block
    tl.atomic_add(out_layer1_count_ptr, tl.sum(keep, axis=0))
