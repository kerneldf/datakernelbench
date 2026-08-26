"""Weighted sum -- out[i] = a[i]*w1 + b[i]*w2, fused Triton kernel.

Fuses two multiplications + one addition into a single GPU pass.
cuDF needs 3 kernel launches with temporary arrays; Triton does
one read of inputs, one write of output, no temporaries.
"""

import torch
import triton
import triton.language as tl

from fastframe import register_kernel, extract_args

# ---------------------------------------------------------------------------
# Triton kernel + launcher
# ---------------------------------------------------------------------------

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
def _weighted_sum_kernel(
    a_ptr, b_ptr, out_ptr,
    w1, w2,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    a = tl.load(a_ptr + offs, mask=mask)
    b = tl.load(b_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, a * w1 + b * w2, mask=mask)


def weighted_sum(col_a, col_b, w1, w2):
    """Compute (col_a * w1) + (col_b * w2) via the fused Triton kernel."""
    t_a = torch.as_tensor(col_a)
    t_b = torch.as_tensor(col_b)
    t_out = torch.empty_like(t_a)
    n = t_a.shape[0]
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _weighted_sum_kernel[grid](t_a, t_b, t_out, w1, w2, n)
    return t_out


# ---------------------------------------------------------------------------
# FastFrame integration
# ---------------------------------------------------------------------------
# Plan signature:  assign(((col mul scalar) add (col mul scalar)))
#
# Usage:
#   ff = FastFrame(df)
#   ff['c'] = (ff['a'] * 0.5) + (ff['b'] * 0.8)

@register_kernel("assign(((col mul scalar) add (col mul scalar)))")
def weighted_sum_fastframe(df, plan):
    step = plan._steps[0]
    out_col, node = next(iter(step.expr_nodes.items()))
    cols, scalars = extract_args(node)
    df[out_col] = weighted_sum(df[cols[0]], df[cols[1]], scalars[0], scalars[1])
    return df
