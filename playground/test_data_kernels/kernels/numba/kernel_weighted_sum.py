"""Weighted sum -- out[i] = a[i]*w1 + b[i]*w2, fused Numba CUDA kernel."""

import torch
from numba import cuda

_TPB = 256
_BLOCKS_PER_SM = 32


def _num_blocks(n, device):
    max_blocks = torch.cuda.get_device_properties(device).multi_processor_count * _BLOCKS_PER_SM
    return max(1, min((n + _TPB - 1) // _TPB, max_blocks))


@cuda.jit(fastmath=True)
def _weighted_sum_kernel(a, b, out, w1, w2, n):
    idx = cuda.grid(1)
    stride = cuda.gridsize(1)
    for i in range(idx, n, stride):
        out[i] = a[i] * w1 + b[i] * w2


def weighted_sum(col_a, col_b, w1, w2):
    """Compute (col_a * w1) + (col_b * w2) via fused Numba CUDA kernel."""
    t_a = torch.as_tensor(col_a)
    t_b = torch.as_tensor(col_b)
    if t_a.numel() == 0:
        return torch.empty_like(t_a)

    t_out = torch.empty_like(t_a)
    n = t_a.numel()
    blocks = _num_blocks(n, t_a.device)

    _weighted_sum_kernel[blocks, _TPB](
        cuda.as_cuda_array(t_a),
        cuda.as_cuda_array(t_b),
        cuda.as_cuda_array(t_out),
        w1,
        w2,
        n,
    )
    return t_out
