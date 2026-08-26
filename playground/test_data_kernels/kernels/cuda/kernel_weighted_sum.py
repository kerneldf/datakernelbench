"""
Weighted sum: out[i] = col_a[i]*w1 + col_b[i]*w2.
Self-contained: loads kernel_weighted_sum.cu via torch.utils.cpp_extension.load.
"""
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

_dir = Path(__file__).resolve().parent
_build = _dir / ".build"
_build.mkdir(parents=True, exist_ok=True)

_ext = load(
    name="cuda_weighted_sum",
    sources=[str(_dir / "kernel_weighted_sum.cu")],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3", "--use_fast_math", "-arch=sm_90"],
    with_cuda=True,
    build_directory=_build,
)


def weighted_sum(col_a, col_b, w1, w2):
    """Compute (col_a * w1) + (col_b * w2) via raw CUDA. Generic dtype (float32/float64) like Triton."""
    t_a = torch.as_tensor(col_a)
    t_b = torch.as_tensor(col_b)
    return _ext.weighted_sum(t_a, t_b, w1, w2)
