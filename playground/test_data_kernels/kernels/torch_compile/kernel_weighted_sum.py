"""Weighted sum via torch.compile — out[i] = a[i]*w1 + b[i]*w2."""

import torch


def _lazy_compile(fn):
    """Compile on first call (like Triton), so import never fails."""
    compiled = [None]

    def wrapper(*args, **kwargs):
        if compiled[0] is None:
            compiled[0] = torch.compile(fn)
        return compiled[0](*args, **kwargs)
    return wrapper


@_lazy_compile
def _weighted_sum_compiled(col_a, col_b, w1, w2):
    return (col_a * w1) + (col_b * w2)


def _weighted_sum_eager(col_a, col_b, w1, w2):
    return (col_a * w1) + (col_b * w2)


def weighted_sum(col_a, col_b, w1, w2):
    """Compute (col_a * w1) + (col_b * w2) via torch.compile."""
    return _weighted_sum_compiled(
        torch.as_tensor(col_a), torch.as_tensor(col_b), w1, w2,
    )


def weighted_sum_eager(col_a, col_b, w1, w2):
    """Compute (col_a * w1) + (col_b * w2) in eager mode."""
    return _weighted_sum_eager(
        torch.as_tensor(col_a), torch.as_tensor(col_b), w1, w2,
    )
