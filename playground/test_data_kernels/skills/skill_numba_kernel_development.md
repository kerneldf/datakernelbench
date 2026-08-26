---
name: numba-kernel-development
description: Numba CUDA kernel development for DataKernelBench. Covers writing @cuda.jit kernels, torch interop via cuda.as_cuda_array, launch configuration for H100, reduction/atomic patterns, and benchmarking against cuDF/Triton. Use when adding or optimizing kernels in kernels/numba/.
---

# Numba CUDA Kernel Development

Guide for implementing and tuning `playground/test_data_kernels/kernels/numba/`
kernels with a style consistent with existing Triton/CUDA backends.

## File Layout Convention

Use one Python file per kernel:

```text
kernels/numba/
├── __init__.py
├── kernel_weighted_sum.py
├── kernel_tpch_q1.py
└── kernel_tpch_q6.py
```

- Keep each file self-contained: helpers + `@cuda.jit` kernel + public function.
- Re-export only public APIs from `__init__.py`.

## Core Implementation Pattern

### 1) Host tensors and Numba interop

Use torch tensors as the canonical device storage and pass zero-copy views to Numba:

```python
t = torch.as_tensor(col).double()
arr = cuda.as_cuda_array(t)
```

### 2) Grid-stride loop kernel

Prefer grid-stride loops for scalability and occupancy control:

```python
@cuda.jit
def kernel(x, out, n):
    idx = cuda.grid(1)
    stride = cuda.gridsize(1)
    for i in range(idx, n, stride):
        out[i] = x[i] * 2.0
```

### 3) Launch config for H100

Use:
- `TPB = 256` as default starting point.
- Launch cap by SM count to avoid excessive blocks on huge `n`:

```python
BLOCKS_PER_SM = 32
max_blocks = torch.cuda.get_device_properties(device).multi_processor_count * BLOCKS_PER_SM
blocks = max(1, min((n + TPB - 1) // TPB, max_blocks))
```

This keeps launch overhead in check for very large scans (e.g. `N=1B`).

## Reduction and Aggregation Patterns

### Global reduction (Q6-style)

- Accumulate per-thread in a local variable.
- Emit one `cuda.atomic.add` per thread at the end.

```python
local_sum = 0.0
for i in range(idx, n, stride):
    if keep:
        local_sum += value
cuda.atomic.add(out, 0, local_sum)
```

### Small fixed-group aggregation (Q1-style)

- Pre-allocate per-group output vectors (e.g. 6 groups).
- Use `gid` encoding and atomic adds to group slots.

## Data and Type Rules

- Use FP64 (`.double()`) for TPC-H Q1/Q6 arithmetic and comparisons.
- Convert datetime filters to raw integer units based on actual dtype:
  - `datetime64[ns]/[us]/[ms]/[s]`.
- Keep group ids in `int32`.

## Practical Checklist

1. Match API signature with other backends (`weighted_sum`, `tpch_q1`, `tpch_q6`).
2. Keep kernels free of framework-specific extras unless explicitly needed.
3. Validate correctness against cuDF baseline first.
4. Warm up once before timing (Numba JIT compile cost).
5. Benchmark with synchronized timings and report median.

## Common Pitfalls

- Passing CPU tensors into `cuda.as_cuda_array` (must be CUDA tensors).
- Launching uncapped block counts for huge arrays.
- Mixed precision thresholds causing subtle Q6 boundary drift.
- Forgetting to zero accumulators before each run.

## Cross-Reference

- Use `skill_gpu_kernel_optimization` to classify memory-bound vs compute-bound behavior.
- Use `skill_triton_kernel_development` for Triton-specific kernel authoring patterns.
- Use `skill_cuda_kernel_development` for raw `.cu` extension-based kernels.
