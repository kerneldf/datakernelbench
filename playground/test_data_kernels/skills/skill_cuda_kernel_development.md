---
name: cuda-kernel-development
description: Raw CUDA kernel development: .cu + .py per query, torch.utils.cpp_extension.load(), PYBIND11_MODULE, block reduction for atomics, -arch for H100. Use when adding or refactoring CUDA kernels in kernels/cuda/ or comparing with Triton.
---

# Raw CUDA Kernel Development

This skill covers how **raw CUDA** (`.cu` files) is compiled and exposed to Python in this repo: `torch.utils.cpp_extension.load()`, one extension per kernel, and the recommended `kernels/cuda/` structure.

---

## 1. Core Mechanism -- PyTorch C++ Extension Load

Raw CUDA is not compiled ahead of time to a standalone binary. The package uses PyTorch's **`torch.utils.cpp_extension.load()`** to JIT-compile `.cu` sources into a shared library (`.so`) and load it as a Python module.

**Flow:**

1. **Python calls `load()`** -- e.g. from `kernel_weighted_sum.py`, with `sources=[str(_dir / "kernel_weighted_sum.cu")]`.
2. **PyTorch invokes nvcc** -- compiles the `.cu` (and any `.cpp`) into a `.so`.
3. **Python binding** -- The `.cu` file defines **`PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)`** and **`m.def("weighted_sum", &weighted_sum, ...)`**, so the compiled C++ function is callable as `_ext.weighted_sum(...)` from Python.

So: **`.cu` file -> load() -> nvcc -> .so -> pybind11 -> Python callable**. No `functions` parameter: bindings are defined in the source with `PYBIND11_MODULE`.

---

## 2. This Repo: `kernels/cuda/` Structure

Raw CUDA lives under **`playground/test_data_kernels/kernels/cuda/`**. Two self-contained files per query; each `.py` loads its own `.cu`.

### 2.1 Directory layout

```
kernels/cuda/
|- __init__.py              # Re-export only (no load)
|- kernel_weighted_sum.cu   # Device kernel + C++ launcher + PYBIND11_MODULE
|- kernel_weighted_sum.py   # load(.cu) + weighted_sum(col_a, col_b, w1, w2)
|- kernel_tpch_q6.cu
|- kernel_tpch_q6.py
|- kernel_tpch_q1.cu
`- kernel_tpch_q1.py
```

- **Per-query pair:** `kernel_<name>.cu` + `kernel_<name>.py` -- one CUDA kernel and its Python API.
- **No shared C++:** Each `.cu` is a full compilation unit (kernel + launcher + `PYBIND11_MODULE` at the end).
- **Package:** `__init__.py` only imports and re-exports; it does not call `load()`.

### 2.2 Self-contained `.cu` (kernel + launcher + module)

Each `.cu` includes the device kernel, the C++ wrapper that launches it, and the pybind11 module so **one** `load(sources=[this_file.cu])` is enough.

```cpp
#include <torch/extension.h>
#define BLOCK_SIZE 1024

__global__ void weighted_sum_kernel(...) { ... }

torch::Tensor weighted_sum(torch::Tensor a, torch::Tensor b, double w1, double w2) {
    // ... launch kernel, return out
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("weighted_sum", &weighted_sum, "Weighted sum out = a*w1 + b*w2 (CUDA)");
}
```

### 2.3 Self-contained `.py` (load + Python API)

Each `kernel_*.py` calls `load()` for its own `.cu`, then exposes the Python API.

```python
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
    t_a = torch.as_tensor(col_a, device="cuda", dtype=torch.float64)
    t_b = torch.as_tensor(col_b, device="cuda", dtype=torch.float64)
    return _ext.weighted_sum(t_a, t_b, w1, w2)
```

**`-arch=sm_90`** targets H100 (compute capability 9.0). Use `sm_70` for V100, `sm_80` for A100.

### 2.4 Package init: `__init__.py`

Only re-export; no extension loading.

```python
from .kernel_weighted_sum import weighted_sum
from .kernel_tpch_q6 import tpch_q6
from .kernel_tpch_q1 import tpch_q1

__all__ = ["weighted_sum", "tpch_q6", "tpch_q1"]
```

To add a new kernel: add `kernel_<name>.cu` (kernel + launcher + `PYBIND11_MODULE`) and `kernel_<name>.py` (with `load()` and the Python wrapper), then import and re-export in `__init__.py`.

---

## 3. CUDA vs Triton in This Repo

| Aspect | Triton (`kernels/triton/`) | Raw CUDA (`kernels/cuda/`) |
|--------|-----------------------------|----------------------------|
| **Source** | Python `@triton.jit` | Hand-written `kernel_*.cu` + `kernel_*.py` |
| **Compilation** | Triton JIT -> GPU code | `load()` -> nvcc -> .so |
| **Python interface** | Launcher calls `kernel[grid](...)` | Each kernel_*.py loads its .cu and exposes one function |
| **Loading** | `load_kernels(path)` / import | Each `kernel_*.py` calls `load()` for its `.cu` |

For reductions (e.g. TPC-H Q1, Q6), match Triton's pattern: **block-level reduction in shared memory**, then **one global atomic per block** (not per thread), to avoid global atomic contention.

---

## 4. When to Use This Skill

- **Adding or refactoring raw CUDA** in this repo: follow the `kernels/cuda/` structure (two self-contained files per query; each `.py` loads its own `.cu`; `__init__.py` only re-exports).
- **Comparing CUDA vs Triton:** layout, load vs JIT, block reduction for atomics.
- **Targeting a specific GPU:** set `-arch=sm_XX` in `extra_cuda_cflags` (e.g. `sm_90` for H100).
