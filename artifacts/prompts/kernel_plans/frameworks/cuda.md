<FRAMEWORK>**Framework: `cuda`** — use **only** hand-written CUDA in `.cu` for the hot path, JIT-compiled via **`torch.utils.cpp_extension.load()`**. No Triton, `torch.compile`-only, or Numba.</FRAMEWORK>

<CUDA_GUIDELINES>

1. **Goal — faster same result**
   * Primary objective: **speed up** the reference hot path with correct output (see base.md: classify memory- vs compute-bound).
   * Raw CUDA fits **memory-bound** scans and **compute-bound** numeric kernels when you need explicit control (coalescing, shared-memory reductions, fixed `BLOCK_SIZE`).
   * A common win is **fusion**: one `__global__` kernel for filter → project → aggregate instead of many cuDF/eager passes.
   * Match Triton tactics where applicable: coalesced 1D access, **block-level reduction** then **one global atomic per block** (not per thread).

2. **Layering**
   * Level `core`: public `_query_core(...)` signature fixed; `run_query` verbatim from reference.
   * C++ launcher exposed via pybind may take **extra args** (`date_lo`, `n_elements`, …).
   * Level `full`: `run_query` API fixed; prep + launch may live in `run_query`.

3. **Fused kernel pipeline (memory-bound tactic)**
   1. Coalesced `__restrict__` pointer loads per thread
   2. Predicates in registers
   3. Load expensive columns only when `keep` (branch, not extra HBM for filtered-out rows)
   4. Project in registers (`price * discount`)
   5. Per-thread partial → **`__shared__` block reduce** → **`atomicAdd` once per block** (thread 0)

```cpp
#define BLOCK_SIZE 1024
int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
// ... per-thread my_rev ...
block_revenue[threadIdx.x] = my_rev;
__syncthreads();
for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s)
        block_revenue[threadIdx.x] += block_revenue[threadIdx.x + s];
    __syncthreads();
}
if (threadIdx.x == 0)
    atomicAdd(out_ptr, block_revenue[0]);
```

4. **Critical pitfalls**

| Symptom | Cause | Fix |
|---------|-------|-----|
| Wrong revenue / precision drift | `float` kernel with `float64` columns | Use **`double`** / `torch::kFloat64` for TPC-H decimals; `TORCH_CHECK` dtypes in launcher |
| Slow global atomics | `atomicAdd` per thread | **Block reduce in shared memory**, one `atomicAdd` per block |
| Illegal memory access | Non-contiguous or CPU tensors | `.contiguous()`; move to CUDA in launcher (`tensor.to(kCUDA)`) |
| Wrong filter counts | Date units ≠ reference | Level `core`: **int32 epoch days** — column `astype(int64) // 86400`, bounds `int(pd.to_datetime(s).timestamp() // 86400)` |
| nvcc / link errors | `atomicAdd(double*)` on old arch | Target **sm_60+** (H100: `sm_90`); see `gpus/<gpu>.md` |
| `error: identifier "TORCH_EXTENSION_NAME" is undefined` | Missing PyTorch extension boilerplate | Include `<torch/extension.h>`; end `.cu` with `PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def(...); }` |
| Rebuild every import / name clash | New `load(name=...)` each time | Stable `name="qNN_cuda"` per query; write `.cu` to a **fixed path under one `tempfile.mkdtemp`** at import |
| Validator: `error_extract` | No ` ```python ` fence or truncated output | One ` ```python ` block with the **full** host module + `_CUDA_SOURCE`; shorten prose, not code |
| Compile timeout on first run | nvcc JIT at import | Expected once per process; keep kernels lean; avoid huge headers |

5. **Module layout (required — `_CUDA_SOURCE` + `load()`)**

The validator accepts **one Python module** in a single fence (like Triton’s `_KERNEL_SOURCE`). Do **not** ship a separate `.cu` file on disk in the repo output — embed CUDA in a string and write it at import time (same idea as KernelBench / this repo’s `playground/.../kernels/cuda/` pattern, but inlined for generation).

```python
import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>

#define BLOCK_SIZE 1024

__global__ void my_kernel(...) { ... }

double my_launcher(torch::Tensor a, ...) {
    TORCH_CHECK(a.is_cuda() || true);  // move/contiguous in real code
    ...
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("my_launcher", &my_launcher, "docstring");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="qXX_cuda_")
    cu_path = os.path.join(tmpdir, "_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="qXX_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()  # compile once at import

def _launch_...(tensors...) -> torch.Tensor:
    return torch.tensor(_EXT.my_launcher(...), dtype=torch.float64, device=...)

def _query_core(...) -> torch.Tensor:  # level core
    ...

def run_query(tables: dict[str, cudf.DataFrame], ...) -> ...:
    ...
```

   * **`.cu` content** lives **only** inside `_CUDA_SOURCE` (device kernel + C++ launcher + `PYBIND11_MODULE`).
   * **Host module:** cuDF I/O, `torch.as_tensor(..., dtype=torch.float64)`, launchers, `_query_core` / `run_query`.
   * **`load()`** needs a real filesystem path — write the string to `tempfile` before calling `load(sources=[cu_path])`.
   * Set **`-arch=sm_XX`** from the composed `gpus/<gpu>.md` target (`sm_90` H100, `sm_80` A100, `sm_70` V100).

6. **PyTorch C++ extension contract (KernelBench-style)**
   * **`torch.utils.cpp_extension.load()`** invokes **nvcc** → `.so` → Python module.
   * No separate `functions=` list: bindings are **`PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)`** in the `.cu` file.
   * Launcher returns **`double`** / `torch::Tensor` / `std::vector<torch::Tensor>`; host wraps with `torch.tensor(...)` if needed.
   * Prefer **`torch::Tensor`** arguments so pointers come from `tensor.data_ptr<T>()` after `contiguous()`.
   * Optional: `template<typename scalar_t>` + dispatch on `scalar_type()` for float32/float64 (playground pattern); for TPC-H plans default to **float64** unless reference uses float32.

7. **Reduction strategy**
   * Global agg: single `out` tensor, block shared-memory tree reduce, **one `atomicAdd` per block**.
   * Small fixed groups (e.g. 6): per-group shared accumulators, thread 0 atomics to global group buffers (see `kernel_tpch_q1.cu` in playground).
   * Large/variable `GROUP BY`: one fused pass may not suffice — cuDF prep + CUDA on compacted data, or multi-pass.

8. **Imports (host module):** `os`, `tempfile`, `torch`, `torch.utils.cpp_extension.load`, `cudf`, `pandas` as needed. CUDA includes only inside `_CUDA_SOURCE`.

9. **Forbidden**
   * `@triton.jit`, `torch.compile`-only hot path, Numba.
   * Bare `.cu` path outside the module (validator only ingests the Python fence).
   * Per-thread global atomics for large reductions.

10. **Reply format:** one ` ```python ` fence with the **full** host module (`_CUDA_SOURCE`, `_load_cuda`, launchers, `run_query`). All device code inside the string.

---

**TPC-H Q6** (worked example)

```sql
SELECT sum(l_extendedprice * l_discount) AS revenue
FROM lineitem
WHERE l_shipdate >= DATE '1994-01-01'
  AND l_shipdate < DATE '1995-01-01'
  AND l_discount BETWEEN 0.05 AND 0.07
  AND l_quantity < 24;
```

---

11. **Level `core`**

**Reference Torch Plan (eager `_query_core` — replace with CUDA; `run_query` unchanged):**

```python
def _query_core(
    l_shipdate_days: torch.Tensor,
    l_discount: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
    discount_lo: float,
    discount_hi: float,
    quantity_hi: float,
) -> torch.Tensor:
    mask = (
        (l_shipdate_days >= shipdate_lo_days)
        & (l_shipdate_days < shipdate_hi_days)
        & (l_discount >= discount_lo)
        & (l_discount <= discount_hi)
        & (l_quantity < quantity_hi)
    )
    return torch.sum(l_extendedprice[mask] * l_discount[mask])

# run_query: builds int32 day tensors + fp64 columns, calls _query_core, returns float(res.item())
```

**Generate (`_CUDA_SOURCE` holds device kernel + launcher; host has `_load_cuda` + thin `_query_core`; `run_query` verbatim):**

```python
import os
import tempfile
import torch
import cudf
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>

#define BLOCK_SIZE 1024

__global__ void q6_kernel(
    const double* __restrict__ price_ptr,
    const double* __restrict__ discount_ptr,
    const double* __restrict__ quantity_ptr,
    const int32_t* __restrict__ shipdate_ptr,
    int32_t date_lo,
    int32_t date_hi,
    double disc_lo,
    double disc_hi,
    double qty_hi,
    double* __restrict__ out_ptr,
    int64_t n_elements
) {
    __shared__ double block_revenue[BLOCK_SIZE];
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    double my_rev = 0.0;
    if (idx < n_elements) {
        int32_t sd = shipdate_ptr[idx];
        double disc = discount_ptr[idx];
        double qty = quantity_ptr[idx];
        bool keep = (sd >= date_lo) && (sd < date_hi)
                 && (disc >= disc_lo) && (disc <= disc_hi)
                 && (qty < qty_hi);
        if (keep)
            my_rev = price_ptr[idx] * disc;
    }
    block_revenue[threadIdx.x] = my_rev;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s)
            block_revenue[threadIdx.x] += block_revenue[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0)
        atomicAdd(out_ptr, block_revenue[0]);
}

double q6_launcher(
    torch::Tensor price,
    torch::Tensor discount,
    torch::Tensor quantity,
    torch::Tensor shipdate_days,
    int32_t date_lo,
    int32_t date_hi,
    double disc_lo,
    double disc_hi,
    double qty_hi
) {
    TORCH_CHECK(price.scalar_type() == torch::kFloat64);
    if (!price.is_cuda()) price = price.cuda();
    if (!discount.is_cuda()) discount = discount.cuda();
    if (!quantity.is_cuda()) quantity = quantity.cuda();
    if (!shipdate_days.is_cuda()) shipdate_days = shipdate_days.cuda();
    price = price.contiguous();
    discount = discount.contiguous();
    quantity = quantity.contiguous();
    shipdate_days = shipdate_days.contiguous();
    int64_t n = price.numel();
    auto out = torch::zeros({1}, price.options());
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    q6_kernel<<<blocks, BLOCK_SIZE>>>(
        price.data_ptr<double>(),
        discount.data_ptr<double>(),
        quantity.data_ptr<double>(),
        shipdate_days.data_ptr<int32_t>(),
        date_lo, date_hi, disc_lo, disc_hi, qty_hi,
        out.data_ptr<double>(), n
    );
    return out.item<double>();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q6_launcher", &q6_launcher, "TPC-H Q6 revenue (CUDA)");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q6_cuda_")
    cu_path = os.path.join(tmpdir, "_q6_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q6_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()

def _launch_q6(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_quantity: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
    discount_lo: float,
    discount_hi: float,
    quantity_hi: float,
) -> torch.Tensor:
    rev = _EXT.q6_launcher(
        l_extendedprice, l_discount, l_quantity, l_shipdate_days,
        shipdate_lo_days, shipdate_hi_days,
        discount_lo, discount_hi, quantity_hi,
    )
    return torch.tensor(rev, dtype=torch.float64, device=l_extendedprice.device)

def _query_core(
    l_shipdate_days: torch.Tensor,
    l_discount: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
    discount_lo: float,
    discount_hi: float,
    quantity_hi: float,
) -> torch.Tensor:
    return _launch_q6(
        l_extendedprice, l_discount, l_quantity, l_shipdate_days,
        shipdate_lo_days, shipdate_hi_days, discount_lo, discount_hi, quantity_hi,
    )

# run_query: copy verbatim from reference
```

---

12. **Level `full`**

Same shipdate rule as reference: **int32 days since epoch** for the column and for `shipdate_lo` / `shipdate_hi` bounds.

**Reference API (must preserve):**

```python
def run_query(
    tables: dict[str, cudf.DataFrame],
    shipdate_lo: str = "1994-01-01",
    shipdate_hi: str = "1995-01-01",
    discount_lo: float = 0.05,
    discount_hi: float = 0.07,
    quantity_hi: float = 24.0,
) -> float: ...
```

**Generate (`_CUDA_SOURCE` + `_load_cuda`; `run_query` tensorizes then launches):**

```python
import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

# _CUDA_SOURCE: same q6_kernel + q6_launcher + PYBIND11_MODULE as level core

def _load_cuda():
    ...

_EXT = _load_cuda()

def run_query(
    tables: dict[str, cudf.DataFrame],
    shipdate_lo: str = "1994-01-01",
    shipdate_hi: str = "1995-01-01",
    discount_lo: float = 0.05,
    discount_hi: float = 0.07,
    quantity_hi: float = 24.0,
) -> float:
    df = tables["lineitem"]
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)
    price = torch.as_tensor(df["l_extendedprice"].to_cupy(), dtype=torch.float64)
    discount = torch.as_tensor(df["l_discount"].to_cupy(), dtype=torch.float64)
    quantity = torch.as_tensor(df["l_quantity"].to_cupy(), dtype=torch.float64)
    shipdate_days = torch.as_tensor(
        ((df["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    rev = _EXT.q6_launcher(
        price, discount, quantity, shipdate_days,
        shipdate_lo_days, shipdate_hi_days,
        discount_lo, discount_hi, quantity_hi,
    )
    return float(rev)
```

> **Reply format:** one ` ```python ... ``` ` fence with the full host module; all device code inside `_CUDA_SOURCE` + `load()` (see §5). Set `-arch` from the composed GPU prompt.

</CUDA_GUIDELINES>
