<FRAMEWORK>**Framework: `triton`** — use **only** Triton fused `@triton.jit` kernels for the hot path. No `torch.compile`-only fallback.</FRAMEWORK>

<TRITON_GUIDELINES>

1. **Goal — faster same result**
   * Primary objective: **speed up** the reference hot path with correct output (see base.md: classify memory- vs compute-bound).
   * Triton fits **memory-bound** scans well. A common win is **fusion**: one `@triton.jit` launch for filter → project → aggregate instead of many cuDF/eager passes.
   * Fusion helps most when: several predicates, **low selectivity**, simple projection, global or small fixed group reduce.

2. **Layering**
   * Level `core`: public `_query_core(...)` signature fixed; `run_query` verbatim from reference.
   * `@triton.jit` / launchers may use **extra args** (`thresh_ptr`, `out_ptr`, `n_elements`, `BLOCK_SIZE: tl.constexpr`, …).
   * Level `full`: `run_query` API fixed; prep + launch may live in `run_query`.

3. **Fused kernel pipeline (memory-bound tactic)**
   1. `tl.load` filter columns (`mask`, safe `other` so OOB lanes fail predicates)
   2. Predicates in registers (no extra HBM traffic)
   3. Conditional load of expensive columns (`mask=keep`) when selectivity is low
   4. Project in registers
   5. `tl.sum` → `tl.atomic_add` for global agg

```python
pid = tl.program_id(0)
offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
mask = offs < n_elements
grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
```

4. **Critical pitfalls**

| Symptom | Cause | Fix |
|---------|-------|-----|
| Wrong agg total / precision drift | Python `float` inferred as **fp32** vs fp64 column | Pack thresholds in **`torch.float64` tensor**; `tl.load(thresh_ptr)` in kernel (`np.float64` does **not** help) |
| Inflated sum (10–1000×) | `@triton.autotune` + `tl.atomic_add` without reset | `reset_to_zero=["out_ptr"]` on autotune |
| All rows filtered out | Date bounds ≠ column encoding | Use **int32 epoch days**: column `astype(int64) // 86400`; bounds `int(pd.to_datetime(s).timestamp() // 86400)` |
| OOB lanes pass filter | Bad `other` in `tl.load` | `other` must fail at least one predicate; use `keep = mask & (...)` |
| `Scalar … out of range for type int64` | Large uint64 constant in kernel source | Pass big mixers as **kernel scalar args** from host (`int(np.uint64(0x…))`), or use **`tl.uint64`** — no literals > 2⁶³−1 in `@triton.jit` |
| `CompilationError` / branch dtype mismatch | Python `if` on runtime tl values inside kernel | Use lane **`mask`** + **`tl.where`**; no Python `if` on tl scalars; init accumulators in final dtype |
| `atomic_cas() … unexpected keyword argument 'mask'` | Masked / vectorized `tl.atomic_cas` | **`tl.atomic_cas` has no `mask`** — one lane per call; use `tl.static_range` scalar loops or host-side tables |
| Correct but too slow | Too many launches / heavy probes before correctness is stable | Start with a **simple fused scan/reduce**; optimize after correctness passes |
| `@jit functions should be defined in a Python file` | `@triton.jit` defined directly in host module (validator uses exec/temp load) | Put **every** `@triton.jit` inside `_KERNEL_SOURCE`, write to disk with `tempfile`, load via `importlib.util.spec_from_file_location` + `linecache.checkcache` |
| Validator: `error_extract` | No ` ```python ` fence or truncated output | One ` ```python ` block with the full module; shorten prose, not code |

5. **Module layout (required — `_KERNEL_SOURCE` loader)**

Triton JIT needs real on-disk source. **Never** put `@triton.jit` directly in the host module body.

```python
import os
import tempfile
import importlib.util
import linecache
import torch
import cudf
import pandas as pd

_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.jit
def _my_kernel(..., BLOCK_SIZE: tl.constexpr):
    ...
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="qXX_triton_")
    path = os.path.join(tmpdir, "_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()  # module import: kernels ready before run_query

def _launch_...(tensors...) -> torch.Tensor:
    _K._my_kernel[grid](...)

def _query_core(...) -> torch.Tensor:  # level core
    return _launch_(...)

def run_query(tables: dict[str, cudf.DataFrame], ...) -> ...:
    ...
```

   * All `@triton.jit` / `@triton.autotune` decorators live **only** inside `_KERNEL_SOURCE`.
   * Host module: cuDF I/O, tensor prep, launchers, `_query_core` / `run_query`.
   * Include `import triton` / `tl` inside the string **and** in the host module if launchers need `triton.cdiv`.

6. **Autotune defaults (H100-friendly)**

```python
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["out_ptr"],  # required when using tl.atomic_add
)
```

7. **Reduction strategy**
   * Global agg (no `GROUP BY`): one `out_ptr`, `tl.atomic_add` per block.
   * Small fixed groups (e.g. 6): per-group accumulators + `tl.static_range`.
   * Large/variable `GROUP BY`: a single fused pass may not be enough — use cuDF, multi-pass, or hybrid; still aim for less HBM traffic per row.

8. **Imports (host module):** `os`, `tempfile`, `importlib.util`, `linecache`, `torch`, `cudf`, `pandas` as needed. Triton imports go **inside** `_KERNEL_SOURCE`.

9. **Reply format:** one ` ```python ` fence with the **full** host module (`_KERNEL_SOURCE`, `_load_kernels`, launchers, `run_query`). Kernels must not be bare `@triton.jit` in the host body.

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

8. **Level `core`**

**Reference Torch Plan (eager `_query_core` — replace with Triton; `run_query` unchanged):**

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

**Generate (`_KERNEL_SOURCE` holds `_q6_kernel`; host has launcher + thin `_query_core`; `run_query` verbatim):**

```python
import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf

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
def _q6_kernel(
    price_ptr, discount_ptr, quantity_ptr, shipdate_ptr,
    date_lo, date_hi, thresh_ptr, out_ptr, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    disc_lo = tl.load(thresh_ptr)
    disc_hi = tl.load(thresh_ptr + 1)
    qty_hi = tl.load(thresh_ptr + 2)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    shipdate = tl.load(shipdate_ptr + offs, mask=mask, other=date_hi)
    discount = tl.load(discount_ptr + offs, mask=mask, other=0.0)
    quantity = tl.load(quantity_ptr + offs, mask=mask, other=qty_hi)
    keep = (
        mask
        & (shipdate >= date_lo) & (shipdate < date_hi)
        & (discount >= disc_lo) & (discount <= disc_hi)
        & (quantity < qty_hi)
    )
    price = tl.load(price_ptr + offs, mask=keep, other=0.0)
    tl.atomic_add(out_ptr, tl.sum(tl.where(keep, price * discount, 0.0)))
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q6_triton_")
    path = os.path.join(tmpdir, "_q6_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q6_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()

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
    n = l_extendedprice.numel()
    out = torch.zeros(1, dtype=torch.float64, device=l_extendedprice.device)
    thresh = torch.tensor(
        [discount_lo, discount_hi, quantity_hi],
        dtype=torch.float64, device=l_extendedprice.device,
    )
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q6_kernel[grid](
        l_extendedprice, l_discount, l_quantity, l_shipdate_days,
        shipdate_lo_days, shipdate_hi_days, thresh, out, n,
    )
    return out.squeeze(0)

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

9. **Level `full`**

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

**Generate (`_KERNEL_SOURCE` + `_load_kernels`; `run_query` tensorizes then launches):**

```python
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
def _q6_kernel(
    price_ptr, discount_ptr, quantity_ptr, shipdate_ptr,
    date_lo, date_hi, thresh_ptr, out_ptr, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    disc_lo = tl.load(thresh_ptr)
    disc_hi = tl.load(thresh_ptr + 1)
    qty_hi = tl.load(thresh_ptr + 2)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    shipdate = tl.load(shipdate_ptr + offs, mask=mask, other=date_hi)
    discount = tl.load(discount_ptr + offs, mask=mask, other=0.0)
    quantity = tl.load(quantity_ptr + offs, mask=mask, other=qty_hi)
    keep = (
        mask
        & (shipdate >= date_lo) & (shipdate < date_hi)
        & (discount >= disc_lo) & (discount <= disc_hi)
        & (quantity < qty_hi)
    )
    price = tl.load(price_ptr + offs, mask=keep, other=0.0)
    tl.atomic_add(out_ptr, tl.sum(tl.where(keep, price * discount, 0.0)))
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q6_triton_")
    path = os.path.join(tmpdir, "_q6_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q6_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()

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
    n = price.numel()
    out = torch.zeros(1, dtype=torch.float64, device=price.device)
    thresh = torch.tensor(
        [discount_lo, discount_hi, quantity_hi],
        dtype=torch.float64, device=price.device,
    )
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q6_kernel[grid](
        price, discount, quantity, shipdate_days,
        shipdate_lo_days, shipdate_hi_days, thresh, out, n,
    )
    return float(out.item())
```

> **Reply format:** one ` ```python ... ``` ` fence with the full host module; all `@triton.jit` kernels inside `_KERNEL_SOURCE` + tempfile loader (see §5).

</TRITON_GUIDELINES>
