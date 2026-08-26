<FRAMEWORK>**Framework: `pytorch`** — use **only** `torch.compile` on tensor hot paths. No Triton, CUDA, or Numba.</FRAMEWORK>

<PYTORCH_GUIDELINES>

1. **Goal — faster same result**
   * Primary objective: speed up the reference hot path (see base.md). **`torch.compile`** on the tensor hot path is the default tactic: first call compiles; then low overhead vs eager.
   * Never compile `run_query` (cuDF is not compilable).

```python
def _lazy_compile(fn):
    compiled = [None]
    def wrapper(*args, **kwargs):
        if compiled[0] is None:
            compiled[0] = torch.compile(fn)
        return compiled[0](*args, **kwargs)
    return wrapper
```

2. **Hot-path rules**
   * Vectorized ops only: masks, `torch.where`, `sum`, `scatter_add_`, `argsort` — no Python loops over rows; no `.item()` inside the hot path.

3. **Layering**
   * Level `core`: replace `_query_core` only; `run_query` verbatim from reference.
   * Level `full`: rewrite prep + hot path; keep `run_query` parameter names/defaults/return type.
   * Private helpers (`_query_core_impl`, compile wrappers) may take extra kwargs with **defaults**.

4. **Framework-only hot path**
   * Optimize with **`torch.compile`** wrappers only — do not add `@triton.jit`, CUDA kernels, or Numba.
   * Do not skip compile on the tensor region; cuDF prep stays eager in `run_query`.

5. **Output format**
   * Reply with **one** ` ```python ` fence containing the complete module (same pattern as baseline torch plans).
   * No explanatory prose outside the fence; no `tempfile` / `importlib` / writing `.py` files at runtime.

---

**TPC-H Q6** (used below as the worked example)

```sql
SELECT sum(l_extendedprice * l_discount) AS revenue
FROM lineitem
WHERE l_shipdate >= DATE '1994-01-01'
  AND l_shipdate < DATE '1995-01-01'
  AND l_discount BETWEEN 0.05 AND 0.07
  AND l_quantity < 24;
```

---

5. **Level `core`**

**Reference Torch Plan (keep `run_query`; replace `_query_core` only):**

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

# run_query: unchanged — loads lineitem, builds int32 day tensors + fp64 cols, calls _query_core, returns float
```

**Generate (optimized `_query_core` + same `run_query`):**

```python
def _query_core_impl(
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
    """Strategy: one boolean mask + sum in a torch.compile region (fewer eager kernels)."""
    mask = (
        (l_shipdate_days >= shipdate_lo_days)
        & (l_shipdate_days < shipdate_hi_days)
        & (l_discount >= discount_lo)
        & (l_discount <= discount_hi)
        & (l_quantity < quantity_hi)
    )
    return torch.sum(l_extendedprice[mask] * l_discount[mask])

@_lazy_compile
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
    return _query_core_impl(
        l_shipdate_days, l_discount, l_quantity, l_extendedprice,
        shipdate_lo_days, shipdate_hi_days, discount_lo, discount_hi, quantity_hi,
    )

# run_query: copy verbatim from reference
```

---

6. **Level `full`**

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

**Generate (prep in `run_query` + compiled fused scan):**

```python
import torch
import cudf
import pandas as pd

_NS_PER_UNIT = {
    "datetime64[s]": 1_000_000_000,
    "datetime64[ms]": 1_000_000,
    "datetime64[us]": 1_000,
    "datetime64[ns]": 1,
}

def _date_to_raw(date_str: str, dtype_str: str) -> int:
    """Match l_shipdate column resolution (check str(dtype) before comparing)."""
    return pd.Timestamp(date_str).value // _NS_PER_UNIT.get(dtype_str, 1_000_000_000)

def _q6_impl(
    price: torch.Tensor,
    discount: torch.Tensor,
    quantity: torch.Tensor,
    shipdate: torch.Tensor,
    date_lo: int,
    date_hi: int,
    disc_lo: float,
    disc_hi: float,
    qty_hi: float,
) -> torch.Tensor:
    """Strategy: tensorize lineitem once, filter+agg in one compiled region."""
    mask = (
        (shipdate >= date_lo) & (shipdate < date_hi)
        & (discount >= disc_lo) & (discount <= disc_hi)
        & (quantity < qty_hi)
    )
    return (price[mask] * discount[mask]).sum()

@_lazy_compile
def _q6_compiled(price, discount, quantity, shipdate, date_lo, date_hi, disc_lo, disc_hi, qty_hi):
    return _q6_impl(price, discount, quantity, shipdate, date_lo, date_hi, disc_lo, disc_hi, qty_hi)

def run_query(
    tables: dict[str, cudf.DataFrame],
    shipdate_lo: str = "1994-01-01",
    shipdate_hi: str = "1995-01-01",
    discount_lo: float = 0.05,
    discount_hi: float = 0.07,
    quantity_hi: float = 24.0,
) -> float:
    """
    SQL: SELECT sum(l_extendedprice * l_discount) AS revenue FROM lineitem
         WHERE l_shipdate >= DATE '1994-01-01' AND l_shipdate < DATE '1995-01-01'
         AND l_discount BETWEEN 0.05 AND 0.07 AND l_quantity < 24;
    Description: cuDF loads lineitem; hot path is torch.compile filter+sum on GPU tensors.
    Params: shipdate_lo, shipdate_hi, discount_lo, discount_hi, quantity_hi.
    """
    df = tables["lineitem"]
    dtype_str = str(df["l_shipdate"].dtype)
    price = torch.as_tensor(df["l_extendedprice"].to_cupy(), dtype=torch.float64)
    discount = torch.as_tensor(df["l_discount"].to_cupy(), dtype=torch.float64)
    quantity = torch.as_tensor(df["l_quantity"].to_cupy(), dtype=torch.float64)
    shipdate = torch.as_tensor(df["l_shipdate"].astype("int64").to_cupy())
    return float(_q6_compiled(
        price, discount, quantity, shipdate,
        _date_to_raw(shipdate_lo, dtype_str), _date_to_raw(shipdate_hi, dtype_str),
        discount_lo, discount_hi, quantity_hi,
    ).item())
```

> **Warning (full):** Shipdate compares must use the same units as `shipdate` tensor. Wrong `datetime64` resolution → silent wrong filters. If unsure, keep the reference `int32` epoch-day encoding from level `core`.

> **Reply format:** your message must be exactly one ` ```python ... ``` ` block like the example above — complete imports through `run_query`. Truncated or fence-less replies fail validation.

</PYTORCH_GUIDELINES>
