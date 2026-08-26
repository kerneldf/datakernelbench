---
name: triton-kernel-development
description: Write fused Triton GPU kernels for DataFrame query acceleration (filter, project, aggregate). Covers kernel design, autotune pitfalls, type safety, and benchmarking against cuDF. Use when writing Triton kernels, fusing DataFrame operations, or optimizing GPU query execution.
---

# Writing Fused Triton Kernels for DataFrame Queries

Guide for developing Triton kernels that fuse multiple DataFrame operations
(filter, project, aggregate) into a single GPU pass, replacing multi-launch
cuDF workflows.

## When Fusion Pays Off

Fusion is most effective when the query has:
- **Multiple filter predicates** (each would be a separate cuDF boolean kernel)
- **Low selectivity** (few rows pass -- conditional loads save bandwidth)
- **Simple projections** (element-wise math on qualifying rows)
- **Global or small-group aggregation** (reduction fits in shared memory / atomics)

Typical pattern: `Filter -> Project -> Aggregate` (e.g. TPC-H Q6).

## Kernel Architecture

### Grid-stride pattern

```python
pid = tl.program_id(0)
offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
mask = offs < n_elements
```

Each program (thread block) handles `BLOCK_SIZE` consecutive rows.
Use `triton.cdiv(n, BLOCK_SIZE)` blocks in the grid.

### Fused pipeline inside each block

```
1. Load filter columns  (tl.load with mask, safe `other` defaults)
2. Evaluate predicates   (register-level bitwise ops -- no memory traffic)
3. Conditional load      (load expensive columns only for qualifying rows)
4. Project               (compute derived values in registers)
5. Reduce + accumulate   (tl.sum -> tl.atomic_add to global accumulator)
```

### Reduction strategy

- **Global aggregation (no GROUP BY):** single output accumulator,
  one `tl.atomic_add` per block.
- **Small fixed groups (e.g. 6 groups in TPC-H Q1):** per-group accumulators,
  `tl.static_range` loop with masked `tl.sum` + `tl.atomic_add`.
- **Large / variable groups:** consider a two-pass approach or cuDF fallback.

---

## Critical Pitfalls (Ranked by Severity)

### 1. Float scalar type inference -- SILENT WRONG RESULTS

**The bug:** Triton infers Python `float` as **fp32**. When comparing an fp64
column against an fp32 scalar, boundary values are silently excluded because
`float32(0.05) != float64(0.05)` (different IEEE 754 rounding).

```
float64(0.05) = 0.050000000000000000...
float32(0.05) = 0.050000000745058...   <-- slightly LARGER
```

So `discount >= 0.05` (fp64 column vs fp32 scalar) is **False** for rows
where discount is exactly 0.05 in fp64. This causes ~28% revenue loss in
TPC-H Q6 (all discount=0.05 rows excluded).

**`np.float64()` does NOT fix this** -- it is a subclass of Python `float`,
so Triton still infers fp32.

**Fix:** Pass float thresholds via a **float64 tensor** and `tl.load` them
inside the kernel:

```python
# Host side -- pack into a float64 tensor
thresh = torch.tensor([disc_lo, disc_hi, qty_hi],
                      dtype=torch.float64, device="cuda")

# Kernel side -- load guarantees fp64 (dtype comes from the tensor)
disc_lo = tl.load(thresh_ptr)
disc_hi = tl.load(thresh_ptr + 1)
qty_hi  = tl.load(thresh_ptr + 2)
```

**Rule of thumb:** Never pass Python `float` scalars that will be compared
against fp64 tensor data. Always use a typed tensor + `tl.load`.

### 2. Autotune + atomic accumulation -- INFLATED RESULTS

**The bug:** `@triton.autotune` runs the kernel multiple times (once per
config). If the kernel uses `tl.atomic_add` into an output accumulator,
each trial adds to the same tensor, producing a garbage (hugely inflated)
result.

**Fix:** Add `reset_to_zero` to the autotune decorator:

```python
@triton.autotune(
    configs=[...],
    key=["n_elements"],
    reset_to_zero=["out_ptr"],   # <-- zero before each autotune trial
)
```

**Rule:** Any kernel argument that receives `tl.atomic_add` (or any
in-place accumulation) MUST appear in `reset_to_zero`.

### 3. Module double-loading -- DUPLICATE AUTOTUNING

**The bug:** If a kernel file is loaded twice under different module names
(e.g. `import kernel_foo` AND `load_kernels()` which uses
`_ff_kernel_.kernel_foo`), two separate Triton JIT objects are created.
Each triggers its own autotuning, wasting time and potentially giving
different corrupted results.

**Fix:** Use a single import path. After `load_kernels()`, access the
function from the already-loaded module:

```python
load_kernels(str(KERNELS_DIR))
tpch_q6_direct = sys.modules["_ff_kernel_.kernel_tpch_q6"].tpch_q6_direct
```

### 4. Datetime comparison -- TYPE UNIT MISMATCH

cuDF stores datetime columns as raw integers (ns, us, ms, or s). The
unit varies by source. Always check `str(df["col"].dtype)` and convert
scalar dates to the same unit:

```python
_NS_PER_UNIT = {
    "datetime64[ns]": 1,
    "datetime64[us]": 1_000,
    "datetime64[ms]": 1_000_000,
    "datetime64[s]":  1_000_000_000,
}

def _date_to_raw(date_str, dtype_str):
    ns_per_unit = _NS_PER_UNIT.get(dtype_str, 1)
    return pd.Timestamp(date_str).value // ns_per_unit
```

Date thresholds are int64 scalars -- safe to pass directly (no fp32 issue).

---

## Autotune Configuration

Good starting configs for H100 (SM 9.0):

```python
configs=[
    triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
    for bs in [1024, 2048, 4096, 8192]
    for w in [4, 8]
    for s in [2, 4]
]
```

- **BLOCK_SIZE:** Larger blocks amortize launch overhead and improve
  memory coalescing. 4096-8192 often wins for scan-heavy queries.
- **num_warps:** 4-8 for memory-bound kernels. More warps help hide
  memory latency.
- **num_stages:** 2-4 for software pipelining of async loads.
- **key:** Use `["n_elements"]` so the autotuner re-tunes when data
  size changes (e.g. SF=1 vs SF=10).

---

## Out-of-Bounds Safety

Choose `other` defaults for `tl.load` so that out-of-bounds lanes fail
at least one predicate:

```python
# date_hi fails: (date_hi < date_hi) = False
shipdate = tl.load(shipdate_ptr + offs, mask=mask, other=date_hi)
# 0.0 fails:     (0.0 >= 0.05)       = False
discount = tl.load(discount_ptr + offs, mask=mask, other=0.0)
# qty_hi fails:  (qty_hi < qty_hi)    = False
quantity = tl.load(quantity_ptr + offs, mask=mask, other=qty_hi)
```

Also include `mask &` in the predicate as a belt-and-suspenders guard.

---

## Bandwidth Optimization

For queries with low selectivity (Q6: ~1-2% of rows pass), load
expensive columns ONLY for qualifying rows:

```python
# 3 filter columns loaded for ALL rows (needed for predicate evaluation)
# price loaded ONLY for the ~1-2% that pass -- saves ~98% of bandwidth
price = tl.load(price_ptr + offs, mask=keep, other=0.0)
```

This is the primary speedup source for selective queries.

---

## Benchmarking Checklist

1. **Warmup:** First kernel call includes JIT + autotuning (seconds).
   Always run a warmup call before `%%timeit`.
2. **Correctness first:** Compare against cuDF baseline. Assert
   `abs(fused - baseline) < tolerance` before benchmarking.
3. **Multiple scale factors:** Test at SF=1 (6M rows) and SF=10 (60M
   rows) to verify scaling behavior.
4. **Use `%%timeit -n 1 -r 5`:** 5 runs, report mean +/- std. The
   `-n 1` avoids re-running within a single timing loop (important for
   kernels with side effects).
5. **Report speedup:** `cudf_time / fused_time` for each SF.

---

## Template: Fused Filter-Project-Aggregate Kernel

```python
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["out_ptr"],  # REQUIRED for atomic accumulation
)
@triton.jit
def _fused_kernel(
    col_a_ptr, col_b_ptr, col_c_ptr,  # data columns (fp64 tensors)
    thresh_ptr,                        # float thresholds (fp64 tensor)
    out_ptr,                           # accumulator (fp64 tensor, 1 elem)
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    # Load float thresholds (guaranteed fp64)
    lo = tl.load(thresh_ptr)
    hi = tl.load(thresh_ptr + 1)

    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # Load + filter
    a = tl.load(col_a_ptr + offs, mask=mask, other=0.0)
    keep = mask & (a >= lo) & (a <= hi)

    # Conditional load + project
    b = tl.load(col_b_ptr + offs, mask=keep, other=0.0)
    result = tl.where(keep, a * b, 0.0)

    # Reduce + accumulate
    tl.atomic_add(out_ptr, tl.sum(result))
```

Host launcher:
```python
def run_fused(df, lo, hi):
    a = torch.as_tensor(df["col_a"]).double()
    b = torch.as_tensor(df["col_b"]).double()
    out = torch.zeros(1, dtype=torch.float64, device=a.device)
    thresh = torch.tensor([lo, hi], dtype=torch.float64, device=a.device)

    grid = lambda meta: (triton.cdiv(len(df), meta["BLOCK_SIZE"]),)
    _fused_kernel[grid](a, b, None, thresh, out, len(df))
    return out.item()
```

---

## Quick Reference: What Goes Wrong and How

| Symptom | Cause | Fix |
|---------|-------|-----|
| Result inflated 10-1000x | Autotune accumulation | `reset_to_zero=["out_ptr"]` |
| Result ~72% of expected | fp32 scalar excludes boundary | Pass thresholds via fp64 tensor |
| Two different wrong results | Module loaded twice | Single import path |
| All rows filtered out (result=0) | Datetime unit mismatch | Check `str(dtype)`, use `_NS_PER_UNIT` |
| Slow first run (~2-5s) | Triton JIT + autotune | Expected; warmup before benchmarking |

---

## Cross-Reference

For **memory-bound vs compute-bound** classification and optimization tactics (arithmetic intensity, ridge point, coalescing, tiling), use **skill_gpu_kernel_optimization**. That skill is generic (applies to Triton and CUDA); use this skill for Triton-specific implementation (grid-stride, `tl.load`, `reset_to_zero`, fp64 tensors, benchmarking).
