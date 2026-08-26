---
name: gpu-kernel-optimization
description: Generic GPU kernel optimization: arithmetic intensity, ridge point, memory hierarchy, and diagnostic-to-optimization loop (memory-bound vs compute-bound). Applies to any GPU kernel (Triton, CUDA, etc.). Use when classifying bottlenecks and choosing tactics for H100/A100.
---

# Generic GPU Kernel Optimization Guide

This document provides a **deterministic framework** for performance evaluation and refinement of GPU kernels. It applies to any implementation (Triton, raw CUDA, etc.) and bridges high-level reasoning with hardware limits.

---

## 1. Core Concepts: The Hardware Ground Truth

To optimize effectively, reason from the relationship between a kernel's logic and the underlying hardware limits.

### A. Arithmetic Intensity (\(I\))

**Definition:** The ratio of total floating-point operations (work) to the total bytes of data transferred from global memory.

- **Formula:** \(I = \frac{\text{FLOPs}}{\text{Bytes transferred}}\) (units: FLOP/byte).
- **Example (FP32 on H100):** If a kernel performs 4 additions/multiplications but must read 32 bytes of data (8 FP32 values), then \(I = 4/32 = 0.125\) FLOP/byte.

### B. The Ridge Point (\(\beta\))

**Definition:** The hardware's "balance point" where memory bandwidth and compute throughput are perfectly matched. Expressed in the same units as arithmetic intensity (FLOP/byte).

- **Formula:** \(\beta = \frac{\text{Peak compute (FLOP/s)}}{\text{Peak memory bandwidth (B/s)}}\).
- **A100 (FP64):** \(\beta \approx 10\) FLOP/byte (e.g. ~19.5 TFLOPS / ~2 TB/s).
- **H100 (FP64):** \(\beta \approx 20\) FLOP/byte (e.g. ~67 TFLOPS / ~3.35 TB/s).

**Decision logic:**

- **Memory-bound (\(I < \beta\)):** The kernel is limited by how fast data can be fetched from HBM. Optimize for bandwidth and coalescing.
- **Compute-bound (\(I > \beta\)):** The kernel is limited by the speed of the SIMD units. Optimize for occupancy and instruction throughput.

### C. Memory Hierarchy (The Speed/Size Pyramid)

Optimizing GPU kernels means moving data up this hierarchy to minimize slow HBM trips:

| Level | Bandwidth | Capacity | Role |
|-------|-----------|----------|------|
| **HBM (Global Memory)** | ~1.5–3 TB/s | 80GB+ | Source/sink; minimize redundant reads. |
| **L2 Cache** | — | ~50 MB | Shared across SMs; benefit from locality. |
| **GPU SRAM (Shared Memory)** | ~19 TB/s | ~20 MB total | Tile here; reduce global traffic. |
| **Registers** | Fastest | Thread-local | Immediate math; keep hot data here. |

---

## 2. Diagnostic-to-Optimization Loop

When improving a kernel, follow this loop: **measure → classify (memory vs compute bound) → apply the right tactics.**

### Case 1: The Kernel is Memory-Bound (\(I < \beta\))

- **Goal:** Maximize memory bandwidth utilization and reduce redundant HBM reads.
- **Tactics:**
  - **Memory coalescing:** Ensure threads access contiguous addresses so the memory controller can issue fewer, wider transactions.
  - **Tiling:** Load a tile into SRAM (or keep in registers) once; perform multiple operations before writing back.
  - **Vectorization:** Use wide loads (e.g. 128-bit) to saturate the memory bus and reduce transaction count.
  - **Conditional loads:** For selective queries (e.g. filter-then-project), load expensive columns only for rows that pass the filter.

### Case 2: The Kernel is Compute-Bound (\(I > \beta\))

- **Goal:** Maximize SIMD utilization and minimize instruction overhead.
- **Tactics:**
  - **Loop unrolling:** Repeat the loop body to reduce branch overhead and improve instruction-level parallelism.
  - **Increase work-per-thread:** Use fewer threads, each doing more work, to reduce launch and scheduling overhead.
  - **Strength reduction:** Replace expensive ops (e.g. `div`) with cheaper ones (e.g. multiply by reciprocal, or shift where valid).

---

## 3. Practical Example: Filter–Project–Aggregate (e.g. TPC-H Q6)

**Query goal:** Compute an aggregate over rows that pass date/discount/quantity filters using FP64.

### Step 1: Baseline Analysis

- **Logic (per row):** Read 4 columns (e.g. 32 bytes for 4×FP64), 3 comparisons + 1 multiplication ⇒ on the order of a few FLOPs per row.
- **Intensity:** \(I \approx \frac{\text{few FLOPs}}{32 \text{ B}} \ll 1\) FLOP/byte.
- **Hardware check:** On H100, \(\beta \approx 20\). So \(I \ll \beta\) ⇒ **severely memory-bound**.

### Step 2: Refinement Loop

1. **Baseline:** Naive kernel with plain global memory loads.
2. **Measure:** Check **memory bandwidth utilization** (e.g. achieved GB/s vs peak); suppose it is only ~30% of peak.
3. **Classify:** Bottleneck is **uncoalesced memory access** and/or redundant reads.
4. **Optimize:** Use contiguous, coalesced access and wide (e.g. 128-bit) loads where possible; load expensive columns only for qualifying rows.

### Outcome

By applying this hierarchy-aware guide, the kernel can move toward the **memory roof** (higher utilization of HBM bandwidth), often achieving a 2–3× speedup without changing the mathematical logic.

---

## Quick Reference: Bound vs Tactics

| If kernel is… | Primary goal | Tactics |
|---------------|--------------|--------|
| **Memory-bound** (\(I < \beta\)) | Use HBM bandwidth efficiently | Coalescing, tiling, wide loads, conditional loads for selective queries |
| **Compute-bound** (\(I > \beta\)) | Use ALUs efficiently | Unrolling, more work per thread, strength reduction |

---

## Cross-Reference

- **Triton implementation:** Use **skill_triton_kernel_development** for grid-stride, `tl.load`/`tl.atomic_add`, autotune, fp64, and benchmarking.
- **CUDA implementation:** Use **skill_cuda_kernel_development** for `.cu` + `.py` layout, block reduction, and `-arch`.
