<OPTIMIZATION_LEVEL>**Level: `core`** — replace the compute hot path only.</OPTIMIZATION_LEVEL>

<LEVEL_CONSTRAINTS>

1. **Fixed: public `_query_core`**
   * Same parameter names, order, types, and return type as the reference (including `tuple` layout).
   * `_query_core` is a **tensor function**: inputs are 1D `torch.Tensor` and Python `int`/`float` scalars only; returns `torch.Tensor`, a scalar tensor, or `tuple` of tensors/scalars — no `cudf.DataFrame`, lists of strings, or other complex types.

2. **Fixed: `run_query`**
   * Copy verbatim from the reference (signature, docstring, body). Add imports only if `_query_core` needs them.

3. **Free: everything `_query_core` calls**
   * Private helpers, launchers, `_query_core_impl`, compile wrappers.
   * For **Triton** (`framework=triton`): `@triton.jit` kernels go in `_KERNEL_SOURCE` + tempfile loader (see base.md §5) — not as bare decorators in the host module.
   * For **CUDA** (`framework=cuda`): device code goes in `_CUDA_SOURCE` + `torch.utils.cpp_extension.load()` (see base.md §6) — not as a separate submitted `.cu` file.
   * Extra parameters on **private** functions are allowed; give them **defaults** when they are framework-only (e.g. `block_size: int = 4096`, `use_autotune: bool = True`) so callers stay simple.

4. **Split of work**
   * `run_query`: cuDF I/O, joins, filters, tensor extraction.
   * `_query_core`: numeric GPU compute on aligned 1D tensors.

</LEVEL_CONSTRAINTS>
