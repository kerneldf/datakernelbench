<OPTIMIZATION_LEVEL>**Level: `full`** — rewrite the pipeline; keep the `run_query` API.</OPTIMIZATION_LEVEL>

<LEVEL_CONSTRAINTS>

1. **Fixed: `run_query` call surface**
   * Same name `run_query`, same **existing** parameter names/types/defaults, same return type (`float`, `cudf.DataFrame`, or `tuple`).
   * You may add **new optional** keyword parameters only if they have **defaults** so existing calls still work (e.g. `fuse_in_triton: bool = True`, `block_size: int = 4096`).

2. **Free: all implementation**
   * Rewrite `_query_core`, merge prep into `run_query`, add kernels/launchers/compile wrappers as needed.

3. **SQL & docs**
   * Result columns match `SELECT`. Docstring: **SQL**, **Description** (explain cuDF vs fused GPU path), **Params**.

4. **Split of work (typical)**
   * cuDF: joins, strings, small dims.
   * GPU framework: bulk filter / project / aggregate on tensors.

</LEVEL_CONSTRAINTS>
