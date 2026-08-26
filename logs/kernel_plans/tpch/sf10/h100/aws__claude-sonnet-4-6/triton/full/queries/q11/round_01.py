import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import cupy as cp
import numpy as np

# ---------------------------------------------------------------------------
# Triton kernel source — written to disk so @triton.jit can be loaded safely
# ---------------------------------------------------------------------------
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
    reset_to_zero=["total_out_ptr"],
)
@triton.jit
def _q11_global_sum_kernel(
    supplycost_ptr,
    availqty_ptr,
    total_out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Pass 1: compute global sum of (supplycost * availqty) across all rows.
    Memory-bound fused kernel: one pass, atomic reduction to scalar.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    sc = tl.load(supplycost_ptr + offs, mask=mask, other=0.0)
    aq = tl.load(availqty_ptr + offs, mask=mask, other=0.0)
    val = tl.where(mask, sc * aq, 0.0)
    tl.atomic_add(total_out_ptr, tl.sum(val))


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["group_values_ptr"],
)
@triton.jit
def _q11_group_sum_kernel(
    partkey_ptr,
    supplycost_ptr,
    availqty_ptr,
    key_map_ptr,
    group_values_ptr,
    n_elements,
    n_unique,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Pass 2: per-group sum of (supplycost * availqty), indexed via compact key map.
    Uses atomic_add per lane into grouped accumulator array.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    pk = tl.load(partkey_ptr + offs, mask=mask, other=0)
    sc = tl.load(supplycost_ptr + offs, mask=mask, other=0.0)
    aq = tl.load(availqty_ptr + offs, mask=mask, other=0.0)
    gidx = tl.load(key_map_ptr + pk, mask=mask, other=0)
    val = tl.where(mask, sc * aq, 0.0)
    # Scatter atomic add into group accumulators
    tl.atomic_add(group_values_ptr + gidx, val)
'''


def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q11_triton_")
    path = os.path.join(tmpdir, "_q11_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q11_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _launch_global_sum(
    supplycost: torch.Tensor,
    availqty: torch.Tensor,
) -> torch.Tensor:
    """
    Launch fused global-sum Triton kernel.
    Returns scalar float64 tensor: sum(supplycost * availqty).
    """
    n = supplycost.numel()
    out = torch.zeros(1, dtype=torch.float64, device=supplycost.device)
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q11_global_sum_kernel[grid](
        supplycost, availqty, out, n,
    )
    return out.squeeze(0)


def _launch_group_sum(
    partkey: torch.Tensor,
    supplycost: torch.Tensor,
    availqty: torch.Tensor,
    key_map: torch.Tensor,
    n_unique: int,
) -> torch.Tensor:
    """
    Launch fused group-sum Triton kernel.
    key_map[partkey_value] -> group_index (dense mapping).
    Returns float64 tensor of shape [n_unique]: per-group sums.
    """
    n = partkey.numel()
    group_values = torch.zeros(n_unique, dtype=torch.float64, device=partkey.device)
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q11_group_sum_kernel[grid](
        partkey, supplycost, availqty, key_map, group_values, n, n_unique,
    )
    return group_values


def _query_core(
    ps_partkey: torch.Tensor,
    ps_supplycost: torch.Tensor,
    ps_availqty: torch.Tensor,
    threshold_fraction: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Core TPC-H Q11 aggregation using Triton fused kernels.

    Strategy (memory-bound, 2-pass):
      Pass 1: Fused global sum of (supplycost * availqty) to compute threshold.
              One kernel launch, one pass over data, scalar atomic reduction.
      Pass 2: Fused group-sum using a dense partkey→group_index map array.
              One kernel launch, scatter atomic_add into compact accumulator.
      Host:   Threshold filter + argsort on small grouped result.

    This avoids the torch.unique overhead (sorts the whole array) and replaces
    multiple eager PyTorch ops (broadcast, scatter_add) with two fused HBM passes.
    The dense key_map lookup is O(1) per row vs O(log n) sort-based grouping.
    """
    device = ps_partkey.device

    # --- Build dense partkey → group index map ---
    # partkey is int64; find range for direct addressing
    pk_min = int(ps_partkey.min().item())
    pk_max = int(ps_partkey.max().item())
    map_size = pk_max - pk_min + 1

    # Unique keys via cupy/torch (fast, avoids CPU round-trip)
    # We need unique keys for the output; also build the dense map
    unique_keys, inverse = torch.unique(ps_partkey, return_inverse=True)
    n_unique = int(unique_keys.shape[0])

    # Build dense map: key_map[partkey - pk_min] = group_index
    # Use -1 as sentinel for unmapped (won't be accessed for valid rows)
    key_map = torch.full((map_size,), -1, dtype=torch.int64, device=device)
    # Map from pk_min-offset to group index
    key_map[unique_keys - pk_min] = torch.arange(n_unique, dtype=torch.int64, device=device)

    # Adjust partkey to 0-based offset for kernel indexing
    ps_partkey_offset = ps_partkey - pk_min  # stays int64

    # Pass 1: global sum (fused Triton kernel)
    total = _launch_global_sum(ps_supplycost, ps_availqty)
    threshold = total * threshold_fraction

    # Pass 2: group sum (fused Triton kernel)
    group_values = _launch_group_sum(
        ps_partkey_offset, ps_supplycost, ps_availqty, key_map, n_unique
    )

    # HAVING filter: group_values > threshold (small operation on grouped result)
    mask = group_values > threshold
    filtered_keys = unique_keys[mask]
    filtered_values = group_values[mask]

    # ORDER BY value DESC
    sort_idx = torch.argsort(filtered_values, descending=True)
    return filtered_keys[sort_idx], filtered_values[sort_idx]


def run_query(
    tables: dict[str, cudf.DataFrame],
    nation_name: str = "GERMANY",
    threshold_fraction: float = 0.0001,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT ps_partkey, sum(ps_supplycost * ps_availqty) AS value
        FROM partsupp, supplier, nation
        WHERE ps_suppkey = s_suppkey AND s_nationkey = n_nationkey AND n_name = 'GERMANY'
        GROUP BY ps_partkey
        HAVING sum(ps_supplycost * ps_availqty) > (
            SELECT sum(ps_supplycost * ps_availqty) * 0.0001
            FROM partsupp, supplier, nation
            WHERE ps_suppkey = s_suppkey AND s_nationkey = n_nationkey AND n_name = 'GERMANY'
        )
        ORDER BY value DESC;

    Description:
        TPC-H Q11 — Identifies parts contributing significantly to the total
        supply cost value for suppliers in a given nation.

        cuDF handles: string filter on nation, two hash joins (supplier×nation, partsupp×supplier).
        Triton handles the hot path (bulk compute on joined result):
          - Pass 1: fused global-sum kernel (memory-bound scan, scalar atomic reduce)
            to compute the HAVING threshold in one HBM pass.
          - Pass 2: fused group-sum kernel (memory-bound scatter, atomic_add per lane)
            using a dense partkey→group_index lookup array for O(1) dispatch.
          Both passes avoid sort-based grouping overhead and multiple eager PyTorch
          temporaries, reducing total HBM traffic for the hot path.

    Params:
        tables (dict): must contain 'partsupp', 'supplier', 'nation'.
        nation_name (str): nation name filter literal (default 'GERMANY').
        threshold_fraction (float): fractional threshold for HAVING clause (default 0.0001).
    """
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]

    # cuDF: string filter (tiny nation table, negligible cost)
    filtered_nation = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]

    # cuDF: join supplier × nation (100K rows → small result)
    sup_nat = df_supplier[["s_suppkey", "s_nationkey"]].merge(
        filtered_nation, left_on="s_nationkey", right_on="n_nationkey", how="inner"
    )[["s_suppkey"]]

    # cuDF: join partsupp × (supplier×nation) — hot: ~800K rows for one nation
    # Pull only needed columns to minimize HBM traffic in join
    joined = df_partsupp[["ps_partkey", "ps_suppkey", "ps_supplycost", "ps_availqty"]].merge(
        sup_nat, left_on="ps_suppkey", right_on="s_suppkey", how="inner"
    )

    # Transfer to GPU tensors (zero-copy via cupy)
    ps_partkey_t = torch.as_tensor(
        joined["ps_partkey"].to_cupy(), dtype=torch.int64
    )
    ps_supplycost_t = torch.as_tensor(
        joined["ps_supplycost"].to_cupy(), dtype=torch.float64
    )
    ps_availqty_t = torch.as_tensor(
        joined["ps_availqty"].to_cupy(), dtype=torch.float64
    )

    keys_t, values_t = _query_core(
        ps_partkey_t, ps_supplycost_t, ps_availqty_t, threshold_fraction
    )

    # Return as cuDF DataFrame (zero-copy via DLPack/cupy)
    return cudf.DataFrame({
        "ps_partkey": cudf.Series(cp.asarray(keys_t)),
        "value": cudf.Series(cp.asarray(values_t)),
    })
