import os
import tempfile
import importlib.util
import linecache
import torch
import cudf
import pandas as pd

# --------------------------------------------------------------------------- #
# Triton kernel source – written to a temporary file and imported at load time
# --------------------------------------------------------------------------- #
_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

# Hash‑aggregation kernel:
#   For each row we compute value = supplycost * availqty,
#   then insert (partkey, value) into a fixed‑size open‑addressing hash table.
#   Collisions are resolved by linear probing (max 8 probes).
#   Keys are int64, values are fp64.  Empty slots contain sentinel -1.
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=8, num_stages=2)
        for bs in [1024, 2048, 4096, 8192]
    ],
    key=["n_elements"],
    reset_to_zero=["hash_vals"],
)
@triton.jit
def _hash_agg_kernel(
    partkey_ptr,                # int64 *
    supplycost_ptr,             # fp64 *
    availqty_ptr,               # fp64 *
    n_elements,                 # int64 scalar
    hash_keys_ptr,              # int64 * (hash table keys)
    hash_vals_ptr,              # fp64 * (hash table values)
    table_mask,                 # int64 scalar  (table_size-1, power‑of‑two)
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = offs < n_elements

    # Load columns (masked loads avoid OOB)
    key = tl.load(partkey_ptr + offs, mask=valid, other=0)
    sc  = tl.load(supplycost_ptr + offs, mask=valid, other=0.0)
    av  = tl.load(availqty_ptr + offs, mask=valid, other=0.0)

    # Compute row contribution
    val = sc * av

    # Simple 64‑bit multiply‑hash, then mask to table size
    hash_val = (key * 11400714819323198485) & table_mask

    # Linear probing – up to 8 attempts (load factor < 0.5 → almost never exceeds)
    for i in range(8):
        slot = (hash_val + i) & table_mask
        # Try to claim the slot if it is empty (-1)
        old_key = tl.atomic_cas(hash_keys_ptr + slot, -1, key)
        # If we inserted (old_key == -1) or the slot already holds our key,
        # add the value atomically and stop probing.
        should_add = (old_key == -1) | (old_key == key)
        if tl.any(should_add):
            tl.atomic_add(hash_vals_ptr + slot, val * tl.where(should_add, 1.0, 0.0))
            break
'''
# --------------------------------------------------------------------------- #
# Load the Triton kernels from the temporary file
# --------------------------------------------------------------------------- #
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

_K = _load_kernels()   # expose _K._hash_agg_kernel

# --------------------------------------------------------------------------- #
# Helper launching the hash‑aggregation kernel
# --------------------------------------------------------------------------- #
def _aggregate_hash(
    partkey: torch.Tensor,
    supplycost: torch.Tensor,
    availqty: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Build a GPU hash table that maps `partkey` → Σ(supplycost * availqty).
    Returns two 1‑D tensors: `keys` and `sums` for the populated slots.
    """
    n = partkey.numel()
    # Choose a power‑of‑two size ≥ 2 * n (load factor ≤ 0.5)
    table_size = 1 << ((2 * n - 1).bit_length())
    table_size = max(table_size, 1024)

    # Sentinel -1 for empty key slots
    hash_keys = torch.full(
        (table_size,), -1, dtype=torch.int64, device=partkey.device
    )
    hash_vals = torch.zeros(
        (table_size,), dtype=torch.float64, device=partkey.device
    )
    table_mask = table_size - 1

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._hash_agg_kernel[grid](
        partkey,
        supplycost,
        availqty,
        n,
        hash_keys,
        hash_vals,
        table_mask,
        BLOCK_SIZE=4096,          # can be tuned; good default for H100
    )

    # Compact the hash table (remove sentinel entries)
    valid = hash_keys != -1
    keys = hash_keys[valid]
    vals = hash_vals[valid]
    return keys, vals

# --------------------------------------------------------------------------- #
# Core query logic – only the aggregation is performed on the GPU via Triton
# --------------------------------------------------------------------------- #
def _query_core(
    ps_partkey: torch.Tensor,
    ps_supplycost: torch.Tensor,
    ps_availqty: torch.Tensor,
    threshold_fraction: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Perform:
        SELECT ps_partkey, SUM(ps_supplycost*ps_availqty) AS value
        GROUP BY ps_partkey
        HAVING value > total * threshold_fraction
        ORDER BY value DESC
    The heavy aggregation (GROUP BY + SUM) is executed in a fused
    Triton hash‑aggregation kernel, eliminating the separate
    `unique` + `scatter_add` passes of the reference implementation.
    """
    # 1. Hash‑aggregate per partkey on the GPU
    uniq_keys, uniq_vals = _aggregate_hash(ps_partkey, ps_supplycost, ps_availqty)

    # 2. Compute global threshold
    total = torch.sum(uniq_vals)
    threshold = total * threshold_fraction

    # 3. HAVING filter
    keep_mask = uniq_vals > threshold
    filtered_keys = uniq_keys[keep_mask]
    filtered_vals = uniq_vals[keep_mask]

    # 4. ORDER BY value DESC
    sort_idx = torch.argsort(filtered_vals, descending=True)
    return filtered_keys[sort_idx], filtered_vals[sort_idx]

# --------------------------------------------------------------------------- #
# Public API – unchanged signature, same semantics as reference
# --------------------------------------------------------------------------- #
def run_query(
    tables: dict[str, cudf.DataFrame],
    nation_name: str = "GERMANY",
    threshold_fraction: float = 0.0001,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT ps_partkey,
               SUM(ps_supplycost * ps_availqty) AS value
        FROM partsupp
        JOIN supplier ON ps_suppkey = s_suppkey
        JOIN nation   ON s_nationkey = n_nationkey
        WHERE n_name = 'GERMANY'
        GROUP BY ps_partkey
        HAVING SUM(ps_supplycost * ps_availqty) > (
            SELECT SUM(ps_supplycost * ps_availqty) * 0.0001
            FROM partsupp
            JOIN supplier ON ps_suppkey = s_suppkey
            JOIN nation   ON s_nationkey = n_nationkey
            WHERE n_name = 'GERMANY')
        ORDER BY value DESC;
    Description:
        The joins (small dimension tables) are performed with cuDF as they
        involve modest data movement and benefit from cuDF’s highly‑optimized
        hash‑join implementation.  The costly scan‑and‑aggregate over the
        (potentially millions of) joined rows is fused into a single
        Triton kernel that builds a GPU hash table in one pass, eliminating
        the separate `unique` + `scatter_add` steps of the reference plan.
        This reduces memory traffic and improves overall throughput on H100.
    Params:
        nation_name (str): Nation name filter literal.
        threshold_fraction (float): Fraction used in the HAVING clause.
    Returns:
        cudf.DataFrame with columns ['ps_partkey', 'value'] ordered by descending value.
    """
    # ------------------------------------------------------------------- #
    # 1️⃣  Prepare joined data with cuDF
    # ------------------------------------------------------------------- #
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]
    df_nation   = tables["nation"]

    # Filter nation by name
    filtered_nation = df_nation[df_nation["n_name"] == nation_name]

    # supplier ↔ nation
    sup_nat = df_supplier.merge(
        filtered_nation, left_on="s_nationkey", right_on="n_nationkey"
    )

    # partsupp ↔ (supplier ↔ nation)
    joined = df_partsupp.merge(sup_nat, left_on="ps_suppkey", right_on="s_suppkey")

    # ------------------------------------------------------------------- #
    # 2️⃣  Convert required columns to GPU tensors (torch) – zero‑copy via CuPy
    # ------------------------------------------------------------------- #
    ps_partkey_t     = torch.as_tensor(joined["ps_partkey"].to_cupy(),     dtype=torch.int64)
    ps_supplycost_t  = torch.as_tensor(joined["ps_supplycost"].to_cupy(), dtype=torch.float64)
    ps_availqty_t    = torch.as_tensor(joined["ps_availqty"].to_cupy(),   dtype=torch.float64)

    # ------------------------------------------------------------------- #
    # 3️⃣  Run the fused aggregation + post‑processing
    # ------------------------------------------------------------------- #
    keys_t, values_t = _query_core(
        ps_partkey_t, ps_supplycost_t, ps_availqty_t, threshold_fraction
    )

    # ------------------------------------------------------------------- #
    # 4️⃣  Build the result DataFrame
    # ------------------------------------------------------------------- #
    return cudf.DataFrame({
        "ps_partkey": keys_t,
        "value":      values_t,
    })
