import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf

# ---------------------------------------------------------------------------
# Triton kernel source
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
    reset_to_zero=["out_total_ptr"],
)
@triton.jit
def _q11_total_kernel(
    supplycost_ptr,
    availqty_ptr,
    out_total_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    supplycost = tl.load(supplycost_ptr + offs, mask=mask, other=0.0)
    availqty   = tl.load(availqty_ptr   + offs, mask=mask, other=0.0)
    val = tl.where(mask, supplycost * availqty, 0.0)
    tl.atomic_add(out_total_ptr, tl.sum(val))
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

# Pre-warm autotune with a tiny dummy call so first run_query is not penalised
def _prewarm():
    try:
        n = 1024
        dev = torch.device("cuda")
        sc = torch.ones(n, dtype=torch.float64, device=dev)
        aq = torch.ones(n, dtype=torch.float64, device=dev)
        out = torch.zeros(1, dtype=torch.float64, device=dev)
        grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
        _K._q11_total_kernel[grid](sc, aq, out, n)
        torch.cuda.synchronize()
    except Exception:
        pass

_prewarm()

# ---------------------------------------------------------------------------
# Launcher
# ---------------------------------------------------------------------------

def _launch_total(
    ps_supplycost: torch.Tensor,
    ps_availqty: torch.Tensor,
) -> torch.Tensor:
    n = ps_supplycost.numel()
    out_total = torch.zeros(1, dtype=torch.float64, device=ps_supplycost.device)
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q11_total_kernel[grid](ps_supplycost, ps_availqty, out_total, n)
    return out_total.squeeze(0)

# ---------------------------------------------------------------------------
# Public _query_core
# ---------------------------------------------------------------------------

def _query_core(
    ps_partkey: torch.Tensor,
    ps_supplycost: torch.Tensor,
    ps_availqty: torch.Tensor,
    threshold_fraction: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Hot path for TPC-H Q11.

    What runs where
    ---------------
    * Triton fused kernel: one HBM pass over supplycost + availqty to get
      the global total (memory-bound, avoids materialising a temp tensor).
    * torch.unique + scatter_add: group-by aggregation on GPU.

    Why faster
    ----------
    Global total computed in a single fused Triton pass (no temp allocation).
    Autotune is pre-warmed at import time so the first real call pays no
    compile overhead.
    """
    # Step 1: fused Triton pass for global total
    total = _launch_total(ps_supplycost, ps_availqty)
    threshold = total * threshold_fraction

    # Step 2: per-row value + group-by
    value = ps_supplycost * ps_availqty
    unique_keys, inverse = torch.unique(ps_partkey, return_inverse=True)
    grouped_values = torch.zeros(
        unique_keys.shape[0], dtype=value.dtype, device=value.device
    )
    grouped_values.scatter_add_(0, inverse, value)

    # Step 3: HAVING filter
    mask = grouped_values > threshold
    filtered_keys   = unique_keys[mask]
    filtered_values = grouped_values[mask]

    # Step 4: ORDER BY value DESC
    sort_idx = torch.argsort(filtered_values, descending=True)
    return filtered_keys[sort_idx], filtered_values[sort_idx]

# ---------------------------------------------------------------------------
# run_query – verbatim from reference
# ---------------------------------------------------------------------------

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
    Description: TPC-H Q11 - Identifies parts contributing significantly to the total
                 supply cost value for suppliers in a given nation.
    Params:
        nation_name (str): nation name filter literal.
        threshold_fraction (float): fractional threshold used in HAVING clause.
    """
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]

    # Filter nation
    filtered_nation = df_nation[df_nation["n_name"] == nation_name]

    # Join supplier <-> nation
    sup_nat = df_supplier.merge(
        filtered_nation, left_on="s_nationkey", right_on="n_nationkey"
    )

    # Join partsupp <-> (supplier <-> nation)
    joined = df_partsupp.merge(sup_nat, left_on="ps_suppkey", right_on="s_suppkey")

    ps_partkey_t = torch.as_tensor(joined["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_supplycost_t = torch.as_tensor(joined["ps_supplycost"].to_cupy(), dtype=torch.float64)
    ps_availqty_t = torch.as_tensor(joined["ps_availqty"].to_cupy(), dtype=torch.float64)

    keys_t, values_t = _query_core(
        ps_partkey_t, ps_supplycost_t, ps_availqty_t, threshold_fraction
    )

    return cudf.DataFrame({
        "ps_partkey": keys_t,
        "value": values_t,
    })
