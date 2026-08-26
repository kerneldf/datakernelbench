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
    reset_to_zero=["sum_ptr", "group_ptr"],
)
@triton.jit
def _q11_fused_kernel(
    partkey_ptr,        # int64 partkey (after dense remap)
    supplycost_ptr,     # float64
    availqty_ptr,       # int64
    group_ptr,          # float64 [n_groups] - per-group sum
    sum_ptr,            # float64 [1] - global sum
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    pk = tl.load(partkey_ptr + offs, mask=mask, other=0)
    sc = tl.load(supplycost_ptr + offs, mask=mask, other=0.0)
    aq = tl.load(availqty_ptr + offs, mask=mask, other=0)

    val = sc * aq.to(tl.float64)
    val = tl.where(mask, val, 0.0)

    # Global sum
    tl.atomic_add(sum_ptr, tl.sum(val))

    # Per-group atomic add (sparse keys remapped to [0, n_groups))
    tl.atomic_add(group_ptr + pk, val, mask=mask)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_groups"],
)
@triton.jit
def _q11_threshold_mask_kernel(
    group_ptr,          # float64 [n_groups]
    thresh_ptr,         # float64 [1]
    keep_ptr,           # uint8 [n_groups]
    n_groups,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_groups
    val = tl.load(group_ptr + offs, mask=mask, other=0.0)
    thresh = tl.load(thresh_ptr)
    keep = (val > thresh) & mask
    tl.store(keep_ptr + offs, keep.to(tl.uint8), mask=mask)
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


def _query_core(
    ps_partkey: torch.Tensor,
    ps_supplycost: torch.Tensor,
    ps_availqty: torch.Tensor,
    threshold_fraction: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Hot path running on GPU via Triton.

    Strategy (memory-bound):
      1. Densify partkeys via torch.unique (returns inverse mapping in [0, n_groups)).
      2. Single fused Triton kernel: for each row, compute val = supplycost*availqty,
         atomic-add to per-group bucket AND atomic-add to a global sum scalar.
         This replaces the eager scatter_add + sum (one HBM pass instead of two-three).
      3. A second tiny kernel computes per-group keep mask vs threshold = total*frac.
      4. Final compaction + ORDER BY DESC done with torch (small output).
    """
    device = ps_partkey.device
    n = ps_partkey.numel()

    # Densify keys (this is an unavoidable step for sparse int64 partkeys with up to
    # ~2M distinct values out of ps_partkey range up to p_partkey max).
    unique_keys, inverse = torch.unique(ps_partkey, return_inverse=True)
    inverse = inverse.to(torch.int64)
    n_groups = unique_keys.numel()

    # Allocate aggregates
    group_sum = torch.zeros(n_groups, dtype=torch.float64, device=device)
    total_sum = torch.zeros(1, dtype=torch.float64, device=device)

    # Ensure correct dtypes
    if ps_supplycost.dtype != torch.float64:
        ps_supplycost = ps_supplycost.to(torch.float64)
    if ps_availqty.dtype != torch.int64:
        ps_availqty = ps_availqty.to(torch.int64)

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q11_fused_kernel[grid](
        inverse, ps_supplycost, ps_availqty,
        group_sum, total_sum, n,
    )

    threshold = total_sum * threshold_fraction

    # Compute keep mask via small Triton kernel
    keep = torch.empty(n_groups, dtype=torch.uint8, device=device)
    grid2 = lambda meta: (triton.cdiv(n_groups, meta["BLOCK_SIZE"]),)
    _K._q11_threshold_mask_kernel[grid2](
        group_sum, threshold, keep, n_groups,
    )

    mask = keep.to(torch.bool)
    filtered_keys = unique_keys[mask]
    filtered_values = group_sum[mask]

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
