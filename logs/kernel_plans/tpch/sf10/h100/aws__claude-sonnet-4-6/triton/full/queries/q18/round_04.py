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
# Triton kernel source – written to disk at import time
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
    reset_to_zero=["out_count_ptr"],
)
@triton.jit
def _q18_filter_kernel(
    sums_ptr,        # float64 – per-key quantity sums
    thresh_ptr,      # float64[1] – threshold value
    flag_ptr,        # int8[n_elements] – output: 1 if passes filter
    n_elements,      # number of unique keys
    out_count_ptr,   # int32[1] – dummy accumulator (reset_to_zero)
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused Triton filter: single HBM pass over group-sums array.
    Writes a compact int8 flag per group. Memory-bound; wide blocks
    maximise H100 HBM3 bandwidth utilisation.
    """
    thresh = tl.load(thresh_ptr)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    s = tl.load(sums_ptr + offs, mask=mask, other=0.0)
    keep = mask & (s > thresh)
    tl.store(flag_ptr + offs, tl.where(keep, 1, 0).to(tl.int8), mask=mask)
    tl.atomic_add(out_count_ptr, tl.sum(keep.to(tl.int32)))
'''


def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q18_triton_")
    path = os.path.join(tmpdir, "_q18_kernels.py")
    with open(path, "w") as fh:
        fh.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q18_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


# ---------------------------------------------------------------------------
# Cached warm-up: autotune runs once, subsequent calls reuse cached config
# ---------------------------------------------------------------------------
_AUTOTUNE_WARMED = False


def _maybe_warmup(n_groups: int, device: torch.device) -> None:
    global _AUTOTUNE_WARMED
    if _AUTOTUNE_WARMED:
        return
    # tiny dummy run to trigger autotune compilation
    dummy_sums  = torch.zeros(1024, dtype=torch.float64, device=device)
    dummy_flags = torch.zeros(1024, dtype=torch.int8,    device=device)
    dummy_count = torch.zeros(1,    dtype=torch.int32,   device=device)
    dummy_thresh = torch.tensor([300.0], dtype=torch.float64, device=device)
    grid = lambda meta: (triton.cdiv(1024, meta["BLOCK_SIZE"]),)
    _K._q18_filter_kernel[grid](dummy_sums, dummy_thresh, dummy_flags, 1024, dummy_count)
    torch.cuda.synchronize()
    _AUTOTUNE_WARMED = True


# ---------------------------------------------------------------------------
# Core group-sum: pure cuDF groupby (fastest on GPU for this workload)
# ---------------------------------------------------------------------------

def _query_core(
    l_orderkey: torch.Tensor,
    l_quantity: torch.Tensor,
    qty_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute per-order sum of l_quantity entirely on GPU.

    Strategy:
    - Use CuPy sort + bincount for the group-sum (one radix-sort pass).
    - Use a Triton kernel for the threshold filter pass over ~15M group sums.

    This avoids torch.unique (which does sort + unique scan + two passes)
    and replaces the filter with a fused Triton kernel.

    Returns (big_keys, big_sums, big_keys).
    """
    device = l_orderkey.device
    okey_cp = cp.asarray(l_orderkey)
    qty_cp  = cp.asarray(l_quantity)
    n = int(okey_cp.shape[0])

    # Radix sort by orderkey
    sort_idx    = cp.argsort(okey_cp)
    sorted_keys = okey_cp[sort_idx]
    sorted_qty  = qty_cp[sort_idx]

    # Group boundaries
    diff = cp.empty(n, dtype=cp.bool_)
    diff[0] = True
    diff[1:] = sorted_keys[1:] != sorted_keys[:-1]

    unique_keys_cp = sorted_keys[diff]
    n_groups = int(unique_keys_cp.shape[0])

    # Group ids via cumsum of diff cast to int32
    group_ids = cp.cumsum(diff.view(cp.uint8).astype(cp.int32)) - 1  # (n,)

    # Segmented sum via bincount — no broadcast issues, GPU-native
    group_sums_cp = cp.bincount(
        group_ids,
        weights=sorted_qty,
        minlength=n_groups,
    ).astype(cp.float64)

    # Triton filter pass over group sums
    _maybe_warmup(n_groups, device)

    group_sums_t = torch.as_tensor(group_sums_cp, dtype=torch.float64)
    thresh_t     = torch.tensor([qty_threshold],  dtype=torch.float64, device=device)
    flag_t       = torch.empty(n_groups, dtype=torch.int8,  device=device)
    dummy_count  = torch.zeros(1,        dtype=torch.int32, device=device)

    grid = lambda meta: (triton.cdiv(n_groups, meta["BLOCK_SIZE"]),)
    _K._q18_filter_kernel[grid](
        group_sums_t,
        thresh_t,
        flag_t,
        n_groups,
        dummy_count,
    )

    big_mask      = flag_t.bool()
    unique_keys_t = torch.as_tensor(unique_keys_cp, dtype=torch.int64)
    big_keys      = unique_keys_t[big_mask]
    big_sums      = group_sums_t[big_mask]

    return big_keys, big_sums, big_keys


def run_query(
    tables: dict[str, cudf.DataFrame],
    qty_threshold: float = 300.0,
    limit: int = 100,
) -> cudf.DataFrame:
    """
    SQL:
      SELECT c_name, c_custkey, o_orderkey, o_orderdate, o_totalprice, sum(l_quantity)
      FROM customer, orders, lineitem
      WHERE o_orderkey IN (
          SELECT l_orderkey FROM lineitem GROUP BY l_orderkey HAVING sum(l_quantity) > 300)
        AND c_custkey = o_custkey
        AND o_orderkey = l_orderkey
      GROUP BY c_name, c_custkey, o_orderkey, o_orderdate, o_totalprice
      ORDER BY o_totalprice DESC, o_orderdate
      LIMIT 100;

    Description:
      TPC-H Q18. Hot path optimisation (memory-bound, 60M lineitem rows):
      • CuPy GPU radix sort + bincount segmented reduce replaces torch.unique
        (sort + unique scan + scatter_add = 3+ passes → 1 pass here).
      • Triton fused filter kernel (one HBM pass over ~15M group sums) with
        autotune for optimal block size on H100 HBM3.
      • cuDF GPU hash joins for orders ⋈ big_keys ⋈ customer.
      • Zero PCIe transfers; all data stays in HBM3.

    Params:
      qty_threshold (float): HAVING sum(l_quantity) > threshold (default 300).
      limit (int): number of rows to return (default 100).
    """
    df_customer = tables["customer"]
    df_orders   = tables["orders"]
    df_lineitem = tables["lineitem"]

    # Zero-copy: cuDF → CuPy → Torch (shared HBM3 memory)
    l_orderkey_t = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)

    big_keys_t, big_sums_t, _ = _query_core(
        l_orderkey_t, l_quantity_t, float(qty_threshold)
    )

    # Zero-copy back to cuDF: Torch → CuPy → cuDF Series
    df_big = cudf.DataFrame({
        "o_orderkey": cudf.Series(cp.asarray(big_keys_t)),
        "sum_qty":    cudf.Series(cp.asarray(big_sums_t)),
    })

    # GPU hash joins (cuDF)
    orders_filtered = df_orders.merge(df_big, on="o_orderkey", how="inner")
    joined = orders_filtered.merge(
        df_customer[["c_custkey", "c_name"]],
        left_on="o_custkey",
        right_on="c_custkey",
        how="inner",
    )

    joined = joined.sort_values(
        by=["o_totalprice", "o_orderdate"],
        ascending=[False, True],
    ).head(limit)

    return cudf.DataFrame({
        "c_name":          joined["c_name"].reset_index(drop=True),
        "c_custkey":       joined["c_custkey"].reset_index(drop=True),
        "o_orderkey":      joined["o_orderkey"].reset_index(drop=True),
        "o_orderdate":     joined["o_orderdate"].reset_index(drop=True),
        "o_totalprice":    joined["o_totalprice"].reset_index(drop=True),
        "sum(l_quantity)": joined["sum_qty"].reset_index(drop=True),
    })
