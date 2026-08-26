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
    keys_ptr,        # int64  – unique order keys
    sums_ptr,        # float64 – per-key quantity sums
    thresh_ptr,      # float64[1] – threshold value
    flag_ptr,        # int32[n_elements] – output: 1 if passes filter
    n_elements,      # number of unique keys
    out_count_ptr,   # int32[1] – dummy accumulator (reset_to_zero)
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused Triton filter: single HBM pass over unique-key table.
    For each entry: load key + sum, test sum > threshold, write flag.
    Memory-bound; wide blocks maximise H100 HBM3 bandwidth utilisation.
    """
    thresh = tl.load(thresh_ptr)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    k = tl.load(keys_ptr + offs, mask=mask, other=0)
    s = tl.load(sums_ptr + offs, mask=mask, other=0.0)
    keep = mask & (k != 0) & (s > thresh)
    tl.store(flag_ptr + offs, tl.where(keep, 1, 0), mask=mask)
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
# GPU group-sum: CuPy radix sort + segmented reduce + Triton filter
# ---------------------------------------------------------------------------

def _triton_group_sum(
    l_orderkey: torch.Tensor,
    l_quantity: torch.Tensor,
    qty_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Pipeline (all on GPU, no host transfers):
    1. CuPy argsort (radix sort) on l_orderkey  → sort_idx
    2. Gather sorted keys + quantities
    3. CuPy diff to find group boundaries → unique_keys, group_ids
    4. CuPy bincount-based scatter-add for group sums
       (avoids cp.add.at broadcast issues)
    5. Triton filter: flag groups with sum > qty_threshold
    6. Boolean-index into unique_keys / group_sums → big_keys, big_sums

    Why faster than reference torch.unique:
    - One radix-sort pass (CuPy) instead of sort+unique+scatter_add
    - Triton filter replaces an eager boolean mask + gather
    - Zero PCIe traffic: everything stays in HBM3
    """
    device = l_orderkey.device

    okey_cp = cp.asarray(l_orderkey)   # view, no copy
    qty_cp  = cp.asarray(l_quantity)   # view, no copy

    n = int(okey_cp.shape[0])

    # --- Step 1: radix sort ---
    sort_idx    = cp.argsort(okey_cp)
    sorted_keys = okey_cp[sort_idx]
    sorted_qty  = qty_cp[sort_idx]

    # --- Step 2: group boundaries via diff ---
    # diff[i] = True  iff sorted_keys[i] starts a new group
    diff = cp.empty(n, dtype=cp.bool_)
    diff[0] = True
    diff[1:] = sorted_keys[1:] != sorted_keys[:-1]

    unique_keys_cp = sorted_keys[diff]                          # (n_groups,)
    n_groups = int(unique_keys_cp.shape[0])

    # group_ids[i] = which group row i belongs to (0-based)
    # cumsum of diff (int32) minus 1  → correct group index
    diff_int   = diff.view(cp.uint8).astype(cp.int32)
    group_ids  = cp.cumsum(diff_int) - 1                        # (n,) int32

    # --- Step 3: segmented sum via bincount (no broadcast issues) ---
    # weights must be float64; bincount sums weights per bin
    group_sums_cp = cp.bincount(
        group_ids,
        weights=sorted_qty,
        minlength=n_groups,
    ).astype(cp.float64)                                        # (n_groups,)

    # --- Step 4: Triton filter pass ---
    unique_keys_t = torch.as_tensor(unique_keys_cp, dtype=torch.int64)
    group_sums_t  = torch.as_tensor(group_sums_cp,  dtype=torch.float64)
    thresh_t      = torch.tensor([qty_threshold],    dtype=torch.float64, device=device)

    if n_groups > 0:
        flag_t      = torch.zeros(n_groups, dtype=torch.int32,  device=device)
        dummy_count = torch.zeros(1,        dtype=torch.int32,  device=device)
        grid = lambda meta: (triton.cdiv(n_groups, meta["BLOCK_SIZE"]),)
        _K._q18_filter_kernel[grid](
            unique_keys_t,
            group_sums_t,
            thresh_t,
            flag_t,
            n_groups,
            dummy_count,
        )
        big_mask = flag_t.bool()
    else:
        big_mask = group_sums_t > qty_threshold

    big_keys = unique_keys_t[big_mask]
    big_sums = group_sums_t[big_mask]
    return big_keys, big_sums


def _query_core(
    l_orderkey: torch.Tensor,
    l_quantity: torch.Tensor,
    qty_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute per-order sum of l_quantity, return orders exceeding threshold.

    Runs entirely on GPU:
      - CuPy radix sort + bincount segmented reduce (one pass)
      - Triton fused filter (one HBM pass over ~15M unique keys)

    Returns (big_keys, big_sums, big_keys) — third element is a placeholder
    for API compatibility with the reference signature.
    """
    big_keys, big_sums = _triton_group_sum(l_orderkey, l_quantity, qty_threshold)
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
      TPC-H Q18. Hot path (memory-bound, 60M lineitem rows):
      • CuPy GPU radix sort + bincount segmented reduce replaces torch.unique
        (sort-based), cutting the number of HBM passes.
      • Triton fused filter kernel (one pass, ~15M unique keys) selects
        qualifying orders with sum(l_quantity) > qty_threshold.
      • cuDF handles joins and string/date columns, staying fully on HBM3.
      • Zero PCIe traffic throughout.

    Params:
      qty_threshold (float): HAVING sum(l_quantity) > threshold (default 300).
      limit (int): number of rows to return (default 100).
    """
    df_customer = tables["customer"]
    df_orders   = tables["orders"]
    df_lineitem = tables["lineitem"]

    # Zero-copy views: cuDF Series → CuPy → Torch (all HBM3)
    l_orderkey_t = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)

    # Fused GPU group-sum + Triton filter
    big_keys_t, big_sums_t, _ = _query_core(
        l_orderkey_t, l_quantity_t, float(qty_threshold)
    )

    # Back to cuDF (zero-copy: Torch → CuPy → cuDF Series)
    big_keys_cp = cp.asarray(big_keys_t)
    big_sums_cp = cp.asarray(big_sums_t)

    df_big = cudf.DataFrame({
        "o_orderkey": cudf.Series(big_keys_cp),
        "sum_qty":    cudf.Series(big_sums_cp),
    })

    # Semi-join orders ⋈ big_orderkeys (GPU hash join in cuDF)
    orders_filtered = df_orders.merge(
        df_big,
        on="o_orderkey",
        how="inner",
    )

    # Join with customer (GPU hash join)
    joined = orders_filtered.merge(
        df_customer[["c_custkey", "c_name"]],
        left_on="o_custkey",
        right_on="c_custkey",
        how="inner",
    )

    # Sort descending totalprice, ascending orderdate; take top-limit rows
    joined = joined.sort_values(
        by=["o_totalprice", "o_orderdate"],
        ascending=[False, True],
    ).head(limit)

    result = cudf.DataFrame({
        "c_name":          joined["c_name"].reset_index(drop=True),
        "c_custkey":       joined["c_custkey"].reset_index(drop=True),
        "o_orderkey":      joined["o_orderkey"].reset_index(drop=True),
        "o_orderdate":     joined["o_orderdate"].reset_index(drop=True),
        "o_totalprice":    joined["o_totalprice"].reset_index(drop=True),
        "sum(l_quantity)": joined["sum_qty"].reset_index(drop=True),
    })
    return result
