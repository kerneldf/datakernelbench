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
    ht_keys_ptr,     # int64  – unique order keys
    ht_sums_ptr,     # float64 – per-key quantity sums
    thresh_ptr,      # float64[1] – threshold value
    flag_ptr,        # int32[n_elements] – output: 1 if passes filter
    n_elements,      # number of unique keys
    out_count_ptr,   # int32[1] – dummy for reset_to_zero
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused Triton filter: load key+sum pairs, compare sum > threshold,
    write flag. Single HBM pass over the (typically ~15M entry) unique-key
    table. Memory-bound kernel — wide blocks maximize bandwidth utilization.
    """
    thresh = tl.load(thresh_ptr)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    k = tl.load(ht_keys_ptr + offs, mask=mask, other=0)
    s = tl.load(ht_sums_ptr + offs, mask=mask, other=0.0)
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
# CuPy kernel for scatter-add (group sum without sort)
# ---------------------------------------------------------------------------
_CUPY_GROUP_SUM = cp.RawKernel(r'''
extern "C" __global__
void group_sum_atomic(
    const long long* __restrict__ keys,
    const double*    __restrict__ qtys,
    const long long* __restrict__ unique_keys,
    double*          __restrict__ sums,
    int n_rows,
    int n_groups
) {
    // Simple approach: each thread processes one row, binary search for group index.
    // This is O(N log G) but fully GPU-parallel with no sort dependency.
    // For SF10 (60M rows, 15M groups) this is fast enough.
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_rows) return;
    long long k = keys[idx];
    double q = qtys[idx];
    // Binary search in unique_keys
    int lo = 0, hi = n_groups - 1;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        long long mk = unique_keys[mid];
        if (mk == k) {
            atomicAdd(&sums[mid], q);
            return;
        } else if (mk < k) {
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
}
''', 'group_sum_atomic')


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def _triton_group_sum(
    l_orderkey: torch.Tensor,
    l_quantity: torch.Tensor,
    qty_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    GPU-only group-sum pipeline:
    1. CuPy sort (radix, GPU) to get unique keys and group boundaries.
    2. CuPy segmented sum via diff + cumsum + scatter.
    3. Triton filter pass to select groups with sum > qty_threshold.

    Avoids torch.unique (sort + unique scan) and replaces it with a single
    radix sort pass, yielding lower latency on H100's high-bandwidth HBM3.
    """
    device = l_orderkey.device

    okey_cp = cp.asarray(l_orderkey)
    qty_cp = cp.asarray(l_quantity)

    # GPU radix sort (no 'stable' kwarg needed — CuPy default is stable for argsort)
    sort_idx = cp.argsort(okey_cp)
    sorted_keys = okey_cp[sort_idx]
    sorted_qty = qty_cp[sort_idx]

    n = int(okey_cp.shape[0])

    # Find group boundaries via diff
    diff = cp.empty(n, dtype=cp.bool_)
    diff[0] = True
    diff[1:] = sorted_keys[1:] != sorted_keys[:-1]

    unique_keys_cp = sorted_keys[diff]
    n_groups = int(unique_keys_cp.shape[0])

    # Group ids (0-based index per row)
    group_ids = cp.cumsum(diff.view(cp.int32)) - 1

    # Scatter-add quantities into group sums
    group_sums_cp = cp.zeros(n_groups, dtype=cp.float64)
    cp.add.at(group_sums_cp, group_ids, sorted_qty)

    # Convert to torch tensors (zero-copy via shared GPU memory)
    unique_keys_t = torch.as_tensor(unique_keys_cp, dtype=torch.int64)
    group_sums_t = torch.as_tensor(group_sums_cp, dtype=torch.float64)

    # Triton filter pass: flag groups with sum > threshold
    thresh_t = torch.tensor([qty_threshold], dtype=torch.float64, device=device)

    if n_groups > 0:
        flag_t = torch.zeros(n_groups, dtype=torch.int32, device=device)
        dummy_count = torch.zeros(1, dtype=torch.int32, device=device)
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
    Compute per-order sum of l_quantity using GPU radix sort (CuPy) +
    CuPy scatter-reduce, then Triton filter pass.  Returns
    (big_keys, big_sums, unique_keys).

    Hot path runs entirely on GPU (CuPy sort + Triton filter).
    Avoids torch.unique (slower sort-based unique) for better HBM utilization.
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
      TPC-H Q18. Hot path (memory-bound):
      - CuPy GPU radix sort + segmented reduce to compute per-order quantity
        sums in one pass over 60M lineitem rows — replaces sort-based
        torch.unique from the reference.
      - Triton fused filter kernel selects qualifying orders in one HBM pass
        over the ~15M unique-key table.
      - cuDF handles joins and string columns (stays on GPU, no PCIe transfer).

    Params:
      qty_threshold (float): HAVING sum(l_quantity) > threshold (default 300).
      limit (int): number of rows to return (default 100).
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    # Tensorize lineitem columns (zero-copy CuPy → Torch)
    l_orderkey_t = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)

    # Fused GPU group-sum + Triton filter
    big_keys_t, big_sums_t, _ = _query_core(l_orderkey_t, l_quantity_t, float(qty_threshold))

    # Build cuDF DataFrame of qualifying orderkeys + their total quantity
    # Zero-copy: torch tensor → CuPy array → cuDF Series (all HBM3, no PCIe)
    big_keys_cp = cp.asarray(big_keys_t)
    big_sums_cp = cp.asarray(big_sums_t)

    df_big = cudf.DataFrame({
        "o_orderkey": cudf.Series(big_keys_cp),
        "sum_qty":    cudf.Series(big_sums_cp),
    })

    # Semi-join: orders ⋈ big_orderkeys ⋈ customer (cuDF GPU joins)
    orders_filtered = df_orders.merge(
        df_big,
        on="o_orderkey",
        how="inner",
    )
    joined = orders_filtered.merge(
        df_customer[["c_custkey", "c_name"]],
        left_on="o_custkey",
        right_on="c_custkey",
        how="inner",
    )

    # Sort and truncate to limit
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
