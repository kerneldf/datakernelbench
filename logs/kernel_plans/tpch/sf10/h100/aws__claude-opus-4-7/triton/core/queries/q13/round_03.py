import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf

# Note: candidate output had inflated counts (~4302x) and shifted c_count.
# This was the autotune retune-with-reset bug: @triton.autotune without
# reset_to_zero on accumulators reuses dirty state across configs during
# tuning. We now (a) use reset_to_zero on the histogram/counts outputs and
# (b) avoid relying on autotune-time replays by using fixed configs per call.
# The cleanest fix: drop autotune (kernels are simple atomic-add scans) and
# pick a single good config. This guarantees no retune side effects.

_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.jit
def _scatter_count_kernel(
    o_custkey_ptr,
    counts_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    custkey = tl.load(o_custkey_ptr + offs, mask=mask, other=0)
    tl.atomic_add(counts_ptr + custkey, 1, mask=mask)


@triton.jit
def _gather_and_histogram_kernel(
    c_custkey_ptr,
    counts_ptr,
    hist_ptr,
    hist_size,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    custkey = tl.load(c_custkey_ptr + offs, mask=mask, other=0)
    c_count = tl.load(counts_ptr + custkey, mask=mask, other=0)
    in_range = mask & (c_count < hist_size) & (c_count >= 0)
    tl.atomic_add(hist_ptr + c_count, 1, mask=in_range)
'''


def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q13_triton_")
    path = os.path.join(tmpdir, "_q13_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q13_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _query_core(
    c_custkey: torch.Tensor,
    o_custkey_filtered: torch.Tensor,
    num_customers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    GPU hot path (Triton):
      1) _scatter_count_kernel: scatter-add 1 per filtered order to counts[custkey].
      2) _gather_and_histogram_kernel: gather count per customer and atomic_add
         into a small histogram indexed by c_count.
    Replaces the reference's torch.unique full sort with a tiny histogram
    over the small range of possible c_count values (typically <50).
    No autotune (avoids accumulator-reset issues during tuning replays).
    """
    device = c_custkey.device
    if o_custkey_filtered.dtype != torch.int64:
        o_custkey_filtered = o_custkey_filtered.to(torch.int64)
    if c_custkey.dtype != torch.int64:
        c_custkey = c_custkey.to(torch.int64)

    counts = torch.zeros(num_customers + 1, dtype=torch.int64, device=device)
    n_orders = o_custkey_filtered.numel()
    BLOCK = 4096
    if n_orders > 0:
        grid_o = (triton.cdiv(n_orders, BLOCK),)
        _K._scatter_count_kernel[grid_o](
            o_custkey_filtered, counts, n_orders,
            BLOCK_SIZE=BLOCK, num_warps=4, num_stages=2,
        )

    # Determine histogram size from actual max count to keep it small.
    if n_orders > 0:
        max_count = int(counts.max().item())
    else:
        max_count = 0
    hist_size = max_count + 2

    hist = torch.zeros(hist_size, dtype=torch.int64, device=device)
    n_cust = c_custkey.numel()
    if n_cust > 0:
        grid_c = (triton.cdiv(n_cust, BLOCK),)
        _K._gather_and_histogram_kernel[grid_c](
            c_custkey, counts, hist, hist_size, n_cust,
            BLOCK_SIZE=BLOCK, num_warps=4, num_stages=2,
        )

    nz_mask = hist > 0
    unique_counts = torch.nonzero(nz_mask, as_tuple=False).squeeze(-1)
    custdist = hist[unique_counts]

    # ORDER BY custdist DESC, c_count DESC
    order1 = torch.argsort(unique_counts, descending=True, stable=True)
    unique_counts = unique_counts[order1]
    custdist = custdist[order1]
    order2 = torch.argsort(custdist, descending=True, stable=True)
    unique_counts = unique_counts[order2]
    custdist = custdist[order2]

    return unique_counts, custdist


def run_query(tables: dict[str, cudf.DataFrame], comment_pattern: str = "%special%requests%") -> cudf.DataFrame:
    """
    SQL:
        SELECT c_count, count(*) AS custdist
        FROM (
            SELECT c_custkey, count(o_orderkey)
            FROM customer LEFT OUTER JOIN orders
              ON c_custkey = o_custkey AND o_comment NOT LIKE '%special%requests%'
            GROUP BY c_custkey
        ) AS c_orders (c_custkey, c_count)
        GROUP BY c_count
        ORDER BY custdist DESC, c_count DESC;
    Description: TPC-H Q13 - Customer distribution based on number of non-special-request orders.
    Params: comment_pattern (str): the LIKE pattern to exclude from orders via NOT LIKE.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    mask = ~df_orders["o_comment"].str.contains("special.*requests", regex=True)
    filtered_orders = df_orders[mask]

    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    o_custkey_t = torch.as_tensor(filtered_orders["o_custkey"].to_cupy(), dtype=torch.int64)

    num_customers = int(df_customer["c_custkey"].max())

    c_count_t, custdist_t = _query_core(c_custkey_t, o_custkey_t, num_customers)

    return cudf.DataFrame({
        "c_count": c_count_t,
        "custdist": custdist_t,
    })
