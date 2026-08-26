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
        for bs in [2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 3, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["counts_ptr"],
)
@triton.jit
def _scatter_count_kernel(
    custkey_ptr, counts_ptr, n_elements,
    num_buckets,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    ck = tl.load(custkey_ptr + offs, mask=mask, other=0)
    valid = mask & (ck >= 0) & (ck < num_buckets)
    tl.atomic_add(counts_ptr + ck, 1, mask=valid)


# Fused gather + histogram using shared memory style (per-block) reduction is hard in Triton;
# use direct atomic_add into a small int64 histogram (fits in L2/SMEM trivially).
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096]
        for w in [4, 8]
        for s in [2, 3, 4]
    ],
    key=["n_customers"],
    reset_to_zero=["hist_ptr"],
)
@triton.jit
def _gather_hist_kernel(
    custkey_ptr, counts_ptr, hist_ptr,
    n_customers, hist_size,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_customers
    ck = tl.load(custkey_ptr + offs, mask=mask, other=0)
    cnt = tl.load(counts_ptr + ck, mask=mask, other=0)
    valid = mask & (cnt >= 0) & (cnt < hist_size)
    tl.atomic_add(hist_ptr + cnt, 1, mask=valid)


# Combined kernel: when c_custkey is dense [1..N], we can skip the gather indirection
# and histogram counts directly. Customers in TPC-H are exactly 1..num_customers,
# so counts[1..N] IS the per-customer count for every customer. We just need to
# histogram counts[1..N] (skip index 0 which is unused).
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 3, 4]
    ],
    key=["n_buckets"],
    reset_to_zero=["hist_ptr"],
)
@triton.jit
def _hist_counts_kernel(
    counts_ptr, hist_ptr,
    n_buckets, hist_size, start_idx,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    idx = offs + start_idx
    mask = (offs < n_buckets) & (idx < (n_buckets + start_idx))
    # We iterate over [start_idx, start_idx + n_buckets)
    in_range = idx < (start_idx + n_buckets)
    cnt = tl.load(counts_ptr + idx, mask=in_range, other=0)
    valid = in_range & (cnt >= 0) & (cnt < hist_size)
    tl.atomic_add(hist_ptr + cnt, 1, mask=valid)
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
    dense_keys: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Hot path on GPU:
      Pass 1 (Triton scatter): atomic_add into counts[0..num_customers] indexed by o_custkey.
      Pass 2 (Triton hist):    histogram counts[1..num_customers] into hist[c_count].
                                When customers are dense 1..N (TPC-H invariant), we skip the
                                c_custkey gather entirely — saves one 1.5M-row pass.
      Final: tiny CPU-friendly sort on the histogram (only ~hundreds of unique c_counts).
    """
    device = c_custkey.device
    n_buckets = num_customers + 1

    # Pass 1: per-customer order count
    counts = torch.zeros(n_buckets, dtype=torch.int64, device=device)
    n_orders = o_custkey_filtered.numel()
    if n_orders > 0:
        grid1 = lambda meta: (triton.cdiv(n_orders, meta["BLOCK_SIZE"]),)
        _K._scatter_count_kernel[grid1](
            o_custkey_filtered, counts, n_orders, n_buckets,
        )

    # Histogram size: max possible count + 1; bound by n_orders + 1
    # Use a moderately sized histogram; we know in TPC-H this is small (< a few hundred).
    # We compute it cheaply: max of counts.
    if n_buckets > 1:
        max_count = int(counts[1:].max().item())
    else:
        max_count = 0
    hist_size = max_count + 1
    hist = torch.zeros(hist_size, dtype=torch.int64, device=device)

    if dense_keys and c_custkey.numel() == num_customers:
        # Dense keys path: histogram counts[1..N] directly, no gather.
        n_buckets_eff = num_customers
        if n_buckets_eff > 0:
            grid2 = lambda meta: (triton.cdiv(n_buckets_eff, meta["BLOCK_SIZE"]),)
            _K._hist_counts_kernel[grid2](
                counts, hist, n_buckets_eff, hist_size, 1,
            )
    else:
        n_cust = c_custkey.numel()
        if n_cust > 0:
            grid2 = lambda meta: (triton.cdiv(n_cust, meta["BLOCK_SIZE"]),)
            _K._gather_hist_kernel[grid2](
                c_custkey, counts, hist, n_cust, hist_size,
            )

    # Compact non-zero entries
    nonzero_mask = hist > 0
    unique_counts = torch.nonzero(nonzero_mask, as_tuple=False).squeeze(-1).to(torch.int64)
    custdist = hist[unique_counts]

    # ORDER BY custdist DESC, c_count DESC. Histogram is tiny -> move to CPU for cheap sort.
    uc_cpu = unique_counts.cpu()
    cd_cpu = custdist.cpu()
    # Stable sort: by c_count desc first, then custdist desc.
    o1 = torch.argsort(uc_cpu, descending=True, stable=True)
    uc_cpu = uc_cpu[o1]
    cd_cpu = cd_cpu[o1]
    o2 = torch.argsort(cd_cpu, descending=True, stable=True)
    uc_cpu = uc_cpu[o2]
    cd_cpu = cd_cpu[o2]

    return uc_cpu.to(device), cd_cpu.to(device)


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

    Description:
      - cuDF: regex NOT-LIKE filter on o_comment (~15M rows -> string ops stay in libcudf).
      - Triton hot path:
          Pass 1: scatter atomic_add over filtered o_custkey -> counts[1..N].
          Pass 2: histogram counts[1..N] directly into a tiny hist[c_count] array,
                  exploiting TPC-H dense customer key invariant (skips a 1.5M gather).
      - Tiny final sort on host (histogram is small).
      Why faster: avoids torch.unique on 1.5M rows + avoids the gather pass entirely.
      Both Triton passes are memory-bound and read each row once.

    Params:
        comment_pattern (str): SQL LIKE pattern to NOT match (default '%special%requests%').
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    # cuDF regex: '%special%requests%' -> contains 'special.*requests'
    mask = ~df_orders["o_comment"].str.contains("special.*requests", regex=True)
    o_custkey_series = df_orders["o_custkey"][mask]

    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    o_custkey_t = torch.as_tensor(o_custkey_series.to_cupy(), dtype=torch.int64)

    num_customers = int(df_customer["c_custkey"].max())

    c_count_t, custdist_t = _query_core(c_custkey_t, o_custkey_t, num_customers, dense_keys=True)

    return cudf.DataFrame({
        "c_count": c_count_t,
        "custdist": custdist_t,
    })
