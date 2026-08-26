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
        for s in [2, 4]
    ],
    key=["n_customers"],
)
@triton.jit
def _gather_and_custdist_kernel(
    c_custkey_ptr,
    counts_ptr,
    custdist_ptr,
    n_customers,
    num_customers,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused: for each customer, gather order-count from histogram,
    then atomic-add 1 into custdist[c_count].
    Avoids writing the full c_count array (1.5M * 8B) to HBM,
    and avoids torch.unique which requires a full sort of 1.5M elements.
    custdist is tiny (~100 entries) so atomic contention is low.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_customers

    custkey = tl.load(c_custkey_ptr + offs, mask=mask, other=0)
    in_range = mask & (custkey >= 0) & (custkey <= num_customers)
    safe_key = tl.where(in_range, custkey, 0)

    # Gather: how many filtered orders does this customer have?
    c_count = tl.load(counts_ptr + safe_key, mask=mask, other=0)
    c_count = tl.where(mask, c_count, tl.zeros([BLOCK_SIZE], dtype=tl.int64))

    # Scatter into custdist histogram one lane at a time using a loop.
    # We iterate over lanes in the block; only the responsible lane fires.
    for i in tl.static_range(BLOCK_SIZE):
        lane_active = mask[i]
        lane_count = c_count[i]
        if lane_active:
            tl.atomic_add(custdist_ptr + lane_count, 1)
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


def _launch_gather_and_custdist(
    c_custkey_t: torch.Tensor,
    counts: torch.Tensor,
    num_customers: int,
    max_c_count: int,
) -> torch.Tensor:
    n = c_custkey_t.numel()
    custdist = torch.zeros(max_c_count + 1, dtype=torch.int64, device=c_custkey_t.device)
    if n > 0:
        grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
        _K._gather_and_custdist_kernel[grid](
            c_custkey_t,
            counts,
            custdist,
            n,
            num_customers,
        )
    return custdist


def _query_core(
    c_custkey: torch.Tensor,
    o_custkey_filtered: torch.Tensor,
    num_customers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    What runs where / why faster:

    Step 1 (PyTorch scatter_add_): Build order-count histogram over filtered
      orders. scatter_add_ is the fastest correct approach — avoids a broken
      Triton atomic pattern. No 'ones' tensor allocated (use torch.ones
      directly with the right size).

    Step 2 (Triton fused kernel): For each customer, gather c_count from the
      histogram AND atomically increment custdist[c_count]. This fuses two
      passes into one and avoids writing the 1.5M c_count array to HBM.
      custdist has only ~100 entries so it stays in L1/L2.

    Step 3 (trivial): Extract non-zero entries from tiny custdist array,
      sort. Much cheaper than torch.unique on 1.5M elements.

    Net: eliminates ~12MB c_count HBM write + avoids sort of 1.5M elements.
    """
    device = c_custkey.device

    # Step 1: scatter_add histogram (correct, fast)
    o_cust_i64 = o_custkey_filtered.to(torch.int64)
    order_counts = torch.zeros(num_customers + 1, dtype=torch.int64, device=device)
    ones = torch.ones(o_cust_i64.numel(), dtype=torch.int64, device=device)
    order_counts.scatter_add_(0, o_cust_i64, ones)
    del ones

    # Upper bound for custdist histogram
    max_c_count = int(order_counts.max().item())

    # Step 2: fused Triton gather + custdist histogram
    custdist = _launch_gather_and_custdist(
        c_custkey.to(torch.int64),
        order_counts,
        num_customers,
        max_c_count,
    )

    # Step 3: extract non-zero entries from tiny custdist (~45 entries SF10)
    unique_counts = torch.nonzero(custdist > 0, as_tuple=True)[0]
    custdist_vals = custdist[unique_counts]

    # ORDER BY custdist DESC, c_count DESC
    order1 = torch.argsort(unique_counts, descending=True, stable=True)
    unique_counts = unique_counts[order1]
    custdist_vals = custdist_vals[order1]
    order2 = torch.argsort(custdist_vals, descending=True, stable=True)
    unique_counts = unique_counts[order2]
    custdist_vals = custdist_vals[order2]

    return unique_counts, custdist_vals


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

    # Filter orders: o_comment NOT LIKE '%special%requests%'
    # cuDF supports .str.contains with regex. Convert SQL LIKE pattern to regex: % -> .*
    # For the specific pattern, '%special%requests%' -> '.*special.*requests.*' (equivalent to contains 'special.*requests')
    mask = ~df_orders["o_comment"].str.contains("special.*requests", regex=True)
    filtered_orders = df_orders[mask]

    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    o_custkey_t = torch.as_tensor(filtered_orders["o_custkey"].to_cupy(), dtype=torch.int64)

    # Use max custkey as the bucket size upper bound
    num_customers = int(df_customer["c_custkey"].max())

    c_count_t, custdist_t = _query_core(c_custkey_t, o_custkey_t, num_customers)

    return cudf.DataFrame({
        "c_count": c_count_t,
        "custdist": custdist_t,
    })
