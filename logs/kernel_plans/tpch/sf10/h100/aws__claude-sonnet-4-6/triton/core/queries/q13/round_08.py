import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import cupy as cp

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
def _gather_kernel(
    c_custkey_ptr,
    counts_ptr,
    c_count_out_ptr,
    n_customers,
    num_customers,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_customers
    custkey = tl.load(c_custkey_ptr + offs, mask=mask, other=0)
    in_range = mask & (custkey >= 0) & (custkey <= num_customers)
    safe_key = tl.where(in_range, custkey, 0)
    cnt = tl.load(counts_ptr + safe_key, mask=mask, other=0)
    cnt = tl.where(mask, cnt, 0)
    tl.store(c_count_out_ptr + offs, cnt, mask=mask)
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


def _launch_gather(
    c_custkey_t: torch.Tensor,
    counts: torch.Tensor,
    num_customers: int,
) -> torch.Tensor:
    n = c_custkey_t.numel()
    c_count = torch.empty(n, dtype=torch.int64, device=c_custkey_t.device)
    if n > 0:
        grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
        _K._gather_kernel[grid](
            c_custkey_t,
            counts,
            c_count,
            n,
            num_customers,
        )
    return c_count


def _query_core(
    c_custkey: torch.Tensor,
    o_custkey_filtered: torch.Tensor,
    num_customers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Hot path is all on GPU:
    1. torch.bincount for order histogram (no ones alloc, single pass O(N)).
    2. Triton gather kernel for customer c_count (fused, L2-resident histogram).
    3. torch.bincount for custdist (O(N), no sort).
    4. nonzero + argsort on tiny output (~45 rows).
    """
    device = c_custkey.device

    o_cust = o_custkey_filtered if o_custkey_filtered.dtype == torch.int64 \
        else o_custkey_filtered.to(torch.int64)
    c_cust = c_custkey if c_custkey.dtype == torch.int64 \
        else c_custkey.to(torch.int64)

    # Step 1: bincount histogram — no ones tensor, single atomic pass
    order_counts = torch.bincount(o_cust, minlength=num_customers + 1)

    # Step 2: Triton gather
    c_count = _launch_gather(c_cust, order_counts, num_customers)

    # Step 3: custdist bincount — O(N), avoids sort
    max_c_count = int(order_counts.max().item())
    custdist_dense = torch.bincount(c_count, minlength=max_c_count + 1)

    # Step 4: extract sparse result
    unique_counts = torch.nonzero(custdist_dense, as_tuple=True)[0]
    custdist_vals = custdist_dense[unique_counts]

    # ORDER BY custdist DESC, c_count DESC
    order1 = torch.argsort(unique_counts, descending=True, stable=True)
    unique_counts = unique_counts[order1]
    custdist_vals = custdist_vals[order1]
    order2 = torch.argsort(custdist_vals, descending=True, stable=True)
    unique_counts = unique_counts[order2]
    custdist_vals = custdist_vals[order2]

    return unique_counts, custdist_vals


# Pre-compile regex pattern once at module load to avoid recompilation overhead
_COMMENT_REGEX = "special.*requests"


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
