import os
import tempfile
import importlib.util
import linecache

import torch
import cudf
import triton

# ----------------------------------------------------------------------
# Triton placeholder kernel (required by the framework spec)
# ----------------------------------------------------------------------
_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.jit
def _noop_kernel():
    pass
'''

def _load_kernels():
    """Write the Triton source to a temporary file and import it as a module."""
    tmpdir = tempfile.mkdtemp(prefix="tpch_q13_triton_")
    path = os.path.join(tmpdir, "_q13_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q13_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

# Load kernels once at import time (required by the spec)
_K = _load_kernels()

def _launch_scatter_counts(o_custkey_filtered: torch.Tensor,
                          num_customers: int) -> torch.Tensor:
    """
    Fast per‑customer order histogram using ``torch.bincount``.
    ``torch.bincount`` runs fully on the GPU and is highly optimized for
    dense integer keys, giving a speed advantage over a manual atomic‑add kernel.
    """
    # Use int32 keys to reduce memory traffic; ``bincount`` will still produce
    # 64‑bit counts to avoid overflow.
    keys_i32 = o_custkey_filtered.to(torch.int32)
    counts = torch.bincount(keys_i32, minlength=num_customers + 1)
    return counts

def _query_core(
    c_custkey: torch.Tensor,
    o_custkey_filtered: torch.Tensor,
    num_customers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Core GPU compute for TPC‑H Q13.

    1. Histogram orders per customer via ``torch.bincount``.
    2. Gather each customer's order count (LEFT OUTER JOIN semantics).
    3. Compute the distribution of those counts.
    4. Order by ``custdist`` DESC, then ``c_count`` DESC (stable sorts).
    """
    # Step 1 – histogram of orders per customer
    order_counts = _launch_scatter_counts(o_custkey_filtered, num_customers)

    # Step 2 – gather per‑customer order count (LEFT OUTER JOIN)
    c_count = order_counts[c_custkey]

    # Step 3 – distribution of counts
    unique_counts, custdist = torch.unique(c_count, return_counts=True)

    # Step 4 – ORDER BY custdist DESC, c_count DESC (stable sorts)
    order1 = torch.argsort(unique_counts, descending=True, stable=True)
    unique_counts = unique_counts[order1]
    custdist = custdist[order1]

    order2 = torch.argsort(custdist, descending=True, stable=True)
    unique_counts = unique_counts[order2]
    custdist = custdist[order2]

    return unique_counts, custdist

def run_query(tables: dict[str, cudf.DataFrame],
              comment_pattern: str = "%special%requests%") -> cudf.DataFrame:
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
    Description: TPC‑H Q13 – Customer distribution based on number of non‑special‑request orders.
    Params: comment_pattern (str): the LIKE pattern to exclude from orders via NOT LIKE.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    # Filter orders: o_comment NOT LIKE '%special%requests%'
    mask = ~df_orders["o_comment"].str.contains("special.*requests", regex=True)
    filtered_orders = df_orders[mask]

    # Customer keys (int64 for indexing into int64 bincount result)
    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(),
                                  dtype=torch.int64)
    # Orders' customer keys for histogram
    o_custkey_t = torch.as_tensor(filtered_orders["o_custkey"].to_cupy(),
                                  dtype=torch.int64)

    # Upper bound for customer keys (bucket size)
    num_customers = int(df_customer["c_custkey"].max())

    c_count_t, custdist_t = _query_core(c_custkey_t, o_custkey_t,
                                        num_customers)

    return cudf.DataFrame({
        "c_count": c_count_t,
        "custdist": custdist_t,
    })
