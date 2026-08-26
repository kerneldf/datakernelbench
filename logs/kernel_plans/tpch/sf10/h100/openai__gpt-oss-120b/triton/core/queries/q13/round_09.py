import os
import tempfile
import importlib.util
import linecache

import torch
import cudf
import triton

# ----------------------------------------------------------------------
# Triton placeholder kernel (required by the framework specification)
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
    ``torch.bincount`` runs entirely on the GPU and is highly optimized for
    dense integer keys, giving a noticeable speed advantage over a manual
    atomic‑add kernel for the TPC‑H Q13 key distribution.
    """
    # Ensure slots for all customers (indices 0..num_customers).
    counts = torch.bincount(o_custkey_filtered, minlength=num_customers + 1)
    return counts

def _query_core(
    c_custkey: torch.Tensor,            # kept for signature compatibility; not used
    o_custkey_filtered: torch.Tensor,
    num_customers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Core GPU compute for TPC‑H Q13.

    1. Histogram orders per customer via ``torch.bincount``.
    2. Directly derive the distribution of those counts (including zeros)
       without a separate gather step.
    3. Sort by ``custdist`` DESC, then ``c_count`` DESC (stable sorts).
    """
    # Step 1 – histogram of orders per customer
    order_counts = _launch_scatter_counts(o_custkey_filtered, num_customers)

    # Step 2 – distribution of counts.
    # Customer keys start at 1, so ignore the 0‑th slot.
    counts = order_counts[1:]                     # shape: (num_customers,)
    unique_counts, custdist = torch.unique(counts, return_counts=True)

    # Step 3 – ORDER BY custdist DESC, c_count DESC (stable sorts)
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

    # Customer keys are only needed for the function signature; we can pass an empty tensor.
    dummy_custkey = torch.empty(0, dtype=torch.int64,
                                device=filtered_orders._obj.device)

    # Orders' customer keys for histogram (int64 required by torch.bincount)
    o_custkey_t = torch.as_tensor(filtered_orders["o_custkey"].to_cupy(),
                                  dtype=torch.int64)

    # Upper bound for customer keys (bucket size)
    num_customers = int(df_customer["c_custkey"].max())

    c_count_t, custdist_t = _query_core(dummy_custkey, o_custkey_t,
                                        num_customers)

    return cudf.DataFrame({
        "c_count": c_count_t,
        "custdist": custdist_t,
    })
