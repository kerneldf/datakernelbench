import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf

# ----------------------------------------------------------------------
# Triton kernel source – must reside on disk to be compiled by Triton.
# ----------------------------------------------------------------------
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
    key=["num_orders"],
    reset_to_zero=["order_counts_ptr"],
)
@triton.jit
def _count_orders_kernel(
    o_custkey_ptr,
    order_counts_ptr,
    num_orders,
    num_customers_plus_one,
    BLOCK_SIZE: tl.constexpr,
):
    """Count filtered orders per customer using atomic increments."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < num_orders

    # Load the customer key for each order (int64)
    custkey = tl.load(o_custkey_ptr + offs, mask=mask, other=0)

    # Atomic increment of the counter for this customer.
    # The counter array is sized (num_customers+1), indexed by custkey.
    tl.atomic_add(order_counts_ptr + custkey, 1)
'''

def _load_kernels():
    """Write the kernel source to a temporary file and load it as a module."""
    tmpdir = tempfile.mkdtemp(prefix="q13_triton_")
    path = os.path.join(tmpdir, "_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()

# ----------------------------------------------------------------------
# Host‑side launcher for the counting kernel.
# ----------------------------------------------------------------------
def _count_orders(
    o_custkey: torch.Tensor,
    num_customers: int,
) -> torch.Tensor:
    """
    Returns a 1‑D int64 tensor `order_counts` of length (num_customers+1)
    where order_counts[i] = number of filtered orders belonging to customer i.
    """
    n = o_custkey.numel()
    # Allocate zero‑initialised counter array.
    order_counts = torch.zeros(
        num_customers + 1, dtype=torch.int64, device=o_custkey.device
    )
    # Grid: one block per tile of BLOCK_SIZE elements.
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._count_orders_kernel[grid](
        o_custkey,
        order_counts,
        n,
        num_customers + 1,
    )
    return order_counts


# ----------------------------------------------------------------------
# Core computation – replaces the PyTorch scatter‑add / unique sequence.
# ----------------------------------------------------------------------
def _query_core(
    c_custkey: torch.Tensor,
    o_custkey_filtered: torch.Tensor,
    num_customers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Count filtered orders per customer (Triton kernel), then compute the
    distribution of these counts (unique + frequency).  Finally sort by
    frequency descending, then count descending – identical to the reference.
    """
    # 1) Count orders per customer using the fused Triton kernel.
    order_counts = _count_orders(o_custkey_filtered, num_customers)

    # 2) Gather the count for each customer (LEFT OUTER JOIN semantics).
    c_count = order_counts[c_custkey.to(torch.int64)]

    # 3) Group by c_count → custdist = count(*)
    unique_counts, custdist = torch.unique(c_count, return_counts=True)

    # 4) ORDER BY custdist DESC, c_count DESC (stable sorts).
    order1 = torch.argsort(unique_counts, descending=True, stable=True)
    unique_counts = unique_counts[order1]
    custdist = custdist[order1]

    order2 = torch.argsort(custdist, descending=True, stable=True)
    unique_counts = unique_counts[order2]
    custdist = custdist[order2]

    return unique_counts, custdist


# ----------------------------------------------------------------------
# Query entry point – same signature and semantics as the reference.
# ----------------------------------------------------------------------
def run_query(
    tables: dict[str, cudf.DataFrame],
    comment_pattern: str = "%special%requests%",
) -> cudf.DataFrame:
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
    Description: TPC-H Q13 - Customer distribution based on number of
                 non‑special‑request orders.
    Params: comment_pattern (str): the LIKE pattern to exclude from orders
            via NOT LIKE.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    # Filter orders: o_comment NOT LIKE '%special%requests%'
    # Convert SQL LIKE pattern to regex: % -> .*
    mask = ~df_orders["o_comment"].str.contains("special.*requests", regex=True)
    filtered_orders = df_orders[mask]

    # Prepare GPU tensors.
    c_custkey_t = torch.as_tensor(
        df_customer["c_custkey"].to_cupy(), dtype=torch.int64
    )
    o_custkey_t = torch.as_tensor(
        filtered_orders["o_custkey"].to_cupy(), dtype=torch.int64
    )

    # Upper bound for bucket size – max customer key.
    num_customers = int(df_customer["c_custkey"].max())

    # Run the Triton‑accelerated core.
    c_count_t, custdist_t = _query_core(c_custkey_t, o_custkey_t, num_customers)

    return cudf.DataFrame({
        "c_count": c_count_t,
        "custdist": custdist_t,
    })
