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
    num_customers,
    BLOCK_SIZE: tl.constexpr,
):
    """Count filtered orders per customer using atomic increments."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < num_orders

    custkey = tl.load(o_custkey_ptr + offs, mask=mask, other=0)
    tl.atomic_add(order_counts_ptr + custkey, 1)

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_keys"],
    reset_to_zero=["unique_counts_ptr"],
)
@triton.jit
def _compute_count_histogram_kernel(
    c_count_ptr,
    unique_counts_ptr,
    custdist_ptr,
    n_keys,
    BLOCK_SIZE: tl.constexpr,
):
    """Compute histogram of c_count values (how many customers have each count)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_keys

    cval = tl.load(c_count_ptr + offs, mask=mask, other=0)
    tl.atomic_add(unique_counts_ptr + cval, 1)
'''

def _load_kernels():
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

def _count_orders(o_custkey: torch.Tensor, num_customers: int) -> torch.Tensor:
    n = o_custkey.numel()
    order_counts = torch.zeros(num_customers + 1, dtype=torch.int64, device=o_custkey.device)
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._count_orders_kernel[grid](o_custkey, order_counts, n, num_customers + 1)
    return order_counts

def _compute_histogram(c_count: torch.Tensor, max_count: int) -> tuple[torch.Tensor, torch.Tensor]:
    n = c_count.numel()
    unique_counts = torch.zeros(max_count + 1, dtype=torch.int64, device=c_count.device)
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._compute_count_histogram_kernel[grid](c_count, unique_counts, torch.zeros(1, dtype=torch.int64, device=c_count.device), n)
    nonzero = torch.nonzero(unique_counts, as_tuple=False).squeeze()
    if nonzero.numel() == 0:
        return torch.tensor([], dtype=torch.int64, device=c_count.device), torch.tensor([], dtype=torch.int64, device=c_count.device)
    custdist = unique_counts[nonzero]
    return nonzero, custdist

def _query_core(
    c_custkey: torch.Tensor,
    o_custkey_filtered: torch.Tensor,
    num_customers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    # 1) Count orders per customer using Triton kernel.
    order_counts = _count_orders(o_custkey_filtered, num_customers)
    c_count = order_counts[c_custkey.to(torch.int64)]
    # 2) Use Triton kernel to compute histogram (group by c_count).
    max_count = int(o_custkey_filtered.numel())
    unique_counts, custdist = _compute_histogram(c_count, max_count)
    # 3) ORDER BY custdist DESC, c_count DESC.
    order1 = torch.argsort(unique_counts, descending=True, stable=True)
    unique_counts = unique_counts[order1]
    custdist = custdist[order1]
    order2 = torch.argsort(custdist, descending=True, stable=True)
    unique_counts = unique_counts[order2]
    custdist = custdist[order2]
    return unique_counts, custdist

def run_query(
    tables: dict[str, cudf.DataFrame],
    comment_pattern: str = "%special%requests%",
) -> cudf.DataFrame:
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    mask = ~df_orders["o_comment"].str.contains("special.*requests", regex=True)
    filtered_orders = df_orders[mask]
    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    o_custkey_t = torch.as_tensor(filtered_orders["o_custkey"].to_cupy(), dtype=torch.int64)
    num_customers = int(df_customer["c_custkey"].max())
    c_count_t, custdist_t = _query_core(c_custkey_t, o_custkey_t, num_customers)
    return cudf.DataFrame({"c_count": c_count_t, "custdist": custdist_t})
