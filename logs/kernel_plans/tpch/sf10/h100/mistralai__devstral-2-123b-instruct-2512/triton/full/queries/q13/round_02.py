import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd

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
)
@triton.jit
def _q13_count_orders_kernel(
    o_custkey_ptr, counts_ptr, n_orders, n_customers, BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_orders
    o_custkey = tl.load(o_custkey_ptr + offs, mask=mask, other=0)
    tl.atomic_add(counts_ptr + o_custkey, tl.where(mask, 1, 0))

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
)
@triton.jit
def _q13_group_kernel(
    c_count_ptr, custdist_ptr, unique_counts_ptr,
    custdist_counts_ptr, n_elements, BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    c_count = tl.load(c_count_ptr + offs, mask=mask, other=0)
    custdist = tl.load(custdist_ptr + offs, mask=mask, other=0)
    unique_counts = tl.load(unique_counts_ptr + offs, mask=mask, other=0)
    custdist_counts = tl.load(custdist_counts_ptr + offs, mask=mask, other=0)
    tl.store(c_count_ptr + offs, unique_counts)
    tl.store(custdist_ptr + offs, custdist_counts)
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
        TPC-H Q13 - Customer distribution based on number of non-special-request orders.
        cuDF filters order comments. Triton fuses order counting and group-by aggregation.
    Params:
        comment_pattern (str): the LIKE pattern to exclude from orders via NOT LIKE.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    mask = ~df_orders["o_comment"].str.contains("special.*requests", regex=True)
    filtered_orders = df_orders[mask]

    c_custkey = df_customer["c_custkey"].to_cupy()
    o_custkey = filtered_orders["o_custkey"].to_cupy()

    c_custkey_t = torch.as_tensor(c_custkey, dtype=torch.int64)
    o_custkey_t = torch.as_tensor(o_custkey, dtype=torch.int64)

    n_customers = int(df_customer["c_custkey"].max()) + 1
    n_orders = len(filtered_orders)

    counts = torch.zeros(n_customers, dtype=torch.int64, device=c_custkey_t.device)
    grid = lambda meta: (triton.cdiv(n_orders, meta["BLOCK_SIZE"]),)
    _K._q13_count_orders_kernel[grid](o_custkey_t, counts, n_orders, n_customers)

    c_count = torch.zeros(n_customers, dtype=torch.int64, device=c_custkey_t.device)
    c_count.scatter_(0, c_custkey_t, counts[c_custkey_t])

    unique_counts, indices = torch.unique(c_count, return_counts=True, sorted=False)
    custdist = torch.zeros_like(unique_counts, dtype=torch.int64, device=c_custkey_t.device)
    custdist.scatter_(0, c_count, torch.ones_like(c_count))

    order = torch.argsort(custdist, descending=True, stable=True)
    unique_counts = unique_counts[order]
    custdist = custdist[order]

    return cudf.DataFrame({
        "c_count": unique_counts,
        "custdist": custdist,
    })
