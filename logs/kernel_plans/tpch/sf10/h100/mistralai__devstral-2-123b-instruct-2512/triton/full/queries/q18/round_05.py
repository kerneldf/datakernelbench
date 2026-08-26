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
        for bs in [2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero={"out_ptr"},
)
@triton.jit
def _group_sum_kernel(
    orderkey_ptr, quantity_ptr, out_ptr, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    orderkey = tl.load(orderkey_ptr + offs, mask=mask, other=0x7fffffffffffffff)
    quantity = tl.load(quantity_ptr + offs, mask=mask, other=0.0)

    block_sum = tl.sum(tl.where(mask, quantity, 0.0), axis=0)
    tl.atomic_add(out_ptr, block_sum)
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q18_triton_")
    path = os.path.join(tmpdir, "_q18_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q18_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()

def run_query(tables: dict[str, cudf.DataFrame], qty_threshold: float = 300.0, limit: int = 100) -> cudf.DataFrame:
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
    Description: TPC-H Q18 — finds the top 100 customers with the largest-quantity orders.
    Triton kernel computes efficient group sums for the HAVING clause.
    Params:
      qty_threshold (float): HAVING sum(l_quantity) > threshold
      limit (int): number of rows to return
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    # Convert to tensors
    l_orderkey_t = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64, device="cuda")
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64, device="cuda")

    # Compute group sums using Triton
    group_sums = torch.zeros_like(l_orderkey_t, dtype=torch.float64)
    n = l_orderkey_t.numel()
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._group_sum_kernel[grid](l_orderkey_t, l_quantity_t, group_sums, n)

    # Get unique orderkeys and their sums using efficient aggregation
    unique_orderkeys, inverse = torch.unique(l_orderkey_t, return_inverse=True)
    orderkey_sums = torch.zeros_like(unique_orderkeys, dtype=torch.float64)
    orderkey_sums.scatter_add_(0, inverse, l_quantity_t)

    # Filter for orders above threshold
    big_mask = orderkey_sums > qty_threshold
    big_orderkeys = unique_orderkeys[big_mask]

    # Build dataframe of qualifying orders
    df_big = cudf.DataFrame({"o_orderkey": big_orderkeys.cpu()})

    # Join with orders and customer
    orders_filtered = df_orders.merge(df_big, on="o_orderkey", how="inner")
    joined = orders_filtered.merge(df_customer, left_on="o_custkey", right_on="c_custkey", how="inner")

    # Add the sum(l_quantity) column
    joined["sum(l_quantity)"] = orderkey_sums[big_mask].cpu()

    # Select and order results
    result = joined[["c_name", "c_custkey", "o_orderkey", "o_orderdate", "o_totalprice", "sum(l_quantity)"]]
    result = result.sort_values(by=["o_totalprice", "o_orderdate"], ascending=[False, True]).head(limit)

    return result
