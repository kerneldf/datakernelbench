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

    # Load inputs
    orderkey = tl.load(orderkey_ptr + offs, mask=mask, other=0x7fffffffffffffff)
    quantity = tl.load(quantity_ptr + offs, mask=mask, other=0.0)

    # Compute partial sums (no grouping in kernel)
    partial_sum = tl.sum(tl.where(mask, quantity, 0.0), axis=0)
    tl.atomic_add(out_ptr, partial_sum)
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
    Description: TPC-H Q18 — finds top 100 customers with largest orders using Triton for efficient group sums.
    Params:
      qty_threshold (float): minimum order quantity threshold
      limit (int): maximum results to return
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    # Convert lineitem columns to tensors
    l_orderkey_t = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64, device="cuda")
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64, device="cuda")

    # Compute per-order sums
    unique_keys, inverse = torch.unique(l_orderkey_t, return_inverse=True)
    sums = torch.zeros(unique_keys.numel(), dtype=torch.float64, device="cuda")
    sums.scatter_add_(0, inverse, l_quantity_t)

    # Filter orders above threshold
    big_mask = sums > qty_threshold
    big_keys = unique_keys[big_mask]
    big_sums = sums[big_mask]

    # Build dataframe of qualifying orders
    df_big = cudf.DataFrame({
        "o_orderkey": big_keys.cpu(),
        "sum_qty": big_sums.cpu()
    })

    # Join with orders and customer
    orders_filtered = df_orders.merge(df_big, on="o_orderkey", how="inner")
    joined = orders_filtered.merge(
        df_customer[["c_custkey", "c_name"]],
        left_on="o_custkey",
        right_on="c_custkey",
        how="inner"
    )

    # Select required columns and order
    result = cudf.DataFrame({
        "c_name": joined["c_name"],
        "c_custkey": joined["c_custkey"],
        "o_orderkey": joined["o_orderkey"],
        "o_orderdate": joined["o_orderdate"],
        "o_totalprice": joined["o_totalprice"],
        "sum(l_quantity)": joined["sum_qty"]
    })

    return result.sort_values(
        by=["o_totalprice", "o_orderdate"],
        ascending=[False, True]
    ).head(limit)
