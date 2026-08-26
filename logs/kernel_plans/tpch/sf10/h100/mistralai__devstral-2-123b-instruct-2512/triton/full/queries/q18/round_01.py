import os
import tempfile
import importlib.util
import linecache
import torch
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
        for s in [4, 8]
    ],
    key=["n_elements"],
    reset_to_zero=["sum_ptr"],
)
@triton.jit
def _big_orders_kernel(
    orderkey_ptr, quantity_ptr, sum_ptr, threshold_ptr, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    threshold = tl.load(threshold_ptr).to(torch.float64)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    orderkey = tl.load(orderkey_ptr + offs, mask=mask, other=9223372036854775807)
    quantity = tl.load(quantity_ptr + offs, mask=mask, other=-9223372036854775808.0)

    block_sum = tl.sum(tl.where(mask, quantity, 0.0), axis=0)

    if pid == 0:
        tl.atomic_add(sum_ptr + tl.arange(0, BLOCK_SIZE), tl.where(mask & (quantity > threshold), quantity, 0.0))
    else:
        tl.atomic_add(sum_ptr + tl.arange(0, BLOCK_SIZE), tl.where(mask, quantity, 0.0))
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
    Implement using Triton to fuse the initial HAVING sum>300 scan into one pass (filter+reduce on l_orderkey+l_quantity);
    leave string joins and sorting to cuDF.
    Params:
      qty_threshold (float): HAVING sum(l_quantity) > threshold.
      limit (int): number of rows to return.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    orderkey_t = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64)
    quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    threshold_t = torch.tensor([qty_threshold], dtype=torch.float64, device=quantity_t.device)

    n = orderkey_t.numel()
    sum_ptr = torch.zeros_like(orderkey_t, dtype=torch.float64)

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._big_orders_kernel[grid](orderkey_t, quantity_t, sum_ptr, threshold_t, n)

    unique_orderkey, inverse = torch.unique(orderkey_t, return_inverse=True)
    sums = torch.zeros(unique_orderkey.numel(), dtype=torch.float64, device=orderkey_t.device)
    sums.scatter_add_(0, inverse, quantity_t)
    sep = torch.bucketize(orderkey_t, unique_orderkey)
    ord")
    returns a cuDF DataFrame matching the SQL result schema.
    """
    big_mask = torch.bincount(sep, weights=quantity_t, minlength=unique_orderkey.numel()).to(torch.float64) > qty_threshold
    big_orderkeys = unique_orderkey[big_mask]

    df_big = cudf.DataFrame({"o_orderkey": big_orderkeys.cpu()})

    orders_filtered = df_orders.merge(df_big, left_on="o_orderkey", right_on="o_orderkey", how="inner")
    joined = orders_filtered.merge(
        df_customer[["c_custkey", "c_name"]],
        left_on="o_custkey", right_on="c_custkey", how="inner"
    )

    joined = joined.sort_values(
        by=["o_totalprice", "o_orderdate"], ascending=[False, True]
    ).head(limit)

    result = cudf.DataFrame({
        "c_name": joined["c_name"].reset_index(drop=True),
        "c_custkey": joined["c_custkey"].reset_index(drop=True),
        "o_orderkey": joined["o_orderkey"].reset_index(drop=True),
        "o_orderdate": joined["o_orderdate"].reset_index(drop=True),
        "o_totalprice": joined["o_totalprice"].reset_index(drop=True),
        "sum(l_quantity)": joined["sum_qty"].reset_index(drop=True) if "sum_qty" in joined else torch.zeros_like(joined["o_orderkey"]),
    })
    return result
