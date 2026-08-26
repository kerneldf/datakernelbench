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

@triton.jit
def _scatter_add_kernel(
    keys_ptr, vals_ptr, sums_ptr, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    keys = tl.load(keys_ptr + offs, mask=mask, other=0)
    vals = tl.load(vals_ptr + offs, mask=mask, other=0.0)
    # Scatter atomic add into sums[keys]
    tl.atomic_add(sums_ptr + keys, vals, mask=mask)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
)
@triton.jit
def _filter_mask_kernel(
    sums_ptr, thresh_ptr, mask_out_ptr, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    thresh = tl.load(thresh_ptr)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    sums = tl.load(sums_ptr + offs, mask=mask, other=0.0)
    keep = sums > thresh
    out = tl.where(keep, tl.full([BLOCK_SIZE], 1, tl.int8), tl.full([BLOCK_SIZE], 0, tl.int8))
    tl.store(mask_out_ptr + offs, out, mask=mask)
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


def _query_core(
    l_orderkey: torch.Tensor,
    l_quantity: torch.Tensor,
    qty_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Triton-fused per-order sum then HAVING filter.

    Strategy:
      - orderkeys are dense in [1 .. max_key] (TPC-H gen). We use a
        direct-indexed atomic scatter-add over a buffer of size (max_key+1),
        avoiding the expensive torch.unique + scatter_add path used by the
        reference. Memory-bound: one fused atomic-add pass over lineitem.
      - A second tiny Triton kernel applies the HAVING > threshold filter
        and we gather the qualifying keys + sums for downstream cuDF joins.
    """
    device = l_orderkey.device
    n = l_orderkey.numel()

    # Determine buffer size from max orderkey (cheap reduction on GPU).
    max_key = int(l_orderkey.max().item())
    size = max_key + 1

    sums_full = torch.zeros(size, dtype=torch.float64, device=device)

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._scatter_add_kernel[(triton.cdiv(n, 4096),)](
        l_orderkey, l_quantity, sums_full, n, BLOCK_SIZE=4096,
    )

    # Filter: sums > threshold. Build a boolean mask via Triton then gather.
    mask_buf = torch.empty(size, dtype=torch.int8, device=device)
    thresh_t = torch.tensor([qty_threshold], dtype=torch.float64, device=device)
    grid2 = lambda meta: (triton.cdiv(size, meta["BLOCK_SIZE"]),)
    _K._filter_mask_kernel[grid2](sums_full, thresh_t, mask_buf, size)

    keep = mask_buf.to(torch.bool)
    big_keys = torch.nonzero(keep, as_tuple=False).squeeze(1).to(torch.int64)
    big_sums = sums_full[big_keys]

    # unique_keys (third return) is unused by run_query; return the dense
    # range of present keys derived from nonzero sums (cheap fallback).
    # To keep semantics close to reference, return big_keys for the third slot
    # as well -- run_query ignores it.
    return big_keys, big_sums, big_keys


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
    Params:
      qty_threshold (float): HAVING sum(l_quantity) > threshold.
      limit (int): number of rows to return.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    l_orderkey_t = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)

    big_keys_t, big_sums_t, _ = _query_core(l_orderkey_t, l_quantity_t, float(qty_threshold))

    df_big = cudf.DataFrame({
        "o_orderkey": cudf.Series(big_keys_t),
        "sum_qty": cudf.Series(big_sums_t),
    })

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
        "sum(l_quantity)": joined["sum_qty"].reset_index(drop=True),
    })
    return result
