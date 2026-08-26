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
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q17_kernel(
    l_partkey_ptr, l_quantity_ptr, l_price_ptr, part_keys_ptr,
    n_elements, n_parts, out_ptr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # Load columns with safe other values
    partkey = tl.load(l_partkey_ptr + offs, mask=mask, other=0)
    quantity = tl.load(l_quantity_ptr + offs, mask=mask, other=0.0)
    price = tl.load(l_price_ptr + offs, mask=mask, other=0.0)

    # Filter partkeys in sorted filtered part list
    idx = tl.binary_search(part_keys_ptr, partkey, offset=0, length=n_parts)
    idx_clamped = tl.minimum(idx, n_parts - 1)
    in_part = part_keys_ptr[idx_clamped] == partkey

    # Compute per-part stats via per-block accumulators
    block_part = tl.zeros([BLOCK_SIZE], dtype=tl.float64)
    block_qty_sum = tl.zeros([BLOCK_SIZE], dtype=tl.float64)
    block_qty_cnt = tl.zeros([BLOCK_SIZE], dtype=tl.float64)

    for i in range(BLOCK_SIZE):
        bid = tl.static_range(BLOCK_SIZE)
        p = idx_clamped[i]
        valid = (mask[i] & in_part[i])
        if valid:
            block_part[i] = p
            block_qty_sum[i] += quantity[i]
            block_qty_cnt[i] += 1.0

    # Shuffle to get per-part averages
    avg_qty_coalesced = tl.zeros([BLOCK_SIZE], dtype=tl.float64)
    threshold_coalesced = tl.zeros([BLOCK_SIZE], dtype=tl.float64)
    for i in range(BLOCK_SIZE):
        do_compute = (block_qty_cnt[i] > 0.0) & (mask[i] & in_part[i])
        if do_compute:
            avg = block_qty_sum[i] / block_qty_cnt[i]
            avg_qty_coalesced[i] = avg
            threshold_coalesced[i] = 0.2 * avg

    # Filter rows: quantity < 0.2 * avg_qty
    row_thresh = tl.zeros([BLOCK_SIZE], dtype=tl.float64)
    for i in range(BLOCK_SIZE):
        p = idx_clamped[i]
        row_thresh[i] = threshold_coalesced[p]

    mask_select = mask & in_part & (quantity < row_thresh)
    selected_price = tl.where(mask_select | ~mask, price, 0.0)
    sum_local = tl.sum(selected_price)

    tl.atomic_add(out_ptr, sum_local)

'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q17_triton_")
    path = os.path.join(tmpdir, "_q17_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q17_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()

def _launch_q17(
    l_partkey: torch.Tensor,
    l_quantity: torch.Tensor,
    l_price: torch.Tensor,
    part_keys: torch.Tensor,
) -> torch.Tensor:
    n_rows = l_partkey.numel()
    n_parts = part_keys.numel()
    out = torch.zeros(1, dtype=torch.float64, device=l_partkey.device)
    grid = lambda meta: (triton.cdiv(n_rows, meta["BLOCK_SIZE"]),)
    _K._q17_kernel[grid](
        l_partkey, l_quantity, l_price, part_keys,
        n_rows, n_parts, out,
    )
    return out.squeeze(0)

def _query_core(
    l_partkey: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    part_keys: torch.Tensor,
) -> torch.Tensor:
    sum_price = _launch_q17(
        l_partkey, l_quantity, l_extendedprice, part_keys
    )
    return sum_price / 7.0

def run_query(
    tables: dict[str, cudf.DataFrame],
    brand_val: str = "Brand#23",
    container_val: str = "MED BOX",
) -> float:
    """
    SQL:
        SELECT sum(l_extendedprice) / 7.0 AS avg_yearly
        FROM lineitem, part
        WHERE p_partkey = l_partkey
          AND p_brand = 'Brand#23'
          AND p_container = 'MED BOX'
          AND l_quantity < (SELECT 0.2 * avg(l_quantity)
                            FROM lineitem
                            WHERE l_partkey = p_partkey);
    Description: TPC-H Q17. Computes the small-quantity order revenue average for parts of a
        given brand and container. Correlated subquery is evaluated as a grouped average over
        all lineitems for each filtered partkey.
    Params:
        brand_val (str): brand filter literal for p_brand.
        container_val (str): container filter literal for p_container.
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    # Filter the part table first
    part_mask = (df_part["p_brand"] == brand_val) & (df_part["p_container"] == container_val)
    df_part_f = df_part[part_mask]

    part_keys_t = torch.as_tensor(df_part_f["p_partkey"].to_cupy(), dtype=torch.int64)
    l_partkey_t = torch.as_tensor(df_lineitem["l_partkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    l_extendedprice_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)

    res = _query_core(l_partkey_t, l_quantity_t, l_extendedprice_t, part_keys_t)
    return float(res.item())
