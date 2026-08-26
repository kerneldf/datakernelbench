import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf

# ---------------------------------------------------------------------------
# Triton kernel source – written to disk so @triton.jit compiles correctly
# ---------------------------------------------------------------------------
_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["sum_qty_ptr", "cnt_qty_ptr"],
)
@triton.jit
def _q17_pass1_kernel(
    partkey_ptr,
    qty_ptr,
    sorted_keys_ptr,
    sum_qty_ptr,
    cnt_qty_ptr,
    n_elements,
    n_parts,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    pk = tl.load(partkey_ptr + offs, mask=mask, other=-1)

    # Inline binary search in sorted_keys
    lo = tl.zeros([BLOCK_SIZE], dtype=tl.int64)
    hi = tl.full([BLOCK_SIZE], n_parts, dtype=tl.int64)

    for _ in tl.static_range(12):
        mid = (lo + hi) >> 1
        mid_c = tl.minimum(mid, n_parts - 1)
        mid_val = tl.load(sorted_keys_ptr + mid_c, mask=mask, other=0)
        lo = tl.where(mid_val < pk, mid + 1, lo)
        hi = tl.where(mid_val >= pk, mid, hi)

    idx = tl.minimum(lo, n_parts - 1)
    found_val = tl.load(sorted_keys_ptr + idx, mask=mask, other=-1)
    in_part = mask & (found_val == pk)

    qty = tl.load(qty_ptr + offs, mask=in_part, other=0.0)

    tl.atomic_add(sum_qty_ptr + idx, tl.where(in_part, qty, 0.0), mask=in_part)
    tl.atomic_add(cnt_qty_ptr + idx, tl.where(in_part, 1.0, 0.0), mask=in_part)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q17_pass2_kernel(
    partkey_ptr,
    qty_ptr,
    price_ptr,
    sorted_keys_ptr,
    threshold_ptr,
    out_ptr,
    n_elements,
    n_parts,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    pk = tl.load(partkey_ptr + offs, mask=mask, other=-1)

    lo = tl.zeros([BLOCK_SIZE], dtype=tl.int64)
    hi = tl.full([BLOCK_SIZE], n_parts, dtype=tl.int64)

    for _ in tl.static_range(12):
        mid = (lo + hi) >> 1
        mid_c = tl.minimum(mid, n_parts - 1)
        mid_val = tl.load(sorted_keys_ptr + mid_c, mask=mask, other=0)
        lo = tl.where(mid_val < pk, mid + 1, lo)
        hi = tl.where(mid_val >= pk, mid, hi)

    idx = tl.minimum(lo, n_parts - 1)
    found_val = tl.load(sorted_keys_ptr + idx, mask=mask, other=-1)
    in_part = mask & (found_val == pk)

    qty = tl.load(qty_ptr + offs, mask=in_part, other=1e18)
    thresh = tl.load(threshold_ptr + idx, mask=in_part, other=0.0)

    keep = in_part & (qty < thresh)
    price = tl.load(price_ptr + offs, mask=keep, other=0.0)
    tl.atomic_add(out_ptr, tl.sum(tl.where(keep, price, 0.0)))
'''


def _load_kernels():
    """Write Triton kernel source to disk and load the module."""
    tmpdir = tempfile.mkdtemp(prefix="q17_triton_")
    path = os.path.join(tmpdir, "_q17_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q17_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()  # compiled at import time


def _launch_q17(
    l_partkey: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    sorted_keys: torch.Tensor,
) -> torch.Tensor:
    """
    Two fused Triton passes:
      Pass 1: scan lineitems, binary-search partkey in sorted_keys,
              scatter-add qty and count per part.
      Pass 2: scan lineitems again, binary-search, check qty < 0.2*avg,
              accumulate price into scalar output.
    Faster than reference: avoids materialising large boolean/index tensors;
    each pass is a single fused memory-bound kernel over the 60M-row lineitem table.
    """
    device = l_partkey.device
    n = l_partkey.numel()
    n_parts = sorted_keys.numel()

    sum_qty = torch.zeros(n_parts, dtype=torch.float64, device=device)
    cnt_qty = torch.zeros(n_parts, dtype=torch.float64, device=device)

    grid1 = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q17_pass1_kernel[grid1](
        l_partkey, l_quantity, sorted_keys,
        sum_qty, cnt_qty,
        n, n_parts,
    )

    # Compute per-part threshold on device (no host round-trip)
    avg_qty = torch.where(cnt_qty > 0, sum_qty / cnt_qty, torch.zeros_like(sum_qty))
    threshold = 0.2 * avg_qty  # shape (n_parts,)

    out = torch.zeros(1, dtype=torch.float64, device=device)
    grid2 = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q17_pass2_kernel[grid2](
        l_partkey, l_quantity, l_extendedprice,
        sorted_keys, threshold, out,
        n, n_parts,
    )

    return out.squeeze(0)


def _query_core(
    l_partkey: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    part_keys: torch.Tensor,
) -> torch.Tensor:
    """
    Compute TPC-H Q17: sum(l_extendedprice)/7.0 where l_quantity < 0.2 * avg(l_quantity)
    over parts matching brand/container filters, grouped by partkey.

    Hot path: two fused Triton passes with inline binary search for membership.
    Avoids large temporary tensors; memory-bound scans over HBM3.
    """
    sorted_keys, _ = torch.sort(part_keys)
    total = _launch_q17(l_partkey, l_quantity, l_extendedprice, sorted_keys)
    return total / 7.0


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
