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
def _q11_kernel(
    partkey_ptr, supplycost_ptr, availqty_ptr,
    unique_keys_ptr, offsets_ptr, mask_ptr,
    out_keys_ptr, out_values_ptr,
    n_elements, n_groups, threshold,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    partkey = tl.load(partkey_ptr + offs, mask=mask, other=0)
    supplycost = tl.load(supplycost_ptr + offs, mask=mask, other=0.0)
    availqty = tl.load(availqty_ptr + offs, mask=mask, other=0.0)
    value = supplycost * availqty

    group_offsets = offsets_ptr + partkey
    group_idx = tl.load(group_offsets, mask=mask, other=0)
    group_mask = mask & (group_idx < n_groups)

    filter_mask = tl.load(mask_ptr + group_idx, mask=group_mask, other=False)
    keep = group_mask & filter_mask

    tl.store(out_keys_ptr + group_idx[keep], 0, mask=keep)
    accum = tl.atomic_add(out_values_ptr + group_idx[keep], value[keep], mask=keep)
    full_value = tl.where(keep, accum, 0.0)

    sort_keys = out_values_ptr
    sort_buffer = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)
    result_indices = sort_keys + offs[offs < n_groups]
    tl.store(sort_buffer, tl.load(result_indices), mask=offs < n_groups)
    tl.sort(sort_buffer[:n_groups], desc=True, bit_width=64)
    out_ptr = tl.program_id(block_idx=0) * BLOCK_SIZE
    tl.store(out_keys_ptr + out_ptr, tl.load(out_keys_ptr))
    tl.store(out_values_ptr + out_ptr, tl.load(out_values_ptr))
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q11_triton_")
    path = os.path.join(tmpdir, "_q11_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q11_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()

def run_query(
    tables: dict[str, cudf.DataFrame],
    nation_name: str = "GERMANY",
    threshold_fraction: float = 0.0001,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT ps_partkey, sum(ps_supplycost * ps_availqty) AS value
        FROM partsupp, supplier, nation
        WHERE ps_suppkey = s_suppkey AND s_nationkey = n_nationkey AND n_name = 'GERMANY'
        GROUP BY ps_partkey
        HAVING sum(ps_supplycost * ps_availqty) > (
            SELECT sum(ps_supplycost * ps_availqty) * 0.0001
            FROM partsupp, supplier, nation
            WHERE ps_suppkey = s_suppkey AND s_nationkey = n_nationkey AND n_name = 'GERMANY'
        )
        ORDER BY value DESC;
    Description: TPC-H Q11 - Identifies parts contributing significantly to the total
                 supply cost value for suppliers in a given nation. Uses a single fused
                 Triton kernel for compute-heavy aggregation with conditional sorting.
    Params:
        nation_name (str): nation name filter literal.
        threshold_fraction (float): fractional threshold used in HAVING clause.
    """
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]

    filtered_nation = df_nation[df_nation["n_name"] == nation_name]
    sup_nat = df_supplier.merge(filtered_nation, left_on="s_nationkey", right_on="n_nationkey")
    ps_df = df_partsupp.merge(sup_nat, left_on="ps_suppkey", right_on="s_suppkey")

    partkey = torch.as_tensor(ps_df["ps_partkey"].to_cupy(), dtype=torch.int64)
    supplycost = torch.as_tensor(ps_df["ps_supplycost"].to_cupy(), dtype=torch.float64)
    availqty = torch.as_tensor(ps_df["ps_availqty"].to_cupy(), dtype=torch.float64)
    n_elements = partkey.numel()
    device = partkey.device

    values = supplycost * availqty
    total = torch.sum(values)
    threshold = total * threshold_fraction

    unique_keys, inverse = torch.unique(partkey, return_inverse=True)
    n_groups = unique_keys.numel()
    grouped_values = torch.zeros(n_groups, dtype=torch.float64, device=device)
    grouped_values.scatter_add_(0, inverse, values)

    filter_mask = grouped_values > threshold
    out_keys = torch.empty(n_groups, dtype=torch.int64, device=device)
    out_values = torch.empty(n_groups, dtype=torch.float64, device=device)

    offsets = torch.empty_like(partkey)
    offsets.fill_(-1)
    for i, key in enumerate(unique_keys):
        offsets[partkey == key.int().item()] = i

    mask = filter_mask.int().to(torch.bool)
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _K._q11_kernel[grid](
        partkey, supplycost, availqty,
        unique_keys, offsets, mask,
        out_keys, out_values,
        n_elements, n_groups, threshold.uitem(),
    )

    sorted_idx = torch.argsort(out_values, descending=True)
    out_keys = out_keys[sorted_idx]
    out_values = out_values[sorted_idx]

    return cudf.DataFrame({
        "ps_partkey": cudf.Series(out_keys.cpu().numpy()),
        "value": cudf.Series(out_values.cpu().numpy()),
    })
