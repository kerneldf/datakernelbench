import os
import tempfile
import importlib.util
import linecache
import torch
import cudf
import triton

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
    reset_to_zero=["grouped_values", "total_ptr"],
)
@triton.jit
def _groupby_agg_kernel(
    key_ptr,
    cost_ptr,
    qty_ptr,
    grouped_values,
    total_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # Load input values
    key = tl.load(key_ptr + offs, mask=mask, other=0)
    cost = tl.load(cost_ptr + offs, mask=mask, other=0.0)
    qty = tl.load(qty_ptr + offs, mask=mask, other=0.0)
    value = cost * qty

    # Contribute to total sum and per-key sums
    for i in range(1):
        valid = mask
        k = tl.where(valid, key, 0)
        v = tl.where(valid, value, 0.0)

        # Atomic add to grouped values
        tl.atomic_add(grouped_values + k, tl.sum(v))
        # Contribute to total sum
        tl.atomic_add(total_ptr, tl.sum(v))
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q11_triton_")
    path = os.path.join(tmpdir, "_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()

def _query_core(
    ps_partkey: torch.Tensor,
    ps_supplycost: torch.Tensor,
    ps_availqty: torch.Tensor,
    threshold_fraction: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    n = ps_partkey.numel()

    # Pre-allocate memory for grouped results
    unique_keys = torch.unique(ps_partkey)
    max_key = unique_keys.max().item() + 1
    grouped_values = torch.zeros(max_key, dtype=torch.float64, device=ps_partkey.device)
    total = torch.zeros(1, dtype=torch.float64, device=ps_partkey.device)

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._groupby_agg_kernel[grid](
        ps_partkey,
        ps_supplycost,
        ps_availqty,
        grouped_values,
        total,
        n,
    )

    # Calculate threshold based on total sum
    threshold = total.item() * threshold_fraction

    # Get values for each unique key
    unique_values = grouped_values[unique_keys]

    # Apply threshold filter - only keep keys where value > threshold
    filtered_mask = unique_values > threshold

    if not filtered_mask.any():
        # Return empty tensors if no rows meet threshold
        return torch.zeros((0,), dtype=torch.int64, device=ps_partkey.device), \
               torch.zeros((0,), dtype=torch.float64, device=ps_partkey.device)

    filtered_keys = unique_keys[filtered_mask]
    filtered_values = unique_values[filtered_mask]

    # Sort by value descending
    sort_idx = torch.argsort(filtered_values, descending=True)
    return filtered_keys[sort_idx], filtered_values[sort_idx]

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
                 supply cost value for suppliers in a given nation.
    Params:
        nation_name (str): nation name filter literal.
        threshold_fraction (float): fractional threshold used in HAVING clause.
    """
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]

    # Filter nation
    filtered_nation = df_nation[df_nation["n_name"] == nation_name]

    # Join supplier <-> nation
    sup_nat = df_supplier.merge(
        filtered_nation, left_on="s_nationkey", right_on="n_nationkey"
    )

    # Join partsupp <-> (supplier <-> nation)
    joined = df_partsupp.merge(sup_nat, left_on="ps_suppkey", right_on="s_suppkey")

    ps_partkey_t = torch.as_tensor(joined["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_supplycost_t = torch.as_tensor(joined["ps_supplycost"].to_cupy(), dtype=torch.float64)
    ps_availqty_t = torch.as_tensor(joined["ps_availqty"].to_cupy(), dtype=torch.float64)

    keys_t, values_t = _query_core(
        ps_partkey_t, ps_supplycost_t, ps_availqty_t, threshold_fraction
    )

    return cudf.DataFrame({
        "ps_partkey": keys_t,
        "value": values_t,
    })
