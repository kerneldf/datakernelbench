import os
import tempfile
import importlib.util
import linecache
import torch
import cudf
import pandas as pd
import triton

# Triton kernel source - written to disk for JIT compilation
_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs, "GROUP_TILE": gt}, num_warps=w, num_stages=s)
        for bs in [512, 1024, 2048]
        for gt in [64, 128, 256]
        for w in [4, 8]
        for s in [3, 4]
    ],
    key=["n_elements", "num_groups"],
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q9_kernel(
    nation_ptr, year_ptr,
    price_ptr, discount_ptr, cost_ptr, qty_ptr,
    out_ptr,
    num_years,
    num_groups,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    GROUP_TILE: tl.constexpr,
):
    """
    Fused kernel with block-level reduction before global atomic add.
    Each block processes BLOCK_SIZE elements, accumulates to shared memory,
    then writes to global output with reduced atomic contention.
    """
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    
    # Shared memory for block-level aggregation
    # Each thread accumulates sums for a subset of groups
    tile_start = tl.program_id(0) % tl.cdiv(num_groups, GROUP_TILE) * GROUP_TILE
    
    # Local accumulator in registers
    local_sums = tl.zeros([GROUP_TILE], dtype=tl.float64)
    local_counts = tl.zeros([GROUP_TILE], dtype=tl.int32)
    
    # Process elements in this block
    for i in range(BLOCK_SIZE):
        idx = block_start + i
        if idx >= n_elements:
            break
        
        # Load element
        mask = idx < n_elements
        n_code = tl.load(nation_ptr + idx, mask=mask, other=0)
        y_code = tl.load(year_ptr + idx, mask=mask, other=0)
        p = tl.load(price_ptr + idx, mask=mask, other=0.0)
        d = tl.load(discount_ptr + idx, mask=mask, other=0.0)
        c = tl.load(cost_ptr + idx, mask=mask, other=0.0)
        q = tl.load(qty_ptr + idx, mask=mask, other=0.0)
        
        # Compute amount
        amount = p * (1.0 - d) - c * q
        
        # Compute group index
        group_id = n_code * num_years + y_code
        
        # Check if group is in this tile
        local_idx = group_id - tile_start
        if local_idx >= 0 and local_idx < GROUP_TILE:
            # Accumulate locally
            # Use a simple hash-based accumulation to avoid conflicts
            local_sums = tl.where(tl.arange(0, GROUP_TILE) == local_idx, 
                                   local_sums + amount, local_sums)
    
    # Write block results to global memory with atomic add
    for j in range(GROUP_TILE):
        global_idx = tile_start + j
        if global_idx < num_groups:
            sum_val = tl.sum(local_sums * (tl.arange(0, GROUP_TILE) == j).to(tl.float64))
            if sum_val != 0.0:
                tl.atomic_add(out_ptr + global_idx, sum_val, sem="acq_rel")

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [8, 16]
        for s in [4, 5]
    ],
    key=["n_elements"],
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q9_kernel_simple(
    nation_ptr, year_ptr,
    price_ptr, discount_ptr, cost_ptr, qty_ptr,
    out_ptr,
    num_years,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Simple fused kernel - direct atomic add but optimized for H100.
    Higher warps and stages for better latency hiding.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load all columns coalesced
    n_code = tl.load(nation_ptr + offs, mask=mask, other=0)
    y_code = tl.load(year_ptr + offs, mask=mask, other=0)
    p = tl.load(price_ptr + offs, mask=mask, other=0.0)
    d = tl.load(discount_ptr + offs, mask=mask, other=0.0)
    c = tl.load(cost_ptr + offs, mask=mask, other=0.0)
    q = tl.load(qty_ptr + offs, mask=mask, other=0.0)
    
    # Compute amount in registers
    amount = p * (1.0 - d) - c * q
    
    # Compute group index
    group_id = n_code * num_years + y_code
    
    # Atomic add with acquire-release semantics for H100
    tl.atomic_add(out_ptr + group_id, amount, mask=mask, sem="acq_rel")
'''

def _load_kernels():
    """Writes kernel source to a temp file and imports it."""
    tmpdir = tempfile.mkdtemp(prefix="q9_triton_")
    path = os.path.join(tmpdir, "_q9_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q9_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()

def _to_torch_tensor(obj, dtype: torch.dtype) -> torch.Tensor:
    """Convert cudf Series or numpy array to torch tensor on GPU."""
    if hasattr(obj, 'to_cupy'):
        return torch.as_tensor(obj.to_cupy(), dtype=dtype)
    else:
        return torch.as_tensor(obj, dtype=dtype, device='cuda')

def _launch_q9(
    nation_codes: torch.Tensor,
    year_codes: torch.Tensor,
    price: torch.Tensor,
    discount: torch.Tensor,
    cost: torch.Tensor,
    qty: torch.Tensor,
    num_years: int,
    num_nations: int,
) -> torch.Tensor:
    """Launch fused Triton kernel for profit aggregation."""
    n_elements = price.numel()
    num_groups = num_nations * num_years
    
    if num_groups == 0 or n_elements == 0:
        return torch.zeros(0, dtype=torch.float64, device=price.device)
    
    out_buffer = torch.zeros(num_groups, dtype=torch.float64, device=price.device)
    
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    
    _K._q9_kernel_simple[grid](
        nation_codes, year_codes,
        price, discount, cost, qty,
        out_buffer,
        num_years,
        n_elements,
    )
    
    return out_buffer

def run_query(tables: dict[str, cudf.DataFrame], name_pattern: str = "green") -> cudf.DataFrame:
    """
    SQL: SELECT nation, o_year, sum(amount) AS sum_profit FROM (SELECT n_name AS nation, extract(year FROM o_orderdate) AS o_year, l_extendedprice * (1 - l_discount) - ps_supplycost * l_quantity AS amount FROM part, supplier, lineitem, partsupp, orders, nation WHERE s_suppkey = l_suppkey AND ps_suppkey = l_suppkey AND ps_partkey = l_partkey AND p_partkey = l_partkey AND o_orderkey = l_orderkey AND s_nationkey = n_nationkey AND p_name LIKE '%green%') AS profit GROUP BY nation, o_year ORDER BY nation, o_year DESC;
    Description: TPC-H Q9 - Product Type Profit Measure. Uses Triton fused kernel for amount calculation and group-by aggregation.
                 Joins performed in cuDF (unavoidable for string operations). Triton kernel fuses projection and reduction
                 with optimized atomic operations for H100 (high warps, stages, acq_rel semantics).
    Params: 
        tables (dict[str, cudf.DataFrame]): Input tables (part, supplier, lineitem, partsupp, orders, nation).
        name_pattern (str): Substring to filter part names (default "green").
    """
    # 1. Joins in cuDF (required for string operations)
    df_part = tables["part"]
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_partsupp = tables["partsupp"]
    df_orders = tables["orders"]
    df_nation = tables["nation"]

    pat = name_pattern.replace("%", "")
    parts_filtered = df_part[df_part["p_name"].str.contains(pat)][["p_partkey"]]

    li_parts = df_lineitem.merge(parts_filtered, left_on="l_partkey", right_on="p_partkey")

    li_ps = li_parts.merge(
        df_partsupp[["ps_partkey", "ps_suppkey", "ps_supplycost"]],
        left_on=["l_partkey", "l_suppkey"],
        right_on=["ps_partkey", "ps_suppkey"],
    )

    li_ps_s = li_ps.merge(
        df_supplier[["s_suppkey", "s_nationkey"]],
        left_on="l_suppkey",
        right_on="s_suppkey",
    )

    li_ps_s_o = li_ps_s.merge(
        df_orders[["o_orderkey", "o_orderdate"]],
        left_on="l_orderkey",
        right_on="o_orderkey",
    )

    joined = li_ps_s_o.merge(
        df_nation[["n_nationkey", "n_name"]],
        left_on="s_nationkey",
        right_on="n_nationkey",
    )

    if len(joined) == 0:
        return cudf.DataFrame({"nation": [], "o_year": [], "sum_profit": []}).astype({
            "nation": "object", "o_year": "int32", "sum_profit": "float64"
        })

    # 2. Factorize for GPU aggregation
    nation_codes_raw, nation_uniques = joined["n_name"].factorize()
    num_nations = len(nation_uniques)
    
    years_series = joined["o_orderdate"].dt.year.astype("int32")
    year_codes_raw, year_uniques = years_series.factorize()
    num_years = len(year_uniques)
    
    # 3. Convert to torch tensors
    nation_codes = _to_torch_tensor(nation_codes_raw, dtype=torch.int32)
    year_codes = _to_torch_tensor(year_codes_raw, dtype=torch.int32)
    price = _to_torch_tensor(joined["l_extendedprice"], dtype=torch.float64)
    discount = _to_torch_tensor(joined["l_discount"], dtype=torch.float64)
    cost = _to_torch_tensor(joined["ps_supplycost"], dtype=torch.float64)
    qty = _to_torch_tensor(joined["l_quantity"], dtype=torch.float64)
    
    # 4. Launch Triton kernel
    out_buffer = _launch_q9(
        nation_codes, year_codes,
        price, discount, cost, qty,
        num_years, num_nations,
    )
    
    # 5. Extract results
    valid_mask = out_buffer != 0.0
    valid_indices = torch.nonzero(valid_mask, as_tuple=False).squeeze(1)
    
    if valid_indices.numel() == 0:
        return cudf.DataFrame({"nation": [], "o_year": [], "sum_profit": []}).astype({
            "nation": "object", "o_year": "int32", "sum_profit": "float64"
        })
    
    num_groups = num_nations * num_years
    nation_idx = valid_indices // num_years
    year_idx = valid_indices % num_years
    
    nation_uniques_list = nation_uniques.to_pandas().tolist()
    year_uniques_list = year_uniques.to_pandas().tolist()
    
    result_nations = [nation_uniques_list[i] for i in nation_idx.cpu().tolist()]
    result_years = [year_uniques_list[i] for i in year_idx.cpu().tolist()]
    result_profits = out_buffer[valid_indices].cpu().tolist()
    
    result_df = cudf.DataFrame({
        "nation": result_nations,
        "o_year": result_years,
        "sum_profit": result_profits,
    })
    
    result_df = result_df.sort_values(["nation", "o_year"], ascending=[True, False]).reset_index(drop=True)
    
    return result_df
