import os
import tempfile
import importlib.util
import linecache
import torch
import cudf
import pandas as pd
import triton

# Triton kernel source must be in a separate string and written to disk for JIT compilation.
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
    reset_to_zero=["out_ptr", "count_ptr"],
)
@triton.jit
def _q9_kernel(
    nation_ptr, year_ptr,
    price_ptr, discount_ptr, cost_ptr, qty_ptr,
    out_ptr, count_ptr,
    num_years: tl.constexpr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load group keys (int32 codes)
    n_code = tl.load(nation_ptr + offs, mask=mask, other=0)
    y_code = tl.load(year_ptr + offs, mask=mask, other=0)
    
    # Load numeric columns (float64)
    p = tl.load(price_ptr + offs, mask=mask, other=0.0)
    d = tl.load(discount_ptr + offs, mask=mask, other=0.0)
    c = tl.load(cost_ptr + offs, mask=mask, other=0.0)
    q = tl.load(qty_ptr + offs, mask=mask, other=0.0)
    
    # Compute amount: l_extendedprice * (1 - l_discount) - ps_supplycost * l_quantity
    amount = p * (1.0 - d) - c * q
    
    # Compute linear group index: nation_code * num_years + year_code
    group_id = n_code * num_years + y_code
    
    # Atomic add to output buffer and count buffer
    tl.atomic_add(out_ptr + group_id, amount, mask=mask)
    tl.atomic_add(count_ptr + group_id, 1, mask=mask)
'''

def _load_kernels():
    """Writes kernel source to a temp file and imports it to satisfy Triton's JIT requirements."""
    tmpdir = tempfile.mkdtemp(prefix="q9_triton_")
    path = os.path.join(tmpdir, "_q9_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q9_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

# Load kernels at module import time
_K = _load_kernels()

def _to_torch_tensor(obj, dtype: torch.dtype) -> torch.Tensor:
    """Convert cudf Series or numpy array to torch tensor on GPU."""
    if hasattr(obj, 'to_cupy'):
        return torch.as_tensor(obj.to_cupy(), dtype=dtype)
    else:
        # Already a numpy array
        return torch.as_tensor(obj, dtype=dtype, device='cuda')

def _launch_q9(
    nation_codes: torch.Tensor,
    year_codes: torch.Tensor,
    price: torch.Tensor,
    discount: torch.Tensor,
    cost: torch.Tensor,
    qty: torch.Tensor,
    num_nations: int,
    num_years: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Launches the fused Triton kernel for profit calculation and aggregation.
    Returns (sum_profit_buffer, count_buffer).
    """
    n_elements = price.numel()
    num_groups = num_nations * num_years
    
    # Output buffers
    out_buffer = torch.zeros(num_groups, dtype=torch.float64, device=price.device)
    count_buffer = torch.zeros(num_groups, dtype=torch.int32, device=price.device)
    
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    
    _K._q9_kernel[grid](
        nation_codes, year_codes,
        price, discount, cost, qty,
        out_buffer, count_buffer,
        num_years,
        n_elements,
    )
    
    return out_buffer, count_buffer

def run_query(tables: dict[str, cudf.DataFrame], name_pattern: str = "green") -> cudf.DataFrame:
    """
    SQL: SELECT nation, o_year, sum(amount) AS sum_profit FROM (SELECT n_name AS nation, extract(year FROM o_orderdate) AS o_year, l_extendedprice * (1 - l_discount) - ps_supplycost * l_quantity AS amount FROM part, supplier, lineitem, partsupp, orders, nation WHERE s_suppkey = l_suppkey AND ps_suppkey = l_suppkey AND ps_partkey = l_partkey AND p_partkey = l_partkey AND o_orderkey = l_orderkey AND s_nationkey = n_nationkey AND p_name LIKE '%green%') AS profit GROUP BY nation, o_year ORDER BY nation, o_year DESC;
    Description: TPC-H Q9 - Product Type Profit Measure. Optimized with Triton fused kernel for amount calculation and group-by aggregation.
                 Joins are performed in cuDF. Nation and Year are factorized to integer codes for efficient GPU aggregation.
                 The Triton kernel fuses the projection (amount) and reduction (sum) into a single pass over HBM.
    Params: 
        tables (dict[str, cudf.DataFrame]): Input tables (part, supplier, lineitem, partsupp, orders, nation).
        name_pattern (str): Substring to filter part names (default "green").
    """
    # 1. Perform Joins in cuDF (Reference Logic)
    df_part = tables["part"]
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_partsupp = tables["partsupp"]
    df_orders = tables["orders"]
    df_nation = tables["nation"]

    pat = name_pattern.replace("%", "")
    # Filter parts early to reduce join size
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

    # 2. Preprocess for Triton Kernel
    # Factorize 'n_name' to integer codes (0..num_nations-1)
    nation_codes_raw, nation_uniques = joined["n_name"].factorize()
    num_nations = len(nation_uniques)
    
    # Extract year and factorize (0..num_years-1)
    # o_orderdate is datetime64[s], dt.year gives int32
    years_series = joined["o_orderdate"].dt.year.astype("int32")
    year_codes_raw, year_uniques = years_series.factorize()
    num_years = len(year_uniques)
    
    # Convert to torch tensors (float64 for numerics, int32 for codes)
    # Use helper to handle both cudf Series and numpy arrays
    nation_codes = _to_torch_tensor(nation_codes_raw, dtype=torch.int32)
    year_codes = _to_torch_tensor(year_codes_raw, dtype=torch.int32)
    
    price = _to_torch_tensor(joined["l_extendedprice"], dtype=torch.float64)
    discount = _to_torch_tensor(joined["l_discount"], dtype=torch.float64)
    cost = _to_torch_tensor(joined["ps_supplycost"], dtype=torch.float64)
    qty = _to_torch_tensor(joined["l_quantity"], dtype=torch.float64)
    
    # 3. Launch Fused Triton Kernel
    out_buffer, count_buffer = _launch_q9(
        nation_codes, year_codes,
        price, discount, cost, qty,
        num_nations, num_years,
    )
    
    # 4. Postprocess Results
    # Filter groups that had at least one row
    valid_mask = count_buffer > 0
    valid_indices = torch.nonzero(valid_mask, as_tuple=False).squeeze(1)
    
    if valid_indices.numel() == 0:
        # Return empty DataFrame with correct schema
        return cudf.DataFrame({"nation": [], "o_year": [], "sum_profit": []}).astype({
            "nation": "object", "o_year": "int32", "sum_profit": "float64"
        })
    
    # Decode indices back to nation_idx and year_idx
    # group_id = nation_idx * num_years + year_idx
    # nation_idx = group_id // num_years
    # year_idx = group_id % num_years
    nation_idx = valid_indices // num_years
    year_idx = valid_indices % num_years
    
    # Gather actual values from uniques
    # nation_uniques is cudf.Index (strings), year_uniques is cudf.Index (ints)
    # Convert uniques to lists for indexing
    nation_uniques_list = nation_uniques.to_pandas().tolist()
    year_uniques_list = year_uniques.to_pandas().tolist()
    
    # Map indices to values
    result_nations = [nation_uniques_list[i] for i in nation_idx.cpu().tolist()]
    result_years = [year_uniques_list[i] for i in year_idx.cpu().tolist()]
    result_profits = out_buffer[valid_indices].cpu().tolist()
    
    result_df = cudf.DataFrame({
        "nation": result_nations,
        "o_year": result_years,
        "sum_profit": result_profits,
    })
    
    # 5. Sort: nation ASC, o_year DESC
    result_df = result_df.sort_values(["nation", "o_year"], ascending=[True, False]).reset_index(drop=True)
    
    return result_df
