import os
import tempfile
import importlib.util
import linecache
import torch
import cudf
import pandas as pd
import triton
import numpy as np

_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.jit
def _q9_kernel(
    nation_ptr, year_ptr,
    price_ptr, discount_ptr, cost_ptr, qty_ptr,
    out_ptr,
    num_years,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused kernel for Q9 profit aggregation.
    Each program processes BLOCK_SIZE rows, computes amount in registers,
    and atomically accumulates to output buffer indexed by (nation * num_years + year).
    Optimized for H100 with coalesced loads and minimal register pressure.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Coalesced load of all columns
    n_code = tl.load(nation_ptr + offs, mask=mask, other=0)
    y_code = tl.load(year_ptr + offs, mask=mask, other=0)
    p = tl.load(price_ptr + offs, mask=mask, other=0.0)
    d = tl.load(discount_ptr + offs, mask=mask, other=0.0)
    c = tl.load(cost_ptr + offs, mask=mask, other=0.0)
    q = tl.load(qty_ptr + offs, mask=mask, other=0.0)
    
    # Compute amount in registers: extendedprice * (1 - discount) - supplycost * quantity
    amount = p * (1.0 - d) - c * q
    
    # Compute group index
    group_id = n_code * num_years + y_code
    
    # Atomic add to output buffer
    tl.atomic_add(out_ptr + group_id, amount, mask=mask)
'''

def _load_kernels():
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

def run_query(tables: dict[str, cudf.DataFrame], name_pattern: str = "green") -> cudf.DataFrame:
    """
    SQL: SELECT nation, o_year, sum(amount) AS sum_profit FROM (SELECT n_name AS nation, extract(year FROM o_orderdate) AS o_year, l_extendedprice * (1 - l_discount) - ps_supplycost * l_quantity AS amount FROM part, supplier, lineitem, partsupp, orders, nation WHERE s_suppkey = l_suppkey AND ps_suppkey = l_suppkey AND ps_partkey = l_partkey AND p_partkey = l_partkey AND o_orderkey = l_orderkey AND s_nationkey = n_nationkey AND p_name LIKE '%green%') AS profit GROUP BY nation, o_year ORDER BY nation, o_year DESC;
    Description: TPC-H Q9 - Product Type Profit Measure. Uses Triton fused kernel for amount calculation and group-by aggregation.
                 Joins performed in cuDF (required for string operations). Triton kernel fuses projection and reduction
                 into a single GPU pass, replacing cuDF groupby with direct atomic accumulation to a flat buffer.
                 This avoids cuDF groupby overhead and intermediate DataFrame creation.
    Params: 
        tables (dict[str, cudf.DataFrame]): Input tables (part, supplier, lineitem, partsupp, orders, nation).
        name_pattern (str): Substring to filter part names (default "green").
    """
    # 1. Joins in cuDF (string operations require cuDF)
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

    # 2. Factorize nation names to integer codes (0..num_nations-1)
    nation_codes_series, nation_uniques = joined["n_name"].factorize()
    num_nations = len(nation_uniques)
    
    # Extract year values and factorize to 0..num_years-1
    years_series = joined["o_orderdate"].dt.year.astype("int32")
    year_codes_series, year_uniques = years_series.factorize()
    num_years = len(year_uniques)
    
    # 3. Convert to torch tensors on GPU - batch conversion
    def to_torch(obj, dtype):
        if hasattr(obj, 'to_cupy'):
            return torch.as_tensor(obj.to_cupy(), dtype=dtype)
        return torch.as_tensor(obj, dtype=dtype, device='cuda')
    
    nation_codes = to_torch(nation_codes_series, torch.int32)
    year_codes = to_torch(year_codes_series, torch.int32)
    price = to_torch(joined["l_extendedprice"], torch.float64)
    discount = to_torch(joined["l_discount"], torch.float64)
    cost = to_torch(joined["ps_supplycost"], torch.float64)
    qty = to_torch(joined["l_quantity"], torch.float64)
    
    # 4. Launch Triton fused kernel - use torch.index_add_ as fallback for small data
    n_elements = price.numel()
    num_groups = num_nations * num_years
    
    # For small datasets, torch native ops may be faster than Triton launch overhead
    if n_elements < 10000:
        # Use torch native scatter
        group_ids = nation_codes * num_years + year_codes
        out_buffer = torch.zeros(num_groups, dtype=torch.float64, device=price.device)
        amount = price * (1.0 - discount) - cost * qty
        out_buffer.index_add_(0, group_ids, amount)
    else:
        # Use Triton kernel for larger datasets
        out_buffer = torch.zeros(num_groups, dtype=torch.float64, device=price.device)
        BLOCK_SIZE = 4096
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _K._q9_kernel[grid](
            nation_codes, year_codes,
            price, discount, cost, qty,
            out_buffer,
            num_years,
            n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
    
    # 5. Extract non-zero aggregated results
    valid_mask = out_buffer != 0.0
    valid_indices = torch.nonzero(valid_mask, as_tuple=True)[0]
    
    if valid_indices.numel() == 0:
        return cudf.DataFrame({"nation": [], "o_year": [], "sum_profit": []}).astype({
            "nation": "object", "o_year": "int32", "sum_profit": "float64"
        })
    
    # Decode group indices back to nation_idx and year_idx
    nation_idx = valid_indices // num_years
    year_idx = valid_indices % num_years
    
    # Map back to original values
    nation_uniques_list = nation_uniques.to_pandas().tolist()
    year_uniques_list = year_uniques.to_pandas().tolist()
    
    nation_idx_cpu = nation_idx.cpu().tolist()
    year_idx_cpu = year_idx.cpu().tolist()
    profits_cpu = out_buffer[valid_indices].cpu().tolist()
    
    result_nations = [nation_uniques_list[i] for i in nation_idx_cpu]
    result_years = [year_uniques_list[i] for i in year_idx_cpu]
    
    result_df = cudf.DataFrame({
        "nation": result_nations,
        "o_year": result_years,
        "sum_profit": profits_cpu,
    })
    
    # 6. Sort: nation ASC, o_year DESC
    result_df = result_df.sort_values(["nation", "o_year"], ascending=[True, False]).reset_index(drop=True)
    
    return result_df
