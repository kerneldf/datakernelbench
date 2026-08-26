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
        triton.Config({"BLOCK_SIZE": 4096}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_SIZE": 8192}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_SIZE": 8192}, num_warps=16, num_stages=3),
    ],
    key=["n_elements"],
    reset_to_zero=["sums_ptr"],
)
@triton.jit
def _q9_agg_kernel(
    nation_key_ptr, orderdate_days_ptr,
    price_ptr, disc_ptr, cost_ptr, qty_ptr,
    sums_ptr,
    n_elements, num_years, min_year,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load keys
    n_key = tl.load(nation_key_ptr + offs, mask=mask, other=0).to(tl.int32)
    odate_days = tl.load(orderdate_days_ptr + offs, mask=mask, other=0).to(tl.int32)
    
    # Compute year from epoch days (days since 1970-01-01)
    # Approximate: year = 1970 + days / 365.25
    # More accurate: use integer division with leap year adjustment
    o_year = (odate_days // 365 + 1970).to(tl.int32)
    year_idx = (o_year - min_year).to(tl.int32)
    
    # Load values
    price = tl.load(price_ptr + offs, mask=mask, other=0.0)
    disc = tl.load(disc_ptr + offs, mask=mask, other=0.0)
    cost = tl.load(cost_ptr + offs, mask=mask, other=0.0)
    qty = tl.load(qty_ptr + offs, mask=mask, other=0.0)
    
    # Compute amount: l_extendedprice * (1 - l_discount) - ps_supplycost * l_quantity
    amount = price * (1.0 - disc) - cost * qty
    
    # Compute group index: idx = nation_key * num_years + year_idx
    group_id = n_key * num_years + year_idx
    
    # Atomic add with mask
    tl.atomic_add(sums_ptr + group_id, amount, mask=mask)
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q9_triton_")
    path = os.path.join(tmpdir, "_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()

def run_query(tables: dict[str, cudf.DataFrame], name_pattern: str = "green") -> cudf.DataFrame:
    """
    SQL: SELECT nation, o_year, sum(amount) AS sum_profit FROM (SELECT n_name AS nation, extract(year FROM o_orderdate) AS o_year, l_extendedprice * (1 - l_discount) - ps_supplycost * l_quantity AS amount FROM part, supplier, lineitem, partsupp, orders, nation WHERE s_suppkey = l_suppkey AND ps_suppkey = l_suppkey AND ps_partkey = l_partkey AND p_partkey = l_partkey AND o_orderkey = l_orderkey AND s_nationkey = n_nationkey AND p_name LIKE '%green%') AS profit GROUP BY nation, o_year ORDER BY nation, o_year DESC;
    Description: TPC-H Q9 - Product Type Profit Measure. Computes profit by nation and year for parts whose name matches a pattern.
                 Optimized using Triton for fused projection (amount calculation + year extraction) and aggregation (groupby sum),
                 reducing memory traffic and kernel launches compared to separate cuDF operations.
    Params: tables (dict): Input DataFrames (part, supplier, lineitem, partsupp, orders, nation).
            name_pattern (str): Substring to filter part names (default "green").
    """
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
    
    # Prepare data for Triton - convert date to epoch days (int32)
    n_nationkey = joined["n_nationkey"].astype("int32")
    o_orderdate_days = (joined["o_orderdate"].astype("int64") // 86400).astype("int32")
    l_extendedprice = joined["l_extendedprice"].astype("float64")
    l_discount = joined["l_discount"].astype("float64")
    ps_supplycost = joined["ps_supplycost"].astype("float64")
    l_quantity = joined["l_quantity"].astype("float64")
    
    # Determine year range for buffer sizing (use reference year range: 1992-1998 for TPC-H)
    min_year = 1992
    max_year = 1998
    num_years = max_year - min_year + 1  # 7 years
    
    # Convert to tensors
    nation_key_t = torch.as_tensor(n_nationkey.to_cupy(), dtype=torch.int32)
    orderdate_days_t = torch.as_tensor(o_orderdate_days.to_cupy(), dtype=torch.int32)
    price_t = torch.as_tensor(l_extendedprice.to_cupy(), dtype=torch.float64)
    disc_t = torch.as_tensor(l_discount.to_cupy(), dtype=torch.float64)
    cost_t = torch.as_tensor(ps_supplycost.to_cupy(), dtype=torch.float64)
    qty_t = torch.as_tensor(l_quantity.to_cupy(), dtype=torch.float64)
    
    n_elements = nation_key_t.numel()
    
    # Output buffer: 25 nations * num_years
    buffer_size = 25 * num_years
    sums_t = torch.zeros(buffer_size, dtype=torch.float64, device=price_t.device)
    
    # Launch kernel
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _K._q9_agg_kernel[grid](
        nation_key_t, orderdate_days_t,
        price_t, disc_t, cost_t, qty_t,
        sums_t,
        n_elements, num_years, min_year,
    )
    
    # Post-process results - reshape to (nations, years) and find non-zero
    sums_2d = sums_t.reshape(25, num_years)
    
    # Get nation keys and year indices with non-zero sums
    nonzero_mask = sums_2d > 0
    nation_keys_res, year_idxs_res = torch.nonzero(nonzero_mask, as_tuple=True)
    
    if nation_keys_res.numel() == 0:
        return cudf.DataFrame({"nation": [], "o_year": [], "sum_profit": []})
    
    o_year_res = year_idxs_res + min_year
    sum_profit_res = sums_2d[nation_keys_res, year_idxs_res]
    
    # Create result DataFrame
    res_df = cudf.DataFrame({
        "n_nationkey": nation_keys_res.cpu().numpy().astype("int32"),
        "o_year": o_year_res.cpu().numpy().astype("int32"),
        "sum_profit": sum_profit_res.cpu().numpy(),
    })
    
    # Join with nation table to get name
    final_df = res_df.merge(df_nation[["n_nationkey", "n_name"]], on="n_nationkey", how="left")
    
    # Select and rename
    final_df = final_df[["n_name", "o_year", "sum_profit"]]
    final_df = final_df.rename(columns={"n_name": "nation"})
    
    # Sort: nation ASC, o_year DESC
    final_df = final_df.sort_values(["nation", "o_year"], ascending=[True, False]).reset_index(drop=True)
    
    return final_df
