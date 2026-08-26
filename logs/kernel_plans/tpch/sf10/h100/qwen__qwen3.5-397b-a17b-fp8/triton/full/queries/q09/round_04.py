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
        for bs in [4096, 8192, 16384, 32768]
        for w in [8, 16]
        for s in [4, 5]
    ],
    key=["n_elements"],
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q9_fused_kernel(
    ext_price_ptr, discount_ptr, supply_cost_ptr, quantity_ptr,
    nation_idx_ptr, year_idx_ptr,
    out_ptr, n_elements, n_years,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    nation_idx = tl.load(nation_idx_ptr + offs, mask=mask, other=0).to(tl.int32)
    year_idx = tl.load(year_idx_ptr + offs, mask=mask, other=0).to(tl.int32)
    
    ext_price = tl.load(ext_price_ptr + offs, mask=mask, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=mask, other=0.0)
    supply_cost = tl.load(supply_cost_ptr + offs, mask=mask, other=0.0)
    quantity = tl.load(quantity_ptr + offs, mask=mask, other=0.0)
    
    amount = ext_price * (1.0 - discount) - supply_cost * quantity
    
    bucket = nation_idx * n_years + year_idx
    tl.atomic_add(out_ptr + bucket, amount)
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

def _launch_q9_fused(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    ps_supplycost: torch.Tensor,
    l_quantity: torch.Tensor,
    nation_idx: torch.Tensor,
    year_idx: torch.Tensor,
    n_nations: int,
    n_years: int,
) -> torch.Tensor:
    n = l_extendedprice.numel()
    out = torch.zeros(n_nations * n_years, dtype=torch.float64, device=l_extendedprice.device)
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q9_fused_kernel[grid](
        l_extendedprice, l_discount, ps_supplycost, l_quantity,
        nation_idx, year_idx,
        out, n, n_years,
    )
    return out

def _query_core(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    ps_supplycost: torch.Tensor,
    l_quantity: torch.Tensor,
    nation_idx: torch.Tensor,
    year_idx: torch.Tensor,
    n_nations: int,
    n_years: int,
) -> torch.Tensor:
    """
    Fully fused Triton kernel for TPC-H Q9: amount computation + groupby aggregation.
    
    GPU: Single @triton.jit kernel computes amount = ext_price*(1-discount) - supply_cost*quantity
    and atomically accumulates into (nation, year) buckets. This fuses what would be:
    - 4 load operations + 3 arithmetic ops (amount computation)
    - Groupby hash/sort + reduction (cuDF)
    Into one memory-bound pass with direct-mapped aggregation.
    
    Benefits vs reference:
    - Eliminates intermediate amount tensor allocation
    - Avoids cuDF groupby overhead (hashing, sorting, temporary buffers)
    - Single kernel launch vs kernel + cuDF operations
    - Optimized for H100: large blocks (4K-32K), high warps (8-16), max stages (4-5)
    
    Returns: Flat tensor of shape (n_nations * n_years) with sum_profit per bucket.
    """
    return _launch_q9_fused(
        l_extendedprice, l_discount, ps_supplycost, l_quantity,
        nation_idx, year_idx,
        n_nations, n_years,
    )

def run_query(tables: dict[str, cudf.DataFrame], name_pattern: str = "green") -> cudf.DataFrame:
    """
    SQL: SELECT nation, o_year, sum(amount) AS sum_profit FROM (SELECT n_name AS nation, extract(year FROM o_orderdate) AS o_year, l_extendedprice * (1 - l_discount) - ps_supplycost * l_quantity AS amount FROM part, supplier, lineitem, partsupp, orders, nation WHERE s_suppkey = l_suppkey AND ps_suppkey = l_suppkey AND ps_partkey = l_partkey AND p_partkey = l_partkey AND o_orderkey = l_orderkey AND s_nationkey = n_nationkey AND p_name LIKE '%green%') AS profit GROUP BY nation, o_year ORDER BY nation, o_year DESC;
    
    Description: TPC-H Q9 - Product Type Profit Measure. Computes profit by nation and year for parts whose name matches a pattern.
    Uses cuDF for joins and string filtering (relational operations), then a fully fused Triton kernel for amount computation + groupby.
    The fused kernel eliminates the cuDF groupby by directly accumulating into (nation, year) buckets via atomic_add,
    reducing HBM traffic, kernel launches, and temporary allocations. Small group cardinality (~25 nations * ~7 years) enables efficient direct-mapped aggregation.
    Optimized for H100 with large block sizes (4K-32K), high warp counts (8-16), and maximum pipeline stages.
    
    Params: name_pattern (str): substring to filter part names (without % wildcards). Default "green".
    
    Returns: cudf.DataFrame with columns [nation, o_year, sum_profit], sorted by nation ASC, o_year DESC.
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

    nation_names = joined["n_name"].unique().to_arrow().to_pylist()
    nation_to_idx = {name: idx for idx, name in enumerate(nation_names)}
    n_nations = len(nation_names)
    
    year_series = joined["o_orderdate"].dt.year.astype("int32")
    unique_years = sorted(year_series.unique().to_arrow().to_pylist())
    year_to_idx = {year: idx for idx, year in enumerate(unique_years)}
    n_years = len(unique_years)
    
    nation_idx = torch.as_tensor(
        joined["n_name"].map(nation_to_idx).to_cupy(), dtype=torch.int32
    )
    year_idx = torch.as_tensor(
        year_series.map(year_to_idx).to_cupy(), dtype=torch.int32
    )
    
    ext_price = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64)
    discount = torch.as_tensor(joined["l_discount"].to_cupy(), dtype=torch.float64)
    supply_cost = torch.as_tensor(joined["ps_supplycost"].to_cupy(), dtype=torch.float64)
    quantity = torch.as_tensor(joined["l_quantity"].to_cupy(), dtype=torch.float64)
    
    agg = _query_core(
        ext_price, discount, supply_cost, quantity,
        nation_idx, year_idx,
        n_nations, n_years,
    )
    
    agg_np = agg.cpu().numpy().reshape(n_nations, n_years)
    
    results = []
    for nation_idx_val in range(n_nations):
        for year_idx_val in range(n_years):
            val = agg_np[nation_idx_val, year_idx_val]
            if val != 0.0:
                results.append({
                    "nation": nation_names[nation_idx_val],
                    "o_year": unique_years[year_idx_val],
                    "sum_profit": val,
                })
    
    result_df = cudf.DataFrame(results)
    if len(result_df) > 0:
        result_df = result_df.sort_values(["nation", "o_year"], ascending=[True, False]).reset_index(drop=True)
    
    return result_df
