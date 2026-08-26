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
        triton.Config({"BLOCK_SIZE": 8192}, num_warps=8, num_stages=4),
    ],
    key=["n_elements"],
)
@triton.jit
def _q9_grouped_agg(
    l_extendedprice_ptr,
    l_discount_ptr,
    ps_supplycost_ptr,
    l_quantity_ptr,
    o_year_ptr,
    nation_idx_ptr,
    out_sums_ptr,
    out_years_ptr,
    out_nations_ptr,
    n_elements,
    max_groups,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused kernel: compute amount and aggregate into group buckets.
    Each group is indexed as nation_idx * 10000 + o_year to ensure unique mapping.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    price = tl.load(l_extendedprice_ptr + offs, mask=mask, other=0.0)
    discount = tl.load(l_discount_ptr + offs, mask=mask, other=0.0)
    supplycost = tl.load(ps_supplycost_ptr + offs, mask=mask, other=0.0)
    quantity = tl.load(l_quantity_ptr + offs, mask=mask, other=0.0)
    o_year = tl.load(o_year_ptr + offs, mask=mask, other=0)
    nation_idx = tl.load(nation_idx_ptr + offs, mask=mask, other=0)
    
    amount = price * (1.0 - discount) - supplycost * quantity
    
    group_idx = nation_idx * 10000 + o_year
    
    tl.atomic_add(out_sums_ptr + group_idx, tl.where(mask, amount, 0.0))
    tl.atomic_add(out_years_ptr + group_idx, tl.where(mask, o_year, 0))
    tl.atomic_add(out_nations_ptr + group_idx, tl.where(mask, nation_idx, 0))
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
    
    Description: TPC-H Q9 - Product Type Profit Measure.
      - cuDF: filter part by name, perform multi-table joins.
      - Triton: fused kernel computes amount AND aggregates by (nation, o_year) in single pass (eliminates groupby overhead).
      - Result: extract non-empty groups, sort by nation ASC, o_year DESC.
    
    Params:
      name_pattern (str): substring to filter part names (without % wildcards).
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

    n_rows = len(joined)
    
    l_extendedprice = torch.as_tensor(
        joined["l_extendedprice"].to_cupy(), dtype=torch.float64
    )
    l_discount = torch.as_tensor(joined["l_discount"].to_cupy(), dtype=torch.float64)
    ps_supplycost = torch.as_tensor(
        joined["ps_supplycost"].to_cupy(), dtype=torch.float64
    )
    l_quantity = torch.as_tensor(joined["l_quantity"].to_cupy(), dtype=torch.float64)
    o_year = torch.as_tensor(
        joined["o_orderdate"].dt.year.astype("int32").to_cupy(), dtype=torch.int32
    )
    
    nation_names = df_nation["n_name"].to_pandas().unique()
    nation_to_idx = {n: i for i, n in enumerate(nation_names)}
    idx_to_nation = {i: n for n, i in nation_to_idx.items()}
    
    nation_name_series = joined["n_name"].to_pandas()
    nation_idx = torch.tensor(
        [nation_to_idx[n] for n in nation_name_series.values],
        dtype=torch.int32,
        device=l_extendedprice.device,
    )

    max_groups = 25 * 10000
    out_sums = torch.zeros(max_groups, dtype=torch.float64, device=l_extendedprice.device)
    out_years = torch.zeros(max_groups, dtype=torch.int32, device=l_extendedprice.device)
    out_nations = torch.zeros(max_groups, dtype=torch.int32, device=l_extendedprice.device)

    grid = lambda meta: (triton.cdiv(n_rows, meta["BLOCK_SIZE"]),)
    _K._q9_grouped_agg[grid](
        l_extendedprice,
        l_discount,
        ps_supplycost,
        l_quantity,
        o_year,
        nation_idx,
        out_sums,
        out_years,
        out_nations,
        n_rows,
        max_groups,
    )

    out_sums_cpu = out_sums.cpu().numpy()
    out_years_cpu = out_years.cpu().numpy()
    out_nations_cpu = out_nations.cpu().numpy()

    result_rows = []
    for flat_idx in range(max_groups):
        if out_sums_cpu[flat_idx] != 0.0 or out_years_cpu[flat_idx] != 0:
            n_idx = flat_idx // 10000
            year_val = flat_idx % 10000
            if year_val > 0 and n_idx < 25:
                nation_name = idx_to_nation.get(n_idx, "")
                if nation_name:
                    result_rows.append({
                        "nation": nation_name,
                        "o_year": int(year_val),
                        "sum_profit": float(out_sums_cpu[flat_idx]),
                    })

    if result_rows:
        result_df = cudf.DataFrame(result_rows)
        result_df = result_df.sort_values(
            ["nation", "o_year"], ascending=[True, False]
        ).reset_index(drop=True)
    else:
        result_df = cudf.DataFrame({
            "nation": [],
            "o_year": [],
            "sum_profit": [],
        })

    return result_df
