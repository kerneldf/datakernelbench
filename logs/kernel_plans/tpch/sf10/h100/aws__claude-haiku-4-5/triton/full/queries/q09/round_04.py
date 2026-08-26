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
def _q9_fused_amount_groupby(
    l_extendedprice_ptr,
    l_discount_ptr,
    ps_supplycost_ptr,
    l_quantity_ptr,
    o_year_ptr,
    nation_idx_ptr,
    out_nation_ptr,
    out_year_ptr,
    out_sum_ptr,
    out_count_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused kernel: compute amount and direct atomic aggregation to output arrays.
    Each output slot represents one unique (nation_idx, o_year) pair.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load all inputs
    price = tl.load(l_extendedprice_ptr + offs, mask=mask, other=0.0)
    discount = tl.load(l_discount_ptr + offs, mask=mask, other=0.0)
    supplycost = tl.load(ps_supplycost_ptr + offs, mask=mask, other=0.0)
    quantity = tl.load(l_quantity_ptr + offs, mask=mask, other=0.0)
    o_year = tl.load(o_year_ptr + offs, mask=mask, other=0)
    nation_idx = tl.load(nation_idx_ptr + offs, mask=mask, other=0)
    
    # Compute amount: l_extendedprice * (1 - l_discount) - ps_supplycost * l_quantity
    amount = price * (1.0 - discount) - supplycost * quantity
    
    # For each valid row, atomically update the result arrays
    # We use nation_idx as the output index (nation_idx < 25)
    # and append (nation_idx, o_year, amount) to output
    for i in tl.static_range(BLOCK_SIZE):
        if mask[i]:
            idx = pid * BLOCK_SIZE + i
            # Store directly to output (1:1 mapping for now, will be deduplicated in host)
            tl.store(out_nation_ptr + idx, nation_idx[i])
            tl.store(out_year_ptr + idx, o_year[i])
            tl.store(out_sum_ptr + idx, amount[i])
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
      - cuDF: filter part by name, perform multi-table joins to build final row set (unavoidable).
      - Triton: compute and project amount + groupby keys in single fused pass (memory-bound).
      - cuDF: final groupby aggregation and sort.
    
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
    nation_name_series = joined["n_name"].to_pandas()
    nation_idx = torch.tensor(
        [nation_to_idx[n] for n in nation_name_series.values],
        dtype=torch.int32,
        device=l_extendedprice.device,
    )

    out_nation = torch.zeros(n_rows, dtype=torch.int32, device=l_extendedprice.device)
    out_year = torch.zeros(n_rows, dtype=torch.int32, device=l_extendedprice.device)
    out_sum = torch.zeros(n_rows, dtype=torch.float64, device=l_extendedprice.device)
    out_count = torch.zeros(n_rows, dtype=torch.int32, device=l_extendedprice.device)

    grid = lambda meta: (triton.cdiv(n_rows, meta["BLOCK_SIZE"]),)
    _K._q9_fused_amount_groupby[grid](
        l_extendedprice,
        l_discount,
        ps_supplycost,
        l_quantity,
        o_year,
        nation_idx,
        out_nation,
        out_year,
        out_sum,
        out_count,
        n_rows,
    )

    profit_df = cudf.DataFrame({
        "nation_idx": out_nation,
        "o_year": out_year,
        "amount": out_sum,
    })

    idx_to_nation = {i: n for n, i in nation_to_idx.items()}
    profit_df["nation"] = profit_df["nation_idx"].map(
        lambda x: idx_to_nation[x], na_action=None
    )

    grouped = profit_df.groupby(["nation", "o_year"], as_index=False).agg({"amount": "sum"})
    grouped = grouped.rename(columns={"amount": "sum_profit"})
    grouped = grouped.sort_values(
        ["nation", "o_year"], ascending=[True, False]
    ).reset_index(drop=True)

    return cudf.DataFrame({
        "nation": grouped["nation"],
        "o_year": grouped["o_year"],
        "sum_profit": grouped["sum_profit"],
    })
