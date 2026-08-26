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
def _q9_fused_kernel(
    l_extendedprice_ptr,
    l_discount_ptr,
    ps_supplycost_ptr,
    l_quantity_ptr,
    o_year_ptr,
    nation_idx_ptr,
    out_sum_ptr,
    out_count_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused kernel: compute amount for each row and atomically sum by (nation_idx, o_year).
    Output: out_sum[nation_idx * 10000 + o_year] += amount
            out_count[nation_idx * 10000 + o_year] += 1 (for diagnostics)
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load all inputs (all rows match after prior filtering/joins)
    price = tl.load(l_extendedprice_ptr + offs, mask=mask, other=0.0)
    discount = tl.load(l_discount_ptr + offs, mask=mask, other=0.0)
    supplycost = tl.load(ps_supplycost_ptr + offs, mask=mask, other=0.0)
    quantity = tl.load(l_quantity_ptr + offs, mask=mask, other=0.0)
    o_year = tl.load(o_year_ptr + offs, mask=mask, other=0)
    nation_idx = tl.load(nation_idx_ptr + offs, mask=mask, other=0)
    
    # Compute amount: l_extendedprice * (1 - l_discount) - ps_supplycost * l_quantity
    amount = price * (1.0 - discount) - supplycost * quantity
    
    # Compute flat index for groupby: nation_idx * 10000 + o_year
    # (o_year typically in range 1992-1998, fits in 10000 buckets per nation)
    group_idx = nation_idx * 10000 + o_year
    
    # Atomic add to global sum and count (for verification)
    tl.atomic_add(out_sum_ptr + group_idx, tl.where(mask, amount, 0.0))
    tl.atomic_add(out_count_ptr + group_idx, tl.where(mask, 1, 0))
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
      - cuDF: filter part by name, perform multi-table joins to build final row set.
      - Triton: fused kernel computes amount per row and atomically aggregates by (nation, o_year).
      - Result: cuDF groupby on reduced tensors for final sort.
    
    Params:
      name_pattern (str): substring to filter part names (without % wildcards).
    """
    df_part = tables["part"]
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_partsupp = tables["partsupp"]
    df_orders = tables["orders"]
    df_nation = tables["nation"]

    # === cuDF Phase: Join and filter ===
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

    # === Prepare GPU tensors ===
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
    
    # Map nation names to indices for grouping; build reverse map for final output
    nation_names = df_nation["n_name"].to_pandas().unique()
    nation_to_idx = {n: i for i, n in enumerate(nation_names)}
    idx_to_nation = {i: n for n, i in nation_to_idx.items()}
    
    nation_name_series = joined["n_name"].to_pandas()
    nation_idx = torch.tensor(
        [nation_to_idx[n] for n in nation_name_series.values],
        dtype=torch.int32,
        device=l_extendedprice.device,
    )

    # === Fused Triton kernel: compute amount + atomically aggregate ===
    # Output buffer: [nation_idx * 10000 + o_year] -> sum_amount
    # We assume nation_idx < 25 and o_year in reasonable range (1992-1998 -> fits in 10000)
    max_groups = 25 * 10000  # 250k slots, ~2 MB per float64
    out_sum = torch.zeros(max_groups, dtype=torch.float64, device=l_extendedprice.device)
    out_count = torch.zeros(max_groups, dtype=torch.int32, device=l_extendedprice.device)

    grid = lambda meta: (triton.cdiv(n_rows, meta["BLOCK_SIZE"]),)
    _K._q9_fused_kernel[grid](
        l_extendedprice,
        l_discount,
        ps_supplycost,
        l_quantity,
        o_year,
        nation_idx,
        out_sum,
        out_count,
        n_rows,
    )

    # === Post-process: extract groups, build final DataFrame ===
    # Convert GPU tensors back to CPU for groupby construction
    out_sum_cpu = out_sum.cpu()
    out_count_cpu = out_count.cpu()

    result_rows = []
    for flat_idx in range(max_groups):
        count_val = out_count_cpu[flat_idx].item()
        if count_val > 0:
            n_idx = flat_idx // 10000
            year = flat_idx % 10000
            sum_val = out_sum_cpu[flat_idx].item()
            nation_name = idx_to_nation[n_idx]
            result_rows.append({
                "nation": nation_name,
                "o_year": year,
                "sum_profit": sum_val,
            })

    # === Build result DataFrame and sort ===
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
