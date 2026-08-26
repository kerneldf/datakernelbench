import torch
import cudf
import pandas as pd

def run_query(tables: dict[str, cudf.DataFrame], name_pattern: str = "green") -> cudf.DataFrame:
    """
    SQL: SELECT nation, o_year, sum(amount) AS sum_profit FROM (SELECT n_name AS nation, extract(year FROM o_orderdate) AS o_year, l_extendedprice * (1 - l_discount) - ps_supplycost * l_quantity AS amount FROM part, supplier, lineitem, partsupp, orders, nation WHERE s_suppkey = l_suppkey AND ps_suppkey = l_suppkey AND ps_partkey = l_partkey AND p_partkey = l_partkey AND o_orderkey = l_orderkey AND s_nationkey = n_nationkey AND p_name LIKE '%green%') AS profit GROUP BY nation, o_year ORDER BY nation, o_year DESC;
    Description: TPC-H Q9 - Product Type Profit Measure. Optimized aggregation path using torch.scatter_add instead of cuDF groupby.
                 Joins performed in cuDF (required for string operations). Aggregation uses torch native scatter_add 
                 which is faster than cuDF groupby for this use case, avoiding groupby overhead.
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
    
    # 3. Convert to torch tensors on GPU
    def to_torch(obj, dtype):
        if hasattr(obj, 'to_cupy'):
            return torch.as_tensor(obj.to_cupy(), dtype=dtype)
        return torch.as_tensor(obj, dtype=dtype, device='cuda')
    
    nation_codes = to_torch(nation_codes_series, torch.int64)
    year_codes = to_torch(year_codes_series, torch.int64)
    price = to_torch(joined["l_extendedprice"], torch.float64)
    discount = to_torch(joined["l_discount"], torch.float64)
    cost = to_torch(joined["ps_supplycost"], torch.float64)
    qty = to_torch(joined["l_quantity"], torch.float64)
    
    # 4. Compute amount and aggregate using torch.scatter_add (faster than cuDF groupby)
    n_elements = price.numel()
    num_groups = num_nations * num_years
    
    # Compute group index for each row
    group_ids = nation_codes * num_years + year_codes
    
    # Compute amount in torch
    amount = price * (1.0 - discount) - cost * qty
    
    # Use scatter_add for aggregation (highly optimized in torch)
    out_buffer = torch.zeros(num_groups, dtype=torch.float64, device=price.device)
    out_buffer.scatter_add_(0, group_ids, amount)
    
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
