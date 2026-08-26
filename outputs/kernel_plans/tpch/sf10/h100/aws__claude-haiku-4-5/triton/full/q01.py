import torch
import cudf
import pandas as pd

def run_query(
    tables: dict[str, cudf.DataFrame],
    shipdate_hi: str = "1998-09-02",
) -> cudf.DataFrame:
    """
    SQL: SELECT l_returnflag, l_linestatus, sum(l_quantity) AS sum_qty,
         sum(l_extendedprice) AS sum_base_price,
         sum(l_extendedprice * (1 - l_discount)) AS sum_disc_price,
         sum(l_extendedprice * (1 - l_discount) * (1 + l_tax)) AS sum_charge,
         avg(l_quantity) AS avg_qty, avg(l_extendedprice) AS avg_price,
         avg(l_discount) AS avg_disc, count(*) AS count_order
         FROM lineitem WHERE l_shipdate <= CAST('1998-09-02' AS date)
         GROUP BY l_returnflag, l_linestatus ORDER BY l_returnflag, l_linestatus;
    
    Description: TPC-H Q1 with cuDF native groupby aggregation.
    Uses cuDF's highly optimized GPU-accelerated groupby implementation directly,
    avoiding Python/Triton overhead and leveraging cuDF's fused kernels.
    
    Params: shipdate_hi (str): upper-bound ship date filter.
    """
    df_lineitem = tables["lineitem"]
    
    shipdate_hi_date = pd.to_datetime(shipdate_hi).date()
    
    df_filtered = df_lineitem[df_lineitem["l_shipdate"] <= shipdate_hi_date]
    
    df_filtered = df_filtered.assign(
        l_disc_price=lambda x: x["l_extendedprice"] * (1.0 - x["l_discount"]),
        l_charge=lambda x: x["l_extendedprice"] * (1.0 - x["l_discount"]) * (1.0 + x["l_tax"])
    )
    
    result = df_filtered.groupby(["l_returnflag", "l_linestatus"], as_index=False).agg({
        "l_quantity": ["sum", "mean"],
        "l_extendedprice": ["sum", "mean"],
        "l_disc_price": "sum",
        "l_discount": "mean",
        "l_charge": "sum",
    })
    
    result.columns = [
        "l_returnflag", "l_linestatus",
        "sum_qty", "avg_qty",
        "sum_base_price", "avg_price",
        "sum_disc_price",
        "avg_disc",
        "sum_charge"
    ]
    
    count_result = df_filtered.groupby(["l_returnflag", "l_linestatus"], as_index=False).size()
    count_result.columns = ["l_returnflag", "l_linestatus", "count_order"]
    
    result = result.merge(count_result, on=["l_returnflag", "l_linestatus"])
    
    result = result.sort_values(["l_returnflag", "l_linestatus"]).reset_index(drop=True)
    
    result = result[[
        "l_returnflag", "l_linestatus",
        "sum_qty", "sum_base_price", "sum_disc_price", "sum_charge",
        "avg_qty", "avg_price", "avg_disc", "count_order"
    ]]
    
    return result
