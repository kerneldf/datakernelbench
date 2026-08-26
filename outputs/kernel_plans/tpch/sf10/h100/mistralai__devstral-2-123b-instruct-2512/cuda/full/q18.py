import cudf
import pandas as pd
import torch

def run_query(
    tables: dict[str, cudf.DataFrame],
    qty_threshold: float = 300.0,
    limit: int = 100
) -> cudf.DataFrame:
    """
    SQL:
      SELECT c_name, c_custkey, o_orderkey, o_orderdate, o_totalprice, sum(l_quantity)
      FROM customer, orders, lineitem
      WHERE o_orderkey IN (
          SELECT l_orderkey FROM lineitem GROUP BY l_orderkey HAVING sum(l_quantity) > 300)
        AND c_custkey = o_custkey
        AND o_orderkey = l_orderkey
      GROUP BY c_name, c_custkey, o_orderkey, o_orderdate, o_totalprice
      ORDER BY o_totalprice DESC, o_orderdate
      LIMIT 100;
    Description: Optimized TPC-H Q18 using cuDF's native GPU-accelerated operations.
                 Uses efficient groupby and merge operations with minimal data movement.
    Params:
      qty_threshold (float): HAVING sum(l_quantity) > threshold.
      limit (int): number of rows to return.
    """
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_customer = tables["customer"]

    # Step 1: Filter lineitem to get qualifying orderkeys (GPU groupby + filter)
    big_orders = (df_lineitem
                 .groupby("l_orderkey", as_index=False)
                 .agg({"l_quantity": "sum"})
                 .rename(columns={"l_orderkey": "o_orderkey", "l_quantity": "sum_qty"}))
    big_orders = big_orders[big_orders["sum_qty"] > qty_threshold]

    # Step 2: Inner join with orders (GPU merge)
    result = df_orders.merge(big_orders, on="o_orderkey", how="inner")

    # Step 3: Inner join with customer (GPU merge)
    result = result.merge(df_customer[["c_custkey", "c_name"]], left_on="o_custkey", right_on="c_custkey", how="inner")

    # Step 4: Final ordering and limit (GPU sort)
    result = (result
             .sort_values(["o_totalprice", "o_orderdate"], ascending=[False, True])
             .head(limit)
             .reset_index(drop=True))

    # Ensure correct column order and names
    result = cudf.DataFrame({
        "c_name": result["c_name"],
        "c_custkey": result["c_custkey"],
        "o_orderkey": result["o_orderkey"],
        "o_orderdate": result["o_orderdate"],
        "o_totalprice": result["o_totalprice"],
        "sum(l_quantity)": result["sum_qty"]
    })

    return result
