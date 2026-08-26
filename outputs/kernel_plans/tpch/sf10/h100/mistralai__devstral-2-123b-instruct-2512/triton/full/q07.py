import torch
import cudf
import pandas as pd

def run_query(
    tables: dict[str, cudf.DataFrame],
    nation_a: str = "FRANCE",
    nation_b: str = "GERMANY",
    shipdate_lo: str = "1995-01-01",
    shipdate_hi: str = "1996-12-31",
) -> cudf.DataFrame:
    """
    SQL: SELECT supp_nation, cust_nation, l_year, sum(volume) AS revenue FROM (
         SELECT n1.n_name AS supp_nation, n2.n_name AS cust_nation,
                extract(year FROM l_shipdate) AS l_year,
                l_extendedprice * (1 - l_discount) AS volume
         FROM supplier, lineitem, orders, customer, nation n1, nation n2
         WHERE s_suppkey = l_suppkey AND o_orderkey = l_orderkey
               AND c_custkey = o_custkey AND s_nationkey = n1.n_nationkey
               AND c_nationkey = n2.n_nationkey
               AND ((n1.n_name='FRANCE' AND n2.n_name='GERMANY')
                 OR (n1.n_name='GERMANY' AND n2.n_name='FRANCE'))
               AND l_shipdate BETWEEN DATE '1995-01-01' AND DATE '1996-12-31'
         ) GROUP BY supp_nation, cust_nation, l_year
         ORDER BY supp_nation, cust_nation, l_year;
    """
    # Join nations
    nations = tables["nation"][["n_nationkey", "n_name"]]
    suppliers = tables["supplier"].merge(nations, left_on="s_nationkey", right_on="n_nationkey")
    customers = tables["customer"].merge(nations, left_on="c_nationkey", right_on="n_nationkey")

    # Filter to relevant nations
    suppliers = suppliers[suppliers["n_name"].isin([nation_a, nation_b])]
    customers = customers[customers["n_name"].isin([nation_a, nation_b])]

    # Main join path
    lineitems = tables["lineitem"]
    orders = tables["orders"]

    # Combine all data
    df = lineitems.merge(tables["orders"], left_on="l_orderkey", right_on="o_orderkey")
    df = df.merge(suppliers[["s_suppkey", "n_name"]], left_on="l_suppkey", right_on="s_suppkey")
    df = df.merge(customers[["c_custkey", "n_name"]], left_on="o_custkey", right_on="c_custkey")

    # Filter to valid pairs
    valid_pairs = ((df["n_name_x"] == nation_a) & (df["n_name_y"] == nation_b)) | \
                  ((df["n_name_x"] == nation_b) & (df["n_name_y"] == nation_a))
    df = df[valid_pairs].reset_index(drop=True)

    # Extract year and compute volume
    df["l_year"] = df["l_shipdate"].dt.year
    df["volume"] = df["l_extendedprice"] * (1.0 - df["l_discount"])

    # Group and aggregate
    result = df.groupby(["n_name_x", "n_name_y", "l_year"])["volume"].sum().reset_index()
    result.columns = ["supp_nation", "cust_nation", "l_year", "revenue"]

    # Sort as expected
    result = result.sort_values(["supp_nation", "cust_nation", "l_year"]).reset_index(drop=True)
    return result
