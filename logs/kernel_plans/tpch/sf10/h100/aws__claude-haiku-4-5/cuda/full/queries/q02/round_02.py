import torch
import cudf


def run_query(
    tables: dict[str, cudf.DataFrame],
    size_val: int = 15,
    type_suffix: str = "BRASS",
    region_name: str = "EUROPE",
    limit: int = 100,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT s_acctbal, s_name, n_name, p_partkey, p_mfgr, s_address, s_phone, s_comment
        FROM part, supplier, partsupp, nation, region
        WHERE p_partkey = ps_partkey AND s_suppkey = ps_suppkey AND p_size = 15
          AND p_type LIKE '%BRASS' AND s_nationkey = n_nationkey
          AND n_regionkey = r_regionkey AND r_name = 'EUROPE'
          AND ps_supplycost = (SELECT min(ps_supplycost) FROM partsupp, supplier, nation, region
                               WHERE p_partkey = ps_partkey AND s_suppkey = ps_suppkey
                                 AND s_nationkey = n_nationkey AND n_regionkey = r_regionkey
                                 AND r_name = 'EUROPE')
        ORDER BY s_acctbal DESC, n_name, s_name, p_partkey
        LIMIT 100;
    
    Description:
        TPC-H Q2. Finds the supplier in EUROPE offering the lowest supply cost per qualifying part.
        Optimized approach: aggressive early filtering to reduce join cardinality before expensive operations.
        
    Params:
        size_val: part size filter (default 15)
        type_suffix: suffix for p_type LIKE match (default 'BRASS')
        region_name: region filter (default 'EUROPE')
        limit: number of rows to return (default 100)
    """
    df_part = tables["part"]
    df_supplier = tables["supplier"]
    df_partsupp = tables["partsupp"]
    df_nation = tables["nation"]
    df_region = tables["region"]

    # Step 1: Filter region
    region_mask = df_region["r_name"] == region_name
    eu_region_keys = set(df_region.loc[region_mask, "r_regionkey"].to_arrow().to_pylist())

    # Step 2: Filter nations by region
    nation_mask = df_nation["n_regionkey"].isin(eu_region_keys)
    nation_eu = df_nation[nation_mask][["n_nationkey", "n_name"]]
    eu_nation_keys = set(nation_eu["n_nationkey"].to_arrow().to_pylist())

    # Step 3: Filter suppliers by nation
    supp_mask = df_supplier["s_nationkey"].isin(eu_nation_keys)
    supp_eu = df_supplier[supp_mask]
    eu_supp_keys = set(supp_eu["s_suppkey"].to_arrow().to_pylist())

    # Step 4: Filter partsupp by supplier and compute min cost per part
    ps_mask = df_partsupp["ps_suppkey"].isin(eu_supp_keys)
    ps_eu = df_partsupp[ps_mask][["ps_partkey", "ps_suppkey", "ps_supplycost"]]
    min_cost = ps_eu.groupby("ps_partkey", as_index=False)["ps_supplycost"].min()
    min_cost.columns = ["ps_partkey", "min_supplycost"]

    # Step 5: Filter parts
    part_mask = (df_part["p_size"] == size_val) & (df_part["p_type"].str.endswith(type_suffix))
    parts_f = df_part[part_mask][["p_partkey", "p_mfgr"]]

    # Step 6: Join parts with min costs
    parts_min = parts_f.merge(min_cost, left_on="p_partkey", right_on="ps_partkey", how="inner")

    # Step 7: Filter ps_eu to rows with matching min cost
    ps_merged = ps_eu.merge(parts_min[["ps_partkey", "min_supplycost"]], on="ps_partkey", how="inner")
    ps_final = ps_merged[ps_merged["ps_supplycost"] == ps_merged["min_supplycost"]][["ps_suppkey", "ps_partkey"]]

    # Step 8: Join with supplier info
    supp_info = supp_eu[["s_suppkey", "s_name", "s_address", "s_phone", "s_acctbal", "s_comment", "s_nationkey"]]
    result = ps_final.merge(supp_info, left_on="ps_suppkey", right_on="s_suppkey", how="inner")

    # Step 9: Attach part mfgr
    part_info = parts_f[["p_partkey", "p_mfgr"]]
    result = result.merge(part_info, on="p_partkey", how="inner")

    # Step 10: Attach nation name
    result = result.merge(nation_eu.rename(columns={"n_nationkey": "s_nationkey"}), on="s_nationkey", how="inner")

    # Final column selection and sort
    final = result[["s_acctbal", "s_name", "n_name", "p_partkey", "p_mfgr", "s_address", "s_phone", "s_comment"]]
    final = final.sort_values(
        by=["s_acctbal", "n_name", "s_name", "p_partkey"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)

    # Apply limit
    if len(final) > limit:
        final = final.iloc[:limit].reset_index(drop=True)
    
    return final
