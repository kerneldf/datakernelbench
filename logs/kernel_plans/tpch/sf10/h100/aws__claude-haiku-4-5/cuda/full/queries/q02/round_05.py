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
        TPC-H Q2. Optimized with early filtering and single-pass joins to reduce cardinality quickly.
        
    Params:
        size_val: part size filter (default 15)
        type_suffix: suffix for p_type LIKE match (default 'BRASS')
        region_name: region filter (default 'EUROPE')
        limit: number of rows to return (default 100)
    """
    df_part = tables["part"].reset_index(drop=True)
    df_supplier = tables["supplier"].reset_index(drop=True)
    df_partsupp = tables["partsupp"].reset_index(drop=True)
    df_nation = tables["nation"].reset_index(drop=True)
    df_region = tables["region"].reset_index(drop=True)

    # Step 1: European region keys (very small set)
    eu_region_keys = df_region[df_region["r_name"] == region_name]["r_regionkey"].to_arrow().to_pylist()

    # Step 2: European nations
    nation_eu = df_nation[df_nation["n_regionkey"].isin(eu_region_keys)].reset_index(drop=True)

    # Step 3: European suppliers
    eu_nation_keys = nation_eu["n_nationkey"].to_arrow().to_pylist()
    supp_eu = df_supplier[df_supplier["s_nationkey"].isin(eu_nation_keys)].reset_index(drop=True)

    # Step 4: European partsupp
    eu_supp_keys = supp_eu["s_suppkey"].to_arrow().to_pylist()
    ps_eu = df_partsupp[df_partsupp["ps_suppkey"].isin(eu_supp_keys)].reset_index(drop=True)

    # Step 5: Min cost per part
    min_cost = ps_eu.groupby("ps_partkey", as_index=False)["ps_supplycost"].min()
    min_cost.columns = ["ps_partkey", "min_supplycost"]

    # Step 6: Filtered parts
    parts_f = df_part[(df_part["p_size"] == size_val) & (df_part["p_type"].str.endswith(type_suffix))].reset_index(drop=True)

    # Step 7: Join parts with min costs
    parts_min = parts_f.merge(min_cost, left_on="p_partkey", right_on="ps_partkey", how="inner").reset_index(drop=True)

    # Step 8: Join ps_eu with parts_min to filter by min cost
    cand = ps_eu.merge(parts_min[["ps_partkey", "min_supplycost"]], on="ps_partkey", how="inner").reset_index(drop=True)
    cand = cand[cand["ps_supplycost"] == cand["min_supplycost"]].reset_index(drop=True)

    # Step 9: Join with suppliers
    result = cand.merge(supp_eu, left_on="ps_suppkey", right_on="s_suppkey", how="inner").reset_index(drop=True)

    # Step 10: Join with nations for n_name
    result = result.merge(nation_eu[["n_nationkey", "n_name"]], left_on="s_nationkey", right_on="n_nationkey", how="inner").reset_index(drop=True)

    # Step 11: Join with parts for p_mfgr (using ps_partkey which equals p_partkey)
    result = result.merge(parts_f[["p_partkey", "p_mfgr"]], left_on="ps_partkey", right_on="p_partkey", how="inner").reset_index(drop=True)

    # Step 12: Select and sort
    final = result[["s_acctbal", "s_name", "n_name", "ps_partkey", "p_mfgr", "s_address", "s_phone", "s_comment"]].copy()
    final.columns = ["s_acctbal", "s_name", "n_name", "p_partkey", "p_mfgr", "s_address", "s_phone", "s_comment"]
    
    final = final.sort_values(
        by=["s_acctbal", "n_name", "s_name", "p_partkey"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)

    if len(final) > limit:
        final = final.iloc[:limit].reset_index(drop=True)
    
    return final
