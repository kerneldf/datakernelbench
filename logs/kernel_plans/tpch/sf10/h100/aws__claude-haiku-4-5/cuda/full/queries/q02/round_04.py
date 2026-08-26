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
        Optimized approach: aggressive early filtering and careful join ordering to preserve p_mfgr correctly.
        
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

    # Step 1: Filter region
    region_mask = df_region["r_name"] == region_name
    eu_region_keys = set(df_region.loc[region_mask, "r_regionkey"].to_arrow().to_pylist())

    # Step 2: Filter nations by region
    nation_mask = df_nation["n_regionkey"].isin(eu_region_keys)
    nation_eu = df_nation[nation_mask].reset_index(drop=True)
    nation_eu = cudf.DataFrame({
        "n_nationkey": nation_eu["n_nationkey"].reset_index(drop=True),
        "n_name": nation_eu["n_name"].reset_index(drop=True)
    })
    eu_nation_keys = set(nation_eu["n_nationkey"].to_arrow().to_pylist())

    # Step 3: Filter suppliers by nation
    supp_mask = df_supplier["s_nationkey"].isin(eu_nation_keys)
    supp_eu = df_supplier[supp_mask].reset_index(drop=True)
    eu_supp_keys = set(supp_eu["s_suppkey"].to_arrow().to_pylist())

    # Step 4: Filter partsupp by supplier and compute min cost per part
    ps_mask = df_partsupp["ps_suppkey"].isin(eu_supp_keys)
    ps_eu = df_partsupp[ps_mask].reset_index(drop=True)
    ps_eu = cudf.DataFrame({
        "ps_partkey": ps_eu["ps_partkey"].reset_index(drop=True),
        "ps_suppkey": ps_eu["ps_suppkey"].reset_index(drop=True),
        "ps_supplycost": ps_eu["ps_supplycost"].reset_index(drop=True)
    })
    min_cost = ps_eu.groupby("ps_partkey", as_index=False)["ps_supplycost"].min()
    min_cost = cudf.DataFrame({
        "ps_partkey": min_cost["ps_partkey"].reset_index(drop=True),
        "min_supplycost": min_cost["ps_supplycost"].reset_index(drop=True)
    })

    # Step 5: Filter parts
    part_mask = (df_part["p_size"] == size_val) & (df_part["p_type"].str.endswith(type_suffix))
    parts_f = df_part[part_mask].reset_index(drop=True)
    parts_f = cudf.DataFrame({
        "p_partkey": parts_f["p_partkey"].reset_index(drop=True),
        "p_mfgr": parts_f["p_mfgr"].reset_index(drop=True)
    })

    # Step 6: Join parts with min costs
    parts_min = parts_f.merge(min_cost, left_on="p_partkey", right_on="ps_partkey", how="inner").reset_index(drop=True)
    parts_min = cudf.DataFrame({
        "p_partkey": parts_min["p_partkey"].reset_index(drop=True),
        "p_mfgr": parts_min["p_mfgr"].reset_index(drop=True),
        "ps_partkey": parts_min["ps_partkey"].reset_index(drop=True),
        "min_supplycost": parts_min["min_supplycost"].reset_index(drop=True)
    })

    # Step 7: Filter ps_eu to rows with matching min cost
    ps_with_cost = ps_eu.merge(parts_min[["ps_partkey", "min_supplycost"]], on="ps_partkey", how="inner").reset_index(drop=True)
    ps_final = ps_with_cost[ps_with_cost["ps_supplycost"] == ps_with_cost["min_supplycost"]].reset_index(drop=True)
    ps_final = cudf.DataFrame({
        "ps_suppkey": ps_final["ps_suppkey"].reset_index(drop=True),
        "ps_partkey": ps_final["ps_partkey"].reset_index(drop=True)
    })

    # Step 8: Join with supplier info
    supp_info = cudf.DataFrame({
        "s_suppkey": supp_eu["s_suppkey"].reset_index(drop=True),
        "s_name": supp_eu["s_name"].reset_index(drop=True),
        "s_address": supp_eu["s_address"].reset_index(drop=True),
        "s_phone": supp_eu["s_phone"].reset_index(drop=True),
        "s_acctbal": supp_eu["s_acctbal"].reset_index(drop=True),
        "s_comment": supp_eu["s_comment"].reset_index(drop=True),
        "s_nationkey": supp_eu["s_nationkey"].reset_index(drop=True)
    })
    result = ps_final.merge(supp_info, left_on="ps_suppkey", right_on="s_suppkey", how="inner").reset_index(drop=True)

    # Step 9: Attach nation name
    result = result.merge(nation_eu.rename(columns={"n_nationkey": "s_nationkey"}), on="s_nationkey", how="inner").reset_index(drop=True)

    # Step 10: Attach p_mfgr from parts_min using ps_partkey
    result = result.merge(parts_min[["ps_partkey", "p_mfgr"]], on="ps_partkey", how="inner").reset_index(drop=True)

    # Step 11: Project final columns
    final = cudf.DataFrame({
        "s_acctbal": result["s_acctbal"].reset_index(drop=True),
        "s_name": result["s_name"].reset_index(drop=True),
        "n_name": result["n_name"].reset_index(drop=True),
        "p_partkey": result["ps_partkey"].reset_index(drop=True),
        "p_mfgr": result["p_mfgr"].reset_index(drop=True),
        "s_address": result["s_address"].reset_index(drop=True),
        "s_phone": result["s_phone"].reset_index(drop=True),
        "s_comment": result["s_comment"].reset_index(drop=True)
    })

    # Step 12: Sort
    final = final.sort_values(
        by=["s_acctbal", "n_name", "s_name", "p_partkey"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)

    # Apply limit
    if len(final) > limit:
        final = final.iloc[:limit].reset_index(drop=True)
    
    return final
