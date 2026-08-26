import torch
import cudf
from typing import Tuple


def _query_core(
    diff: torch.Tensor,
    valid: torch.Tensor,
    group_id: torch.Tensor,
    num_groups: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    b1 = ((diff <= 30) & valid).to(torch.int64)
    b2 = ((diff > 30) & (diff <= 60) & valid).to(torch.int64)
    b3 = ((diff > 60) & (diff <= 90) & valid).to(torch.int64)
    b4 = ((diff > 90) & (diff <= 120) & valid).to(torch.int64)
    b5 = ((diff > 120) & valid).to(torch.int64)

    out1 = torch.zeros(num_groups, dtype=torch.int64, device=diff.device)
    out2 = torch.zeros(num_groups, dtype=torch.int64, device=diff.device)
    out3 = torch.zeros(num_groups, dtype=torch.int64, device=diff.device)
    out4 = torch.zeros(num_groups, dtype=torch.int64, device=diff.device)
    out5 = torch.zeros(num_groups, dtype=torch.int64, device=diff.device)

    out1.scatter_add_(0, group_id, b1)
    out2.scatter_add_(0, group_id, b2)
    out3.scatter_add_(0, group_id, b3)
    out4.scatter_add_(0, group_id, b4)
    out5.scatter_add_(0, group_id, b5)

    return out1, out2, out3, out4, out5


def run_query(
    tables: dict[str, cudf.DataFrame],
    d_month_seq_lo: int = 1200,
    d_month_seq_hi: int = 1211,
    top_n: int = 100,
) -> cudf.DataFrame:
    """
    SQL: SELECT w_substr, sm_type, web_name, sum(CASE WHEN (ws_ship_date_sk - ws_sold_date_sk <= 30) THEN 1 ELSE 0 END) AS "30 days", ... FROM web_sales, (SELECT SUBSTRING(w_warehouse_name,1,20) w_substr, * FROM warehouse) sq1, ship_mode, web_site, date_dim WHERE d_month_seq BETWEEN 1200 AND 1211 AND ws_ship_date_sk=d_date_sk AND ws_warehouse_sk=w_warehouse_sk AND ws_ship_mode_sk=sm_ship_mode_sk AND ws_web_site_sk=web_site_sk GROUP BY w_substr, sm_type, web_name ORDER BY 1,2,3 LIMIT 100;
    Description: TPC-DS Q99 - bucket web_sales by ship lag.
    Params:
        d_month_seq_lo (int): lower bound of d_month_seq filter.
        d_month_seq_hi (int): upper bound of d_month_seq filter.
        top_n (int): LIMIT for output rows.
    """
    df_web_sales = tables["web_sales"]
    df_warehouse = tables["warehouse"]
    df_ship_mode = tables["ship_mode"]
    df_web_site = tables["web_site"]
    df_date_dim = tables["date_dim"]

    dd = df_date_dim[
        (df_date_dim["d_month_seq"] >= d_month_seq_lo)
        & (df_date_dim["d_month_seq"] <= d_month_seq_hi)
    ][["d_date_sk"]]

    wh = df_warehouse[["w_warehouse_sk", "w_warehouse_name"]].copy()
    wh["w_substr"] = wh["w_warehouse_name"].str.slice(0, 20)
    wh = wh[["w_warehouse_sk", "w_substr"]]

    sm = df_ship_mode[["sm_ship_mode_sk", "sm_type"]]
    ws = df_web_site[["web_site_sk", "web_name"]]

    ws_cols = df_web_sales[
        [
            "ws_ship_date_sk",
            "ws_warehouse_sk",
            "ws_ship_mode_sk",
            "ws_web_site_sk",
            "ws_sold_date_sk",
        ]
    ]

    j = ws_cols.merge(dd, left_on="ws_ship_date_sk", right_on="d_date_sk")
    j = j.merge(sm, left_on="ws_ship_mode_sk", right_on="sm_ship_mode_sk")
    j = j.merge(wh, left_on="ws_warehouse_sk", right_on="w_warehouse_sk")
    j = j.merge(ws, left_on="ws_web_site_sk", right_on="web_site_sk")

    j_small = j[["w_substr", "sm_type", "web_name", "ws_ship_date_sk", "ws_sold_date_sk"]].copy()

    # Compute diff with NULL awareness
    valid_mask = j_small["ws_sold_date_sk"].notna() & j_small["ws_ship_date_sk"].notna()
    # Fill NULLs with 0 for arithmetic, then carry valid mask
    ship = j_small["ws_ship_date_sk"].fillna(0).astype("int64")
    sold = j_small["ws_sold_date_sk"].fillna(0).astype("int64")
    j_small["diff"] = (ship - sold).astype("int64")
    j_small["valid"] = valid_mask.astype("int8")

    groups_df = j_small[["w_substr", "sm_type", "web_name"]].drop_duplicates().reset_index(drop=True)
    groups_df["__gid"] = cudf.Series(range(len(groups_df)), dtype="int64")

    j_small = j_small.merge(groups_df, on=["w_substr", "sm_type", "web_name"])

    diff_t = torch.as_tensor(j_small["diff"].to_cupy(), dtype=torch.int64)
    valid_t = torch.as_tensor(j_small["valid"].to_cupy(), dtype=torch.bool)
    gid_t = torch.as_tensor(j_small["__gid"].to_cupy(), dtype=torch.int64)
    num_groups = int(len(groups_df))

    o1, o2, o3, o4, o5 = _query_core(diff_t, valid_t, gid_t, num_groups)

    out = cudf.DataFrame(
        {
            "w_substr": groups_df["w_substr"],
            "sm_type": groups_df["sm_type"],
            "web_name": groups_df["web_name"],
            "30 days": cudf.Series(o1),
            "31-60 days": cudf.Series(o2),
            "61-90 days": cudf.Series(o3),
            "91-120 days": cudf.Series(o4),
            ">120 days": cudf.Series(o5),
        }
    )

    out = out.sort_values(
        by=["w_substr", "sm_type", "web_name"], na_position="first"
    ).head(top_n).reset_index(drop=True)

    return out
