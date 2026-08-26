import torch
import cudf


def _query_core(
    ss_last: torch.Tensor,
    ss_first: torch.Tensor,
    ss_date: torch.Tensor,
    cs_last: torch.Tensor,
    cs_first: torch.Tensor,
    cs_date: torch.Tensor,
    ws_last: torch.Tensor,
    ws_first: torch.Tensor,
    ws_date: torch.Tensor,
) -> torch.Tensor:
    def stack_keys(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        if a.numel() == 0:
            return torch.empty((0, 3), dtype=torch.int64, device=a.device)
        return torch.stack([a, b, c], dim=1)

    ss_keys = stack_keys(ss_last, ss_first, ss_date)
    cs_keys = stack_keys(cs_last, cs_first, cs_date)
    ws_keys = stack_keys(ws_last, ws_first, ws_date)

    def unique_rows(x: torch.Tensor) -> torch.Tensor:
        if x.shape[0] == 0:
            return x
        return torch.unique(x, dim=0)

    ss_unique = unique_rows(ss_keys)
    cs_unique = unique_rows(cs_keys)
    ws_unique = unique_rows(ws_keys)

    def except_op(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        if a.shape[0] == 0:
            return a
        if b.shape[0] == 0:
            return a
        combined = torch.cat([a, b], dim=0)
        uniq, inverse = torch.unique(combined, dim=0, return_inverse=True)
        a_inv = inverse[: a.shape[0]]
        b_inv = inverse[a.shape[0] :]
        a_mask = torch.zeros(uniq.shape[0], dtype=torch.bool, device=a.device)
        a_mask[a_inv] = True
        b_mask = torch.zeros(uniq.shape[0], dtype=torch.bool, device=a.device)
        b_mask[b_inv] = True
        keep = a_mask & (~b_mask)
        return uniq[keep]

    after_cs = except_op(ss_unique, cs_unique)
    after_ws = except_op(after_cs, ws_unique)

    return torch.tensor(after_ws.shape[0], dtype=torch.int64)


def run_query(
    tables: dict[str, cudf.DataFrame],
    month_seq_lo: int = 1200,
    month_seq_hi: int = 1211,
) -> cudf.DataFrame:
    """
    SQL: SELECT count(*) FROM ((SELECT DISTINCT c_last_name, c_first_name, d_date FROM store_sales, date_dim, customer WHERE ss_sold_date_sk = d_date_sk AND ss_customer_sk = c_customer_sk AND d_month_seq BETWEEN 1200 AND 1211) EXCEPT (SELECT DISTINCT c_last_name, c_first_name, d_date FROM catalog_sales, date_dim, customer WHERE cs_sold_date_sk = d_date_sk AND cs_bill_customer_sk = c_customer_sk AND d_month_seq BETWEEN 1200 AND 1211) EXCEPT (SELECT DISTINCT c_last_name, c_first_name, d_date FROM web_sales, date_dim, customer WHERE ws_sold_date_sk = d_date_sk AND ws_bill_customer_sk = c_customer_sk AND d_month_seq BETWEEN 1200 AND 1211)) cool_cust;
    Description: Counts triples (c_last_name, c_first_name, d_date) that appear in store_sales-derived set after removing those in catalog_sales- and web_sales-derived sets within the d_month_seq window.
    Params:
        month_seq_lo (int): inclusive lower bound on d_month_seq.
        month_seq_hi (int): inclusive upper bound on d_month_seq.
    """
    df_store_sales = tables["store_sales"]
    df_catalog_sales = tables["catalog_sales"]
    df_web_sales = tables["web_sales"]
    df_date_dim = tables["date_dim"]
    df_customer = tables["customer"]

    # Filter date_dim
    dd = df_date_dim[["d_date_sk", "d_date", "d_month_seq"]].dropna(
        subset=["d_date_sk", "d_date", "d_month_seq"]
    )
    dd = dd[(dd["d_month_seq"] >= month_seq_lo) & (dd["d_month_seq"] <= month_seq_hi)]
    dd_num = cudf.DataFrame(
        {
            "d_date_sk": dd["d_date_sk"].astype("int64").reset_index(drop=True),
            "d_date_days": (
                (dd["d_date"].astype("int64") // 86400).astype("int64")
            ).reset_index(drop=True),
        }
    )

    # Pre-hash customer name strings to numeric int64
    cust = df_customer[["c_customer_sk", "c_last_name", "c_first_name"]]
    cust = cust[cust["c_customer_sk"].notnull()]
    last_h = cust["c_last_name"].fillna("").hash_values().astype("int64").reset_index(drop=True)
    first_h = cust["c_first_name"].fillna("").hash_values().astype("int64").reset_index(drop=True)
    cust_num = cudf.DataFrame(
        {
            "c_customer_sk": cust["c_customer_sk"].astype("int64").reset_index(drop=True),
            "c_last_h": last_h,
            "c_first_h": first_h,
        }
    )

    def build_branch_tensors(
        df_sales: cudf.DataFrame, sold_col: str, cust_col: str
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s = df_sales[[sold_col, cust_col]].dropna()
        s = cudf.DataFrame(
            {
                sold_col: s[sold_col].astype("int64").reset_index(drop=True),
                cust_col: s[cust_col].astype("int64").reset_index(drop=True),
            }
        )
        j1 = s.merge(dd_num, left_on=sold_col, right_on="d_date_sk")
        j2 = j1.merge(cust_num, left_on=cust_col, right_on="c_customer_sk")
        if len(j2) == 0:
            empty = torch.empty(0, dtype=torch.int64)
            return empty, empty, empty
        last_t = torch.as_tensor(j2["c_last_h"].astype("int64").to_cupy(), dtype=torch.int64)
        first_t = torch.as_tensor(j2["c_first_h"].astype("int64").to_cupy(), dtype=torch.int64)
        date_t = torch.as_tensor(j2["d_date_days"].astype("int64").to_cupy(), dtype=torch.int64)
        return last_t, first_t, date_t

    ss_l, ss_f, ss_d = build_branch_tensors(
        df_store_sales[["ss_sold_date_sk", "ss_customer_sk"]],
        "ss_sold_date_sk",
        "ss_customer_sk",
    )
    cs_l, cs_f, cs_d = build_branch_tensors(
        df_catalog_sales[["cs_sold_date_sk", "cs_bill_customer_sk"]],
        "cs_sold_date_sk",
        "cs_bill_customer_sk",
    )
    ws_l, ws_f, ws_d = build_branch_tensors(
        df_web_sales[["ws_sold_date_sk", "ws_bill_customer_sk"]],
        "ws_sold_date_sk",
        "ws_bill_customer_sk",
    )

    cnt = _query_core(ss_l, ss_f, ss_d, cs_l, cs_f, cs_d, ws_l, ws_f, ws_d)

    return cudf.DataFrame({"count_star()": cudf.Series([int(cnt.item())], dtype="int64")})
