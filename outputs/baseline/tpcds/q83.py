import torch
import cudf
import pandas as pd
import numpy as np


def _query_core(
    sr_qty: torch.Tensor,
    cr_qty: torch.Tensor,
    wr_qty: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    sr_f = sr_qty.to(torch.float64)
    cr_f = cr_qty.to(torch.float64)
    wr_f = wr_qty.to(torch.float64)
    total = sr_f + cr_f + wr_f
    sr_dev = sr_f / total / 3.0 * 100.0
    cr_dev = cr_f / total / 3.0 * 100.0
    wr_dev = wr_f / total / 3.0 * 100.0
    average = total / 3.0
    return sr_dev, cr_dev, wr_dev, average


def run_query(
    tables: dict[str, cudf.DataFrame],
    date1: str = "2000-06-30",
    date2: str = "2000-09-27",
    date3: str = "2000-11-17",
    top_n: int = 100,
) -> cudf.DataFrame:
    """
    SQL: TPC-DS Q83 — Compares store/catalog/web returns on dates that share a week_seq with given dates.
    Description: Builds three CTEs (sr_items, cr_items, wr_items) by joining returns with item and a
                 date_dim subset whose d_week_seq matches the week_seq of the three given dates.
                 Then inner-joins them on item_id and computes deviation percentages.
    Params:
        date1, date2, date3 (str): the three reference dates.
        top_n (int): LIMIT.
    """
    # Convert all input cuDF tables to pandas up-front and do all work on host.
    # This avoids any GPU-side string/arrow interop issues.
    sr_pdf = tables["store_returns"][["sr_item_sk", "sr_returned_date_sk", "sr_return_quantity"]].to_pandas()
    cr_pdf = tables["catalog_returns"][["cr_item_sk", "cr_returned_date_sk", "cr_return_quantity"]].to_pandas()
    wr_pdf = tables["web_returns"][["wr_item_sk", "wr_returned_date_sk", "wr_return_quantity"]].to_pandas()
    item_pdf = tables["item"][["i_item_sk", "i_item_id"]].to_pandas()
    dd_pdf = tables["date_dim"][["d_date_sk", "d_date", "d_week_seq"]].to_pandas()

    d1 = pd.to_datetime(date1)
    d2 = pd.to_datetime(date2)
    d3 = pd.to_datetime(date3)

    dd = dd_pdf.dropna(subset=["d_date", "d_week_seq"])
    dd["d_date"] = pd.to_datetime(dd["d_date"])
    seed_mask = (dd["d_date"] == d1) | (dd["d_date"] == d2) | (dd["d_date"] == d3)
    seed_weeks = dd.loc[seed_mask, "d_week_seq"].unique()

    week_dsk = dd.loc[dd["d_week_seq"].isin(seed_weeks), "d_date_sk"].astype(np.int64).unique()
    week_dsk_set = set(week_dsk.tolist())

    item_pdf = item_pdf.dropna(subset=["i_item_id", "i_item_sk"]).copy()
    item_pdf["i_item_sk"] = item_pdf["i_item_sk"].astype(np.int64)

    def build_cte(df: pd.DataFrame, item_sk_col: str, dsk_col: str, qty_col: str, out_qty: str) -> pd.DataFrame:
        d = df.dropna(subset=[item_sk_col, dsk_col, qty_col]).copy()
        d[item_sk_col] = d[item_sk_col].astype(np.int64)
        d[dsk_col] = d[dsk_col].astype(np.int64)
        d = d[d[dsk_col].isin(week_dsk_set)]
        d = d.merge(item_pdf, left_on=item_sk_col, right_on="i_item_sk", how="inner")
        g = d.groupby("i_item_id", as_index=False)[qty_col].sum()
        g = g.rename(columns={qty_col: out_qty})
        g[out_qty] = g[out_qty].astype(np.int64)
        return g

    sr_grp = build_cte(sr_pdf, "sr_item_sk", "sr_returned_date_sk", "sr_return_quantity", "sr_item_qty")
    cr_grp = build_cte(cr_pdf, "cr_item_sk", "cr_returned_date_sk", "cr_return_quantity", "cr_item_qty")
    wr_grp = build_cte(wr_pdf, "wr_item_sk", "wr_returned_date_sk", "wr_return_quantity", "wr_item_qty")

    joined = sr_grp.merge(cr_grp, on="i_item_id", how="inner").merge(wr_grp, on="i_item_id", how="inner")
    joined = joined.sort_values(by=["i_item_id", "sr_item_qty"], kind="mergesort").reset_index(drop=True)
    joined = joined.head(top_n).reset_index(drop=True)

    n = len(joined)
    if n == 0:
        out_pdf = pd.DataFrame({
            "item_id": pd.Series([], dtype=object),
            "sr_item_qty": pd.Series([], dtype="int64"),
            "sr_dev": pd.Series([], dtype="float64"),
            "cr_item_qty": pd.Series([], dtype="int64"),
            "cr_dev": pd.Series([], dtype="float64"),
            "wr_item_qty": pd.Series([], dtype="int64"),
            "wr_dev": pd.Series([], dtype="float64"),
            "average": pd.Series([], dtype="float64"),
        })
        return cudf.DataFrame.from_pandas(out_pdf)

    sr_qty_np = joined["sr_item_qty"].to_numpy().astype(np.int64)
    cr_qty_np = joined["cr_item_qty"].to_numpy().astype(np.int64)
    wr_qty_np = joined["wr_item_qty"].to_numpy().astype(np.int64)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sr_qty_t = torch.as_tensor(sr_qty_np, dtype=torch.int64, device=device)
    cr_qty_t = torch.as_tensor(cr_qty_np, dtype=torch.int64, device=device)
    wr_qty_t = torch.as_tensor(wr_qty_np, dtype=torch.int64, device=device)

    sr_dev_t, cr_dev_t, wr_dev_t, avg_t = _query_core(sr_qty_t, cr_qty_t, wr_qty_t)

    out_pdf = pd.DataFrame({
        "item_id": joined["i_item_id"].astype(str).reset_index(drop=True),
        "sr_item_qty": sr_qty_np,
        "sr_dev": sr_dev_t.detach().cpu().numpy(),
        "cr_item_qty": cr_qty_np,
        "cr_dev": cr_dev_t.detach().cpu().numpy(),
        "wr_item_qty": wr_qty_np,
        "wr_dev": wr_dev_t.detach().cpu().numpy(),
        "average": avg_t.detach().cpu().numpy(),
    })

    return cudf.DataFrame.from_pandas(out_pdf)
