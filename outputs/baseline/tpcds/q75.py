import torch
import cudf


def _query_core(curr_brand: torch.Tensor, curr_class: torch.Tensor, curr_category: torch.Tensor, curr_manufact: torch.Tensor, curr_cnt: torch.Tensor, curr_amt: torch.Tensor, prev_cnt: torch.Tensor, prev_amt: torch.Tensor, ratio_limit: float, top_n: int) -> tuple[torch.Tensor, ...]:
    safe = prev_cnt != 0
    pc = prev_cnt.to(torch.float64)
    cc = curr_cnt.to(torch.float64)
    pc_safe = torch.where(safe, pc, torch.ones_like(pc))
    ratio = torch.where(safe, cc / pc_safe, torch.full_like(cc, float("inf")))
    mask = safe & (ratio < ratio_limit)
    cb = curr_brand[mask]
    ccl = curr_class[mask]
    ccat = curr_category[mask]
    cm = curr_manufact[mask]
    ccnt = curr_cnt[mask]
    camt = curr_amt[mask]
    pcnt = prev_cnt[mask]
    pamt = prev_amt[mask]
    sales_cnt_diff = ccnt - pcnt
    sales_amt_diff = camt - pamt
    n = sales_cnt_diff.numel()
    k = min(top_n, n)
    idx2 = torch.argsort(sales_amt_diff, stable=True)
    s_cnt_sorted = sales_cnt_diff[idx2]
    idx1 = torch.argsort(s_cnt_sorted, stable=True)
    perm = idx2[idx1][:k]
    return (cb[perm], ccl[perm], ccat[perm], cm[perm], pcnt[perm], ccnt[perm], sales_cnt_diff[perm], sales_amt_diff[perm])


def _build_all_sales(df_sales: cudf.DataFrame, df_returns: cudf.DataFrame, df_item_books: cudf.DataFrame, df_date: cudf.DataFrame, sales_item_key: str, sales_date_key: str, sales_order_key: str, sales_qty_col: str, sales_amt_col: str, ret_order_key: str, ret_item_key: str, ret_qty_col: str, ret_amt_col: str) -> cudf.DataFrame:
    s = df_sales.merge(df_item_books, left_on=sales_item_key, right_on="i_item_sk")
    s = s.merge(df_date, left_on=sales_date_key, right_on="d_date_sk")
    r = df_returns.rename(columns={ret_order_key: "_ret_order", ret_item_key: "_ret_item", ret_qty_col: "_ret_qty", ret_amt_col: "_ret_amt"})
    s = s.merge(r, left_on=[sales_order_key, sales_item_key], right_on=["_ret_order", "_ret_item"], how="left")
    ret_qty = s["_ret_qty"].fillna(0).astype("int64")
    ret_amt = s["_ret_amt"].fillna(0.0).astype("float64")
    sales_cnt = s[sales_qty_col].astype("int64") - ret_qty
    sales_amt = s[sales_amt_col].astype("float64") - ret_amt
    return cudf.DataFrame({
        "d_year": s["d_year"].astype("int64"),
        "i_brand_id": s["i_brand_id"].astype("int64"),
        "i_class_id": s["i_class_id"].astype("int64"),
        "i_category_id": s["i_category_id"].astype("int64"),
        "i_manufact_id": s["i_manufact_id"].astype("int64"),
        "sales_cnt": sales_cnt,
        "sales_amt": sales_amt,
    })


def run_query(tables: dict[str, cudf.DataFrame], category_val: str = "Books", curr_year: int = 2002, prev_year: int = 2001, ratio_limit: float = 0.9, top_n: int = 100) -> cudf.DataFrame:
    """
    SQL: TPC-DS Q75 - YoY Books sales analysis across catalog/store/web channels.
    Description: Builds three (sales LEFT JOIN returns) branches restricted to Books and the two
                 relevant years, UNIONs them, groups by (d_year, brand, class, category, manufact)
                 summing cnt/amt, then self-joins curr/prev year and filters where curr/prev<0.9.
    Params:
        category_val (str): item category filter.
        curr_year (int): current year.
        prev_year (int): previous year.
        ratio_limit (float): ratio cutoff curr/prev.
        top_n (int): number of rows to return.
    """
    df_item = tables["item"]
    df_date = tables["date_dim"]
    df_cs = tables["catalog_sales"]
    df_cr = tables["catalog_returns"]
    df_ss = tables["store_sales"]
    df_sr = tables["store_returns"]
    df_ws = tables["web_sales"]
    df_wr = tables["web_returns"]

    item_books = df_item[df_item["i_category"] == category_val][["i_item_sk", "i_brand_id", "i_class_id", "i_category_id", "i_manufact_id"]]
    date_filt = df_date[(df_date["d_year"] == curr_year) | (df_date["d_year"] == prev_year)][["d_date_sk", "d_year"]]

    cat_part = _build_all_sales(
        df_cs[["cs_item_sk", "cs_sold_date_sk", "cs_order_number", "cs_quantity", "cs_ext_sales_price"]],
        df_cr[["cr_order_number", "cr_item_sk", "cr_return_quantity", "cr_return_amount"]],
        item_books, date_filt,
        "cs_item_sk", "cs_sold_date_sk", "cs_order_number", "cs_quantity", "cs_ext_sales_price",
        "cr_order_number", "cr_item_sk", "cr_return_quantity", "cr_return_amount",
    )
    store_part = _build_all_sales(
        df_ss[["ss_item_sk", "ss_sold_date_sk", "ss_ticket_number", "ss_quantity", "ss_ext_sales_price"]],
        df_sr[["sr_ticket_number", "sr_item_sk", "sr_return_quantity", "sr_return_amt"]],
        item_books, date_filt,
        "ss_item_sk", "ss_sold_date_sk", "ss_ticket_number", "ss_quantity", "ss_ext_sales_price",
        "sr_ticket_number", "sr_item_sk", "sr_return_quantity", "sr_return_amt",
    )
    web_part = _build_all_sales(
        df_ws[["ws_item_sk", "ws_sold_date_sk", "ws_order_number", "ws_quantity", "ws_ext_sales_price"]],
        df_wr[["wr_order_number", "wr_item_sk", "wr_return_quantity", "wr_return_amt"]],
        item_books, date_filt,
        "ws_item_sk", "ws_sold_date_sk", "ws_order_number", "ws_quantity", "ws_ext_sales_price",
        "wr_order_number", "wr_item_sk", "wr_return_quantity", "wr_return_amt",
    )

    all_union = cudf.concat([cat_part, store_part, web_part], ignore_index=True)
    all_union = all_union.drop_duplicates(subset=["d_year", "i_brand_id", "i_class_id", "i_category_id", "i_manufact_id", "sales_cnt", "sales_amt"])

    grouped = all_union.groupby(["d_year", "i_brand_id", "i_class_id", "i_category_id", "i_manufact_id"], as_index=False).agg({"sales_cnt": "sum", "sales_amt": "sum"})

    curr = grouped[grouped["d_year"] == curr_year].rename(columns={"sales_cnt": "curr_sales_cnt", "sales_amt": "curr_sales_amt"}).drop(columns=["d_year"])
    prev = grouped[grouped["d_year"] == prev_year].rename(columns={"sales_cnt": "prev_sales_cnt", "sales_amt": "prev_sales_amt"}).drop(columns=["d_year"])

    joined = curr.merge(prev, on=["i_brand_id", "i_class_id", "i_category_id", "i_manufact_id"], how="inner")

    if len(joined) == 0:
        return cudf.DataFrame({
            "prev_year": cudf.Series([], dtype="int64"),
            "year_": cudf.Series([], dtype="int64"),
            "i_brand_id": cudf.Series([], dtype="int64"),
            "i_class_id": cudf.Series([], dtype="int64"),
            "i_category_id": cudf.Series([], dtype="int64"),
            "i_manufact_id": cudf.Series([], dtype="int64"),
            "prev_yr_cnt": cudf.Series([], dtype="int64"),
            "curr_yr_cnt": cudf.Series([], dtype="int64"),
            "sales_cnt_diff": cudf.Series([], dtype="int64"),
            "sales_amt_diff": cudf.Series([], dtype="float64"),
        })

    curr_brand_t = torch.as_tensor(joined["i_brand_id"].astype("int64").to_cupy())
    curr_class_t = torch.as_tensor(joined["i_class_id"].astype("int64").to_cupy())
    curr_category_t = torch.as_tensor(joined["i_category_id"].astype("int64").to_cupy())
    curr_manufact_t = torch.as_tensor(joined["i_manufact_id"].astype("int64").to_cupy())
    curr_cnt_t = torch.as_tensor(joined["curr_sales_cnt"].astype("int64").to_cupy())
    curr_amt_t = torch.as_tensor(joined["curr_sales_amt"].astype("float64").to_cupy())
    prev_cnt_t = torch.as_tensor(joined["prev_sales_cnt"].astype("int64").to_cupy())
    prev_amt_t = torch.as_tensor(joined["prev_sales_amt"].astype("float64").to_cupy())

    brand_t, class_t, category_t, manufact_t, prev_cnt_o, curr_cnt_o, sales_cnt_diff_t, sales_amt_diff_t = _query_core(
        curr_brand_t, curr_class_t, curr_category_t, curr_manufact_t,
        curr_cnt_t, curr_amt_t, prev_cnt_t, prev_amt_t,
        ratio_limit, top_n,
    )

    k = brand_t.numel()
    prev_year_col = cudf.Series([prev_year] * k, dtype="int64")
    curr_year_col = cudf.Series([curr_year] * k, dtype="int64")

    return cudf.DataFrame({
        "prev_year": prev_year_col,
        "year_": curr_year_col,
        "i_brand_id": brand_t,
        "i_class_id": class_t,
        "i_category_id": category_t,
        "i_manufact_id": manufact_t,
        "prev_yr_cnt": prev_cnt_o,
        "curr_yr_cnt": curr_cnt_o,
        "sales_cnt_diff": sales_cnt_diff_t,
        "sales_amt_diff": sales_amt_diff_t,
    })
