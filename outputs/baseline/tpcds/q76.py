```python
import torch
import cudf
import numpy as np
from typing import Tuple


def _query_core(
    channel_id: torch.Tensor,
    d_year: torch.Tensor,
    d_qoy: torch.Tensor,
    i_category_id: torch.Tensor,
    ext_sales_price: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if d_year.numel() == 0:
        e_i32 = torch.empty(0, dtype=torch.int32, device=d_year.device)
        e_i64 = torch.empty(0, dtype=torch.int64, device=d_year.device)
        e_f64 = torch.empty(0, dtype=torch.float64, device=d_year.device)
        return e_i32, e_i32, e_i32, e_i32, e_i64, e_f64
    year_min = d_year.min()
    year_off = (d_year - year_min).to(torch.int64)
    qoy = d_qoy.to(torch.int64)
    cat = i_category_id.to(torch.int64)
    ch = channel_id.to(torch.int64)
    n_year = int(year_off.max().item()) + 1
    n_qoy = 8
    n_cat = int(cat.max().item()) + 1
    if n_cat <= 0:
        n_cat = 1
    key = ((ch * n_year + year_off) * n_qoy + qoy) * n_cat + cat
    unique_keys, inverse = torch.unique(key, return_inverse=True)
    n_groups = unique_keys.numel()
    counts = torch.zeros(n_groups, dtype=torch.int64, device=key.device)
    counts.scatter_add_(0, inverse, torch.ones_like(inverse, dtype=torch.int64))
    sums = torch.zeros(n_groups, dtype=torch.float64, device=key.device)
    sums.scatter_add_(0, inverse, ext_sales_price.to(torch.float64))
    out_cat = (unique_keys % n_cat).to(torch.int32)
    tmp = unique_keys // n_cat
    out_qoy = (tmp % n_qoy).to(torch.int32)
    tmp = tmp // n_qoy
    out_year_off = (tmp % n_year).to(torch.int64)
    out_year = (out_year_off + year_min.to(torch.int64)).to(torch.int32)
    out_ch = (tmp // n_year).to(torch.int32)
    sort_key = ((out_ch.to(torch.int64) * n_year + out_year_off) * n_qoy + out_qoy.to(torch.int64)) * n_cat + out_cat.to(torch.int64)
    order = torch.argsort(sort_key)
    out_ch = out_ch[order]
    out_year = out_year[order]
    out_qoy = out_qoy[order]
    out_cat = out_cat[order]
    counts = counts[order]
    sums = sums[order]
    k = min(100, out_ch.numel())
    return out_ch[:k], out_year[:k], out_qoy[:k], out_cat[:k], counts[:k], sums[:k]


def _to_host_list(obj) -> list:
    try:
        if isinstance(obj, (cudf.Series, cudf.Index)):
            return list(obj.to_pandas())
    except Exception:
        pass
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    try:
        import cupy as cp
        if isinstance(obj, cp.ndarray):
            return obj.get().tolist()
    except Exception:
        pass
    if hasattr(obj, "to_pandas"):
        try:
            return list(obj.to_pandas())
        except Exception:
            pass
    if hasattr(obj, "get"):
        try:
            return list(obj.get())
        except Exception:
            pass
    try:
        return list(np.asarray(obj))
    except Exception:
        return list(obj)


def run_query(tables: dict[str, cudf.DataFrame]) -> cudf.DataFrame:
    """
    SQL: TPC-DS Q76. SELECT channel, col_name, d_year, d_qoy, i_category, COUNT(*), SUM(ext_sales_price) over UNION ALL of three channels filtered by NULL key cols.
    Description: Counts/sums sales filtered by NULL key columns across three channels.
    Params: (none)
    """
    df_store_sales = tables["store_sales"]
    df_web_sales = tables["web_sales"]
    df_catalog_sales = tables["catalog_sales"]
    df_item = tables["item"]
    df_date_dim = tables["date_dim"]
    date_cols = df_date_dim[["d_date_sk", "d_year", "d_qoy"]]
    item_cols = df_item[["i_item_sk", "i_category"]]

    ss = df_store_sales[df_store_sales["ss_store_sk"].isnull()][["ss_sold_date_sk", "ss_item_sk", "ss_ext_sales_price"]]
    ss_j = ss.merge(date_cols, left_on="ss_sold_date_sk", right_on="d_date_sk").merge(item_cols, left_on="ss_item_sk", right_on="i_item_sk")
    ss_out = cudf.DataFrame({
        "channel_id": cudf.Series([1] * len(ss_j), dtype="int32"),
        "d_year": ss_j["d_year"].reset_index(drop=True),
        "d_qoy": ss_j["d_qoy"].reset_index(drop=True),
        "i_category": ss_j["i_category"].reset_index(drop=True),
        "ext_sales_price": ss_j["ss_ext_sales_price"].reset_index(drop=True),
    })

    ws = df_web_sales[df_web_sales["ws_ship_customer_sk"].isnull()][["ws_sold_date_sk", "ws_item_sk", "ws_ext_sales_price"]]
    ws_j = ws.merge(date_cols, left_on="ws_sold_date_sk", right_on="d_date_sk").merge(item_cols, left_on="ws_item_sk", right_on="i_item_sk")
    ws_out = cudf.DataFrame({
        "channel_id": cudf.Series([2] * len(ws_j), dtype="int32"),
        "d_year": ws_j["d_year"].reset_index(drop=True),
        "d_qoy": ws_j["d_qoy"].reset_index(drop=True),
        "i_category": ws_j["i_category"].reset_index(drop=True),
        "ext_sales_price": ws_j["ws_ext_sales_price"].reset_index(drop=True),
    })

    cs = df_catalog_sales[df_catalog_sales["cs_ship_addr_sk"].isnull()][["cs_sold_date_sk", "cs_item_sk", "cs_ext_sales_price"]]
    cs_j = cs.merge(date_cols, left_on="cs_sold_date_sk", right_on="d_date_sk").merge(item_cols, left_on="cs_item_sk", right_on="i_item_sk")
    cs_out = cudf.DataFrame({
        "channel_id": cudf.Series([0] * len(cs_j), dtype="int32"),
        "d_year": cs_j["d_year"].reset_index(drop=True),
        "d_qoy": cs_j["d_qoy"].reset_index(drop=True),
        "i_category": cs_j["i_category"].reset_index(drop=True),
        "ext_sales_price": cs_j["cs_ext_sales_price"].reset_index(drop=True),
    })

    unioned = cudf.concat([ss_out, ws_out, cs_out], ignore_index=True)
    cat_codes_series, cat_uniques = unioned["i_category"].factorize()
    uniques_list = _to_host_list(cat_uniques)

    def _is_null(v):
        if v is None:
            return True
        if isinstance(v, float):
            try:
                return bool(np.isnan(v))
            except Exception:
                return False
        try:
            import pandas as _pd
            if v is _pd.NA:
                return True
        except Exception:
            pass
        return False

    indexed = list(enumerate(uniques_list))
    sorted_indexed = sorted(indexed, key=lambda iv: (_is_null(iv[1]), "" if _is_null(iv[1]) else str(iv[1])))
    sorted_categories = [None if _is_null(v) else str(v) for _, v in sorted_indexed]
    n_uniq = len(uniques_list)
    remap = np.zeros(max(n_uniq, 1), dtype=np.int32)
    for new_id, (orig_id, _) in enumerate(sorted_indexed):
        remap[orig_id] = new_id

    if hasattr(cat_codes_series, "to_pandas"):
        cat_codes_host = np.asarray(cat_codes_series.to_pandas().to_numpy(), dtype=np.int64)
    else:
        cat_codes_host = np.asarray(_to_host_list(cat_codes_series), dtype=np.int64)

    safe_idx = np.where(cat_codes_host >= 0, cat_codes_host, 0)
    mapped = remap[safe_idx]
    new_codes_host = np.where(cat_codes_host >= 0, mapped, -1).astype(np.int32)
    unioned["i_category_id"] = cudf.Series(new_codes_host)

    channel_id_t = torch.as_tensor(unioned["channel_id"].astype("int32").to_cupy(), dtype=torch.int32)
    d_year_t = torch.as_tensor(unioned["d_year"].astype("int32").to_cupy(), dtype=torch.int32)
    d_qoy_t = torch.as_tensor(unioned["d_qoy"].astype("int32").to_cupy(), dtype=torch.int32)
    i_cat_t = torch.as_tensor(unioned["i_category_id"].astype("int32").to_cupy(), dtype=torch.int32)
    price_t = torch.as_tensor(unioned["ext_sales_price"].astype("float64").to_cupy(), dtype=torch.float64)

    out_ch, out_year, out_qoy, out_cat, counts, sums = _query_core(channel_id_t, d_year_t, d_qoy_t, i_cat_t, price_t)

    channel_names = ["catalog", "store", "web"]
    col_name_map = {"catalog": "cs_ship_addr_sk", "store": "ss_store_sk", "web": "ws_ship_customer_sk"}
    out_ch_cpu = out_ch.cpu().numpy().tolist()
    out_cat_cpu = out_cat.cpu().numpy().tolist()
    channel_strs = [channel_names[c] for c in out_ch_cpu]
    col_name_strs = [col_name_map[c] for c in channel_strs]
    i_category_strs = [sorted_categories[c] if 0 <= c < len(sorted_categories) else None for c in out_cat_cpu]

    out_year_np = out_year.cpu().numpy()
    out_qoy_np = out_qoy.cpu().numpy()
    counts_np = counts.cpu().numpy()
    sums_np = sums.cpu().numpy()

    result = cudf.DataFrame({
        "channel": cudf.Series(channel_strs, dtype="object"),
        "col_name": cudf.Series(col_name_strs, dtype="object"),
        "d_year": cudf.Series(out_year_np).astype("int64"),
        "d_qoy": cudf.Series(out_qoy_np).astype("int64"),
        "i_category": cudf.Series(i_category_strs, dtype="object"),
        "sales_cnt": cudf.
