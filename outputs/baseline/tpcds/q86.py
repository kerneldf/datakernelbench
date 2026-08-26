```python
import torch
import cudf
import pandas as pd
import numpy as np
from typing import Tuple


def _query_core(ws_net_paid, cat_codes, class_codes):
    n = ws_net_paid.shape[0]
    device = ws_net_paid.device

    if n == 0:
        z32 = torch.zeros(0, dtype=torch.int32, device=device)
        z64 = torch.zeros(0, dtype=torch.int64, device=device)
        zf = torch.zeros(0, dtype=torch.float64, device=device)
        return zf, z32, z32, z32, z64

    cat0 = cat_codes
    cls0 = class_codes
    cat1 = cat_codes
    cls1 = torch.full((n,), -1, dtype=torch.int32, device=device)
    cat2 = torch.full((n,), -1, dtype=torch.int32, device=device)
    cls2 = torch.full((n,), -1, dtype=torch.int32, device=device)

    g0 = torch.zeros(n, dtype=torch.int32, device=device)
    g1 = torch.ones(n, dtype=torch.int32, device=device)
    g2 = torch.full((n,), 2, dtype=torch.int32, device=device)

    cat_all = torch.cat([cat0, cat1, cat2])
    cls_all = torch.cat([cls0, cls1, cls2])
    g_all = torch.cat([g0, g1, g2])
    val_all = torch.cat([ws_net_paid, ws_net_paid, ws_net_paid]).to(torch.float64)

    BASE = 1 << 20
    cat_shift = cat_all.to(torch.int64) + 1
    cls_shift = cls_all.to(torch.int64) + 1
    g_shift = g_all.to(torch.int64)
    key = g_shift * (BASE * BASE) + cat_shift * BASE + cls_shift

    uniq_keys, inverse = torch.unique(key, return_inverse=True)
    num_groups = uniq_keys.shape[0]

    sums = torch.zeros(num_groups, dtype=torch.float64, device=device)
    sums.scatter_add_(0, inverse, val_all)

    g_out = (uniq_keys // (BASE * BASE)).to(torch.int32)
    cat_out = ((uniq_keys // BASE) % BASE).to(torch.int64) - 1
    cls_out = (uniq_keys % BASE).to(torch.int64) - 1
    lochierarchy = g_out.clone()

    partition_cat = torch.where(lochierarchy == 0, cat_out, torch.full_like(cat_out, -1))

    order = torch.arange(num_groups, device=device)
    s1 = torch.argsort(-sums, stable=True)
    o1 = order[s1]; pc1 = partition_cat[s1]; lh1 = lochierarchy[s1]
    s2 = torch.argsort(pc1, stable=True)
    o2 = o1[s2]; pc2 = pc1[s2]; lh2 = lh1[s2]
    s3 = torch.argsort(lh2, stable=True)
    sorted_idx = o2[s3]
    pc_sorted = pc2[s3]
    lh_sorted = lh2[s3]
    sums_sorted = sums[sorted_idx]

    part_change = torch.ones(num_groups, dtype=torch.bool, device=device)
    if num_groups > 1:
        part_change[1:] = (lh_sorted[1:] != lh_sorted[:-1]) | (pc_sorted[1:] != pc_sorted[:-1])

    pos = torch.arange(num_groups, device=device, dtype=torch.int64)
    part_start = torch.cummax(torch.where(part_change, pos, torch.full_like(pos, -1)), dim=0).values
    pos_in_part = pos - part_start

    same_as_prev = torch.zeros(num_groups, dtype=torch.bool, device=device)
    if num_groups > 1:
        same_as_prev[1:] = (~part_change[1:]) & (sums_sorted[1:] == sums_sorted[:-1])

    tentative = pos_in_part + 1
    anchor = torch.where(same_as_prev, torch.zeros_like(tentative), tentative)
    part_id = torch.cumsum(part_change.to(torch.int64), dim=0) - 1
    big = num_groups + 10
    scaled = part_id * big + anchor
    scaled_cum = torch.cummax(scaled, dim=0).values
    ranks_sorted = scaled_cum - part_id * big

    ranks_in_orig = torch.empty(num_groups, dtype=torch.int64, device=device)
    ranks_in_orig[sorted_idx] = ranks_sorted

    return sums, cat_out.to(torch.int32), cls_out.to(torch.int32), lochierarchy, ranks_in_orig


def _series_to_object_pd(series):
    """Convert a cudf Series to a pandas object Series, going through numpy
    to avoid cudf->arrow string conversion which has been hitting CUDA asserts."""
    try:
        return series.to_pandas()
    except Exception:
        pass
    # Fallback: try host-side reconstruction
    try:
        arr = series.to_arrow().to_pylist()
        return pd.Series(arr)
    except Exception:
        return pd.Series([None] * len(series))


def run_query(tables, month_seq_lo=1200, month_seq_hi=1211, top_n=100):
    """
    SQL: TPC-DS Q86 style rollup with rank within parent.
    Description: ROLLUP(i_category, i_class) sum of ws_net_paid joined to filtered date_dim and item, with rank within parent.
    Params: month_seq_lo, month_seq_hi, top_n.
    """
    df_web_sales = tables["web_sales"]
    df_date_dim = tables["date_dim"]
    df_item = tables["item"]

    # Filter and join on GPU using only numeric columns
    dd = df_date_dim[(df_date_dim["d_month_seq"] >= month_seq_lo) & (df_date_dim["d_month_seq"] <= month_seq_hi)][["d_date_sk"]]
    ws = df_web_sales[["ws_sold_date_sk", "ws_item_sk", "ws_net_paid"]].dropna(subset=["ws_sold_date_sk", "ws_item_sk"])
    j1 = ws.merge(dd, left_on="ws_sold_date_sk", right_on="d_date_sk")

    # Encode item categorical columns to int32 codes on the GPU side BEFORE joining,
    # so we never have to ship string columns through cudf->arrow after a merge
    # (which has been triggering CUDA asserts in the validator).
    item_proj = df_item[["i_item_sk", "i_category", "i_class"]].copy()

    # Convert item table strings to pandas first (small table, ~18000 rows -> safe)
    item_pd = item_proj.to_pandas()

    SENTINEL = "__NULL_SENTINEL__"
    cat_pd_item = item_pd["i_category"].where(item_pd["i_category"].notna(), SENTINEL).astype(str)
    cls_pd_item = item_pd["i_class"].where(item_pd["i_class"].notna(), SENTINEL).astype(str)

    cat_categories = sorted(cat_pd_item.unique().tolist())
    cls_categories = sorted(cls_pd_item.unique().tolist())
    cat_to_code = {v: i for i, v in enumerate(cat_categories)}
    cls_to_code = {v: i for i, v in enumerate(cls_categories)}

    item_pd["_cat_code"] = cat_pd_item.map(cat_to_code).astype(np.int32)
    item_pd["_cls_code"] = cls_pd_item.map(cls_to_code).astype(np.int32)

    # Build a cudf side-table with only numeric columns for joining
    item_codes = cudf.DataFrame({
        "i_item_sk": cudf.Series(item_pd["i_item_sk"].to_numpy()),
        "_cat_code": cudf.Series(item_pd["_cat_code"].to_numpy(), dtype="int32"),
        "_cls_code": cudf.Series(item_pd["_cls_code"].to_numpy(), dtype="int32"),
    })

    joined = j1.merge(item_codes, left_on="ws_item_sk", right_on="i_item_sk")

    # Now joined has only numeric columns: extract directly to numpy/cupy
    cat_codes_np = joined["_cat_code"].to_numpy() if hasattr(joined["_cat_code"], "to_numpy") else joined["_cat_code"].to_pandas().to_numpy()
    cls_codes_np = joined["_cls_code"].to_numpy() if hasattr(joined["_cls_code"], "to_numpy") else joined["_cls_code"].to_pandas().to_numpy()
    net_np = joined["ws_net_paid"].to_pandas().fillna(0.0).to_numpy().astype(np.float64)

    cat_codes_np = np.asarray(cat_codes_np, dtype=np.int32)
    cls_codes_np = np.asarray(cls_codes_np, dtype=np.int32)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ws_net_paid_t = torch.as_tensor(net_np, dtype=torch.float64, device=device)
    cat_codes_t = torch.as_tensor(cat_codes_np, dtype=torch.int32, device=device)
    cls_codes_t = torch.as_tensor(cls_codes_np, dtype=torch.int32, device=device)

    sums_t, cat_out_t, cls_out_t, loch_t, rank_t = _query_core(ws_net_paid_t, cat_codes_t, cls_codes_t)

    sums_cpu = sums_t.detach().cpu().numpy()
    cat_out_cpu = cat_out_t.detach().cpu().numpy()
    cls_out_cpu = cls_out_t.detach().cpu().numpy()
    loch_cpu = loch_t.detach().cpu().numpy().astype(np.int32)
    rank_cpu = rank_t.detach().cpu().numpy().astype(np.int64)

    cat_strs = []
    for c in cat_out_cpu:
        ci = int(c)
        if ci < 0:
            cat_strs.append(None)
        else:
            v = cat_categories[ci]
            cat_strs.append(None if v == SENTINEL else v)

    cls_strs = []
    for c in cls_out_cpu:
        ci = int(c)
        if ci < 0:
            cls_strs.append(None)
        else:
            v = cls_categories[ci]
            cls_strs.append(None if v == SENTINEL else v)

    pdf = pd.DataFrame({
        "total_sum": sums_cpu,
        "i_category": cat_strs,
        "i_class": cls_strs,
        "lochierarchy": loch_cpu,
        "rank_within_parent": rank_cpu,
    })

    order_cat = pdf["i_category"].where(pdf["lochierarchy"] == 0, other=None)

    pdf["_neg_loch"] = -pdf["lochierarchy"].astype("int64")
    pdf["_cat_nullflag"] = order_cat.notna().astype("int8")
    pdf["_cat_val"] = order_cat.fillna("")
    pdf["_rank_nullflag"] = pdf["rank_within_parent"].notna().astype("int8")
    pdf["_rank_val"] = pdf["rank_within_parent"].fillna(0).astype("int64")

    pdf_sorted = pdf.sort_values(
        by=["_
