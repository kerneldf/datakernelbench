import torch
import cudf
import numpy as np


def _query_core(
    ss_net_profit: torch.Tensor,
    ss_ext_sales_price: torch.Tensor,
    i_category_codes: torch.Tensor,
    i_class_codes: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    device = ss_net_profit.device
    if i_category_codes.numel() == 0:
        ef = torch.empty(0, dtype=torch.float64, device=device)
        ei = torch.empty(0, dtype=torch.int32, device=device)
        el = torch.empty(0, dtype=torch.int64, device=device)
        return ef, ei, ei, ei, el

    n_cat = int(i_category_codes.max().item()) + 1
    n_cls = int(i_class_codes.max().item()) + 1

    key_l0 = i_category_codes.to(torch.int64) * n_cls + i_class_codes.to(torch.int64)
    uniq_l0, inv_l0 = torch.unique(key_l0, return_inverse=True)
    n_l0 = uniq_l0.numel()
    sn0 = torch.zeros(n_l0, dtype=torch.float64, device=device)
    se0 = torch.zeros(n_l0, dtype=torch.float64, device=device)
    sn0.index_add_(0, inv_l0, ss_net_profit)
    se0.index_add_(0, inv_l0, ss_ext_sales_price)
    cat0 = (uniq_l0 // n_cls).to(torch.int32)
    cls0 = (uniq_l0 % n_cls).to(torch.int32)
    gm0 = sn0 / se0

    uniq_cat, inv_cat = torch.unique(i_category_codes, return_inverse=True)
    n_l1 = uniq_cat.numel()
    sn1 = torch.zeros(n_l1, dtype=torch.float64, device=device)
    se1 = torch.zeros(n_l1, dtype=torch.float64, device=device)
    sn1.index_add_(0, inv_cat, ss_net_profit)
    se1.index_add_(0, inv_cat, ss_ext_sales_price)
    gm1 = sn1 / se1
    cat1 = uniq_cat.to(torch.int32)
    cls1 = torch.full((n_l1,), -1, dtype=torch.int32, device=device)

    gm2 = (ss_net_profit.sum(dtype=torch.float64) / ss_ext_sales_price.sum(dtype=torch.float64)).reshape(1)
    cat2 = torch.tensor([-1], dtype=torch.int32, device=device)
    cls2 = torch.tensor([-1], dtype=torch.int32, device=device)

    gm_all = torch.cat([gm0, gm1, gm2])
    cat_all = torch.cat([cat0, cat1, cat2])
    cls_all = torch.cat([cls0, cls1, cls2])
    t_class = torch.cat([
        torch.zeros(n_l0, dtype=torch.int32, device=device),
        torch.ones(n_l1, dtype=torch.int32, device=device),
        torch.ones(1, dtype=torch.int32, device=device),
    ])
    loch = torch.cat([
        torch.zeros(n_l0, dtype=torch.int32, device=device),
        torch.ones(n_l1, dtype=torch.int32, device=device),
        torch.full((1,), 2, dtype=torch.int32, device=device),
    ])

    part_cat = torch.where(t_class == 0, cat_all, torch.full_like(cat_all, -2))
    part_key = loch.to(torch.int64) * (n_cat + 2) + (part_cat + 2).to(torch.int64)

    N = gm_all.numel()
    o1 = torch.argsort(gm_all, stable=True)
    o2 = torch.argsort(part_key[o1], stable=True)
    fo = o1[o2]
    sp = part_key[fo]
    sg = gm_all[fo]
    pos = torch.arange(N, device=device, dtype=torch.int64)
    pc = torch.ones(N, dtype=torch.bool, device=device)
    if N > 1:
        pc[1:] = sp[1:] != sp[:-1]
    si = torch.cummax(torch.where(pc, pos, torch.full_like(pos, -1)), dim=0).values
    rp = pos - si + 1
    gc = pc.clone()
    if N > 1:
        gc[1:] = pc[1:] | (sg[1:] != sg[:-1])
    gsr = torch.where(gc, rp, torch.zeros_like(rp))
    spi = torch.cumsum(pc.to(torch.int64), dim=0) - 1
    off = spi * (N + 1)
    prop = torch.cummax(gsr + off, dim=0).values
    rs = prop - off
    rwp = torch.empty(N, dtype=torch.int64, device=device)
    rwp[fo] = rs

    return gm_all, cat_all, cls_all, loch, rwp


def run_query(
    tables: dict[str, cudf.DataFrame],
    year_val: int = 2001,
    state_val: str = "TN",
    limit_n: int = 100,
) -> cudf.DataFrame:
    """
    SQL: TPC-DS Q36 - Rollup gross margin by (i_category, i_class) with rank() OVER.
    Description: Computes gross_margin at three rollup levels and ranks within partitions.
    Params: year_val (int), state_val (str), limit_n (int).
    """
    df_ss = tables["store_sales"]
    df_dd = tables["date_dim"]
    df_it = tables["item"]
    df_st = tables["store"]

    dates = df_dd[df_dd["d_year"] == year_val][["d_date_sk"]]
    stores = df_st[df_st["s_state"] == state_val][["s_store_sk"]]

    ss = df_ss[["ss_sold_date_sk", "ss_item_sk", "ss_store_sk", "ss_net_profit", "ss_ext_sales_price"]]
    ss = ss.merge(dates, left_on="ss_sold_date_sk", right_on="d_date_sk")
    ss = ss.merge(stores, left_on="ss_store_sk", right_on="s_store_sk")
    items = df_it[["i_item_sk", "i_category", "i_class"]]
    joined = ss.merge(items, left_on="ss_item_sk", right_on="i_item_sk")

    if len(joined) == 0:
        return cudf.DataFrame({
            "gross_margin": cudf.Series([], dtype="float64"),
            "i_category": cudf.Series([], dtype="object"),
            "i_class": cudf.Series([], dtype="object"),
            "lochierarchy": cudf.Series([], dtype="int32"),
            "rank_within_parent": cudf.Series([], dtype="int64"),
        })

    cat_c = joined["i_category"].astype("category")
    cls_c = joined["i_class"].astype("category")
    cat_codes = cat_c.cat.codes.astype("int32")
    cls_codes = cls_c.cat.codes.astype("int32")
    cat_cats = cat_c.cat.categories.to_pandas().tolist()
    cls_cats = cls_c.cat.categories.to_pandas().tolist()

    snp_t = torch.as_tensor(joined["ss_net_profit"].to_cupy(), dtype=torch.float64)
    sep_t = torch.as_tensor(joined["ss_ext_sales_price"].to_cupy(), dtype=torch.float64)
    cat_t = torch.as_tensor(cat_codes.to_cupy(), dtype=torch.int32)
    cls_t = torch.as_tensor(cls_codes.to_cupy(), dtype=torch.int32)

    gm, ca, cl, lo, rk = _query_core(snp_t, sep_t, cat_t, cls_t)

    gm_h = gm.detach().cpu().numpy()
    ca_h = ca.detach().cpu().numpy()
    cl_h = cl.detach().cpu().numpy()
    lo_h = lo.detach().cpu().numpy().astype("int64")
    rk_h = rk.detach().cpu().numpy().astype("int64")
    n = len(gm_h)
    nc = len(cat_cats)
    nl = len(cls_cats)

    cat_s = [None if (int(c) < 0 or int(c) >= nc) else cat_cats[int(c)] for c in ca_h]
    cls_s = [None if (int(c) < 0 or int(c) >= nl) else cls_cats[int(c)] for c in cl_h]

    case_cat = [cat_s[i] if lo_h[i] == 0 else None for i in range(n)]
    cinn = np.array([0 if v is None else 1 for v in case_cat], dtype="int64")
    cval = np.array(["" if v is None else str(v) for v in case_cat], dtype="object")
    nlo = (-lo_h).astype("int64")

    order = np.lexsort((rk_h, cval, cinn, nlo))[: int(limit_n)]

    out_cat = [cat_s[i] for i in order]
    out_cls = [cls_s[i] for i in order]

    return cudf.DataFrame({
        "gross_margin": cudf.Series(gm_h[order], dtype="float64"),
        "i_category": cudf.Series(out_cat, dtype="object"),
        "i_class": cudf.Series(out_cls, dtype="object"),
        "lochierarchy": cudf.Series(lo_h[order].astype("int32"), dtype="int32"),
        "rank_within_parent": cudf.Series(rk_h[order], dtype="int64"),
    })
