import torch
import cudf
from typing import Tuple


def _query_core(
    item_c: torch.Tensor, country_c: torch.Tensor, state_c: torch.Tensor, county_c: torch.Tensor,
    q: torch.Tensor, lp: torch.Tensor, ca: torch.Tensor, sp: torch.Tensor, npf: torch.Tensor,
    by: torch.Tensor, dc: torch.Tensor,
    by_v: torch.Tensor, dc_v: torch.Tensor,
    limit_n: int,
) -> Tuple[torch.Tensor, ...]:
    n = item_c.shape[0]
    dev = item_c.device
    NL = torch.full((n,), -1, dtype=torch.int64, device=dev)
    li = [item_c, item_c, item_c, item_c, NL]
    lo = [country_c, country_c, country_c, NL, NL]
    ls = [state_c, state_c, NL, NL, NL]
    lc = [county_c, NL, NL, NL, NL]
    ai = torch.cat(li); ao = torch.cat(lo); as_ = torch.cat(ls); ac = torch.cat(lc)
    Q = q.repeat(5); LP = lp.repeat(5); CA = ca.repeat(5); SP = sp.repeat(5)
    NPF = npf.repeat(5); BY = by.repeat(5); DC = dc.repeat(5)
    BV = by_v.repeat(5); DV = dc_v.repeat(5)
    key = torch.stack([ai, ao, as_, ac], dim=1)
    uniq, inv = torch.unique(key, dim=0, return_inverse=True)
    G = uniq.shape[0]
    ones = torch.ones_like(Q, dtype=torch.bool)

    def avg(v: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        vd = v.to(torch.float64)
        mb = m.to(torch.bool)
        vc = torch.where(mb, vd, torch.zeros_like(vd))
        s = torch.zeros(G, dtype=torch.float64, device=dev)
        c = torch.zeros(G, dtype=torch.float64, device=dev)
        s.scatter_add_(0, inv, vc)
        c.scatter_add_(0, inv, mb.to(torch.float64))
        safe = torch.where(c > 0, c, torch.ones_like(c))
        out = s / safe
        return torch.where(c > 0, out, torch.full_like(out, float('nan')))

    a1 = avg(Q, ones); a2 = avg(LP, ones); a3 = avg(CA, ones)
    a4 = avg(SP, ones); a5 = avg(NPF, ones); a6 = avg(BY, BV); a7 = avg(DC, DV)

    gi = uniq[:, 0]; go = uniq[:, 1]; gs = uniq[:, 2]; gc = uniq[:, 3]
    idx = torch.arange(G, device=dev)
    o = torch.argsort(gi, stable=True); idx = idx[o]
    o = torch.argsort(gc[idx], stable=True); idx = idx[o]
    o = torch.argsort(gs[idx], stable=True); idx = idx[o]
    o = torch.argsort(go[idx], stable=True); idx = idx[o]
    L = min(limit_n, G)
    idx = idx[:L]
    return (gi[idx], go[idx], gs[idx], gc[idx],
            a1[idx], a2[idx], a3[idx], a4[idx], a5[idx], a6[idx], a7[idx])


def run_query(
    tables: dict[str, cudf.DataFrame],
    cd_gender_val: str = "F",
    cd_education_val: str = "Unknown",
    d_year_val: int = 1998,
    birth_months: tuple = (1, 2, 6, 8, 9, 12),
    states: tuple = ("MS", "IN", "ND", "OK", "NM", "VA"),
    limit_n: int = 100,
) -> cudf.DataFrame:
    """
    SQL: TPC-DS rollup avgs over (i_item_id, ca_country, ca_state, ca_county).
    Description: joins catalog_sales with cd1, cd2, customer, customer_address, date_dim, item; rollup avg with NULLS FIRST.
    Params: cd_gender_val, cd_education_val, d_year_val, birth_months, states, limit_n.
    """
    df_cs = tables["catalog_sales"]; df_cd = tables["customer_demographics"]
    df_c = tables["customer"]; df_ca = tables["customer_address"]
    df_d = tables["date_dim"]; df_i = tables["item"]

    d_f = df_d[df_d["d_year"] == d_year_val][["d_date_sk"]]
    cd1_f = df_cd[(df_cd["cd_gender"] == cd_gender_val) & (df_cd["cd_education_status"] == cd_education_val)][["cd_demo_sk", "cd_dep_count"]]
    c_f = df_c[df_c["c_birth_month"].isin(list(birth_months))][["c_customer_sk", "c_current_cdemo_sk", "c_current_addr_sk", "c_birth_year"]]
    ca_f = df_ca[df_ca["ca_state"].isin(list(states))][["ca_address_sk", "ca_state", "ca_country", "ca_county"]]

    cs_cols = ["cs_sold_date_sk", "cs_item_sk", "cs_bill_cdemo_sk", "cs_bill_customer_sk",
               "cs_quantity", "cs_list_price", "cs_coupon_amt", "cs_sales_price", "cs_net_profit"]
    j = df_cs[cs_cols].merge(d_f, left_on="cs_sold_date_sk", right_on="d_date_sk")
    j = j.merge(cd1_f, left_on="cs_bill_cdemo_sk", right_on="cd_demo_sk")
    j = j.merge(c_f, left_on="cs_bill_customer_sk", right_on="c_customer_sk")
    cd2 = df_cd[["cd_demo_sk"]].rename(columns={"cd_demo_sk": "cd2_demo_sk"})
    j = j.merge(cd2, left_on="c_current_cdemo_sk", right_on="cd2_demo_sk")
    j = j.merge(ca_f, left_on="c_current_addr_sk", right_on="ca_address_sk")
    j = j.merge(df_i[["i_item_sk", "i_item_id"]], left_on="cs_item_sk", right_on="i_item_sk")

    cols_out = ["i_item_id","ca_country","ca_state","ca_county","agg1","agg2","agg3","agg4","agg5","agg6","agg7"]
    if len(j) == 0:
        return cudf.DataFrame({c: cudf.Series([], dtype=("object" if i < 4 else "float64")) for i, c in enumerate(cols_out)})

    SEN = "__NULL__"
    def enc(series: cudf.Series):
        s = series.fillna(SEN).astype("category")
        return s.cat.codes.astype("int64"), s.cat.categories.to_pandas().tolist()

    ic, icats = enc(j["i_item_id"])
    oc, ocats = enc(j["ca_country"])
    sc, scats = enc(j["ca_state"])
    cc, ccats = enc(j["ca_county"])

    it = torch.as_tensor(ic.to_cupy(), dtype=torch.int64)
    ot = torch.as_tensor(oc.to_cupy(), dtype=torch.int64)
    st = torch.as_tensor(sc.to_cupy(), dtype=torch.int64)
    ct = torch.as_tensor(cc.to_cupy(), dtype=torch.int64)

    def vm(col: str):
        s = j[col]
        valid = (~s.isnull()).astype("int8")
        s2 = s.fillna(0).astype("float64")
        return (torch.as_tensor(s2.to_cupy(), dtype=torch.float64),
                torch.as_tensor(valid.to_cupy(), dtype=torch.bool))

    qt, _ = vm("cs_quantity")
    lpt, _ = vm("cs_list_price")
    cat, _ = vm("cs_coupon_amt")
    spt, _ = vm("cs_sales_price")
    npt, _ = vm("cs_net_profit")
    byt, byv = vm("c_birth_year")
    dct, dcv = vm("cd_dep_count")

    (gi, go, gs, gc, a1, a2, a3, a4, a5, a6, a7) = _query_core(
        it, ot, st, ct, qt, lpt, cat, spt, npt, byt, dct, byv, dcv, int(limit_n)
    )

    def dec(t: torch.Tensor, cats: list) -> list:
        L = t.detach().cpu().tolist()
        return [None if c < 0 or cats[c] == SEN else cats[c] for c in L]

    return cudf.DataFrame({
        "i_item_id": cudf.Series(dec(gi, icats), dtype="object"),
        "ca_country": cudf.Series(dec(go, ocats), dtype="object"),
        "ca_state": cudf.Series(dec(gs, scats), dtype="object"),
        "ca_county": cudf.Series(dec(gc, ccats), dtype="object"),
        "agg1": cudf.Series(a1.detach().cpu().tolist(), dtype="float64"),
        "agg2": cudf.Series(a2.detach().cpu().tolist(), dtype="float64"),
        "agg3": cudf.Series(a3.detach().cpu().tolist(), dtype="float64"),
        "agg4": cudf.Series(a4.detach().cpu().tolist(), dtype="float64"),
        "agg5": cudf.Series(a5.detach().cpu().tolist(), dtype="float64"),
        "agg6": cudf.Series(a6.detach().cpu().tolist(), dtype="float64"),
        "agg7": cudf.Series(a7.detach().cpu().tolist(), dtype="float64"),
    })
