import torch
import cudf
import cupy

def _query_core(
    c1: torch.Tensor,
    c2: torch.Tensor,
    c3: torch.Tensor,
    c4: torch.Tensor,
    qty: torch.Tensor,
    level: int,
    r1: int,
    r2: int,
    r3: int,
    r4: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Group by first `level` of (c1,c2,c3,c4) and compute avg(qty).
    Inactive grouping positions (>= level) are emitted as -1 in the output codes.
    NaN qty values are ignored (SQL avg semantics).
    """
    n = qty.shape[0]
    cols = [c1, c2, c3, c4]
    ranges = [r1, r2, r3, r4]

    shifted = [(cols[i].to(torch.int64) + 1) for i in range(4)]
    eff_ranges = [ranges[i] + 1 for i in range(4)]

    key = torch.zeros(n, dtype=torch.int64, device=qty.device)
    for i in range(4):
        if i < level:
            key = key * eff_ranges[i] + shifted[i]
        else:
            key = key * eff_ranges[i]

    unique_keys, inverse = torch.unique(key, return_inverse=True)
    n_groups = unique_keys.shape[0]

    valid = ~torch.isnan(qty)
    qty_zeroed = torch.where(valid, qty, torch.zeros_like(qty))
    valid_f = valid.to(qty.dtype)

    sums = torch.zeros(n_groups, dtype=qty.dtype, device=qty.device)
    counts = torch.zeros(n_groups, dtype=qty.dtype, device=qty.device)
    sums.scatter_add_(0, inverse, qty_zeroed)
    counts.scatter_add_(0, inverse, valid_f)

    avg = torch.where(counts > 0, sums / counts, torch.full_like(sums, float("nan")))

    decoded = [None, None, None, None]
    rem = unique_keys.clone()
    for i in range(3, -1, -1):
        decoded[i] = rem % eff_ranges[i]
        rem = rem // eff_ranges[i]

    out_codes = []
    for i in range(4):
        if i < level:
            out = (decoded[i] - 1).to(torch.int32)
            out_codes.append(out)
        else:
            out_codes.append(torch.full((n_groups,), -1, dtype=torch.int32, device=qty.device))

    return out_codes[0], out_codes[1], out_codes[2], out_codes[3], avg


def _to_cupy(series_or_array) -> "cupy.ndarray":
    if hasattr(series_or_array, "to_cupy"):
        return series_or_array.to_cupy()
    return cupy.asarray(series_or_array)


def _codes_to_string_series(codes_t: torch.Tensor, uniques: cudf.Series) -> cudf.Series:
    codes_cu = cupy.asarray(codes_t)
    codes_series = cudf.Series(codes_cu)
    null_mask = codes_series < 0
    safe = codes_series.where(~null_mask, 0)

    if not isinstance(uniques, cudf.Series):
        try:
            uniques = cudf.Series(uniques)
        except Exception:
            uniques = cudf.Series(cupy.asarray(uniques))
    uniques = uniques.reset_index(drop=True)

    taken = uniques.take(safe).reset_index(drop=True)
    taken = taken.mask(null_mask.reset_index(drop=True))
    return taken


def run_query(
    tables: dict[str, cudf.DataFrame],
    month_seq_lo: int = 1200,
    month_seq_hi: int = 1211,
    top_n: int = 100,
) -> cudf.DataFrame:
    """
    SQL: SELECT i_product_name, i_brand, i_class, i_category, avg(inv_quantity_on_hand) qoh
         FROM inventory, date_dim, item
         WHERE inv_date_sk=d_date_sk AND inv_item_sk=i_item_sk
           AND d_month_seq BETWEEN 1200 AND 1200+11
         GROUP BY rollup(i_product_name, i_brand, i_class, i_category)
         ORDER BY qoh NULLS FIRST, i_product_name NULLS FIRST, i_brand NULLS FIRST,
                  i_class NULLS FIRST, i_category NULLS FIRST
         LIMIT 100;
    Description: Joins inventory, date_dim, item; filters by month_seq range; computes
                 rollup aggregates of avg(inv_quantity_on_hand) over
                 (product_name, brand, class, category); orders and limits.
    Params:
        month_seq_lo (int): lower bound for d_month_seq.
        month_seq_hi (int): upper bound for d_month_seq.
        top_n (int): number of rows to return.
    """
    df_inventory = tables["inventory"]
    df_date_dim = tables["date_dim"]
    df_item = tables["item"]

    dd = df_date_dim[
        (df_date_dim["d_month_seq"] >= month_seq_lo)
        & (df_date_dim["d_month_seq"] <= month_seq_hi)
    ][["d_date_sk"]]

    inv_d = df_inventory[["inv_date_sk", "inv_item_sk", "inv_quantity_on_hand"]].merge(
        dd, left_on="inv_date_sk", right_on="d_date_sk"
    )
    item_proj = df_item[["i_item_sk", "i_product_name", "i_brand", "i_class", "i_category"]]
    joined = inv_d.merge(item_proj, left_on="inv_item_sk", right_on="i_item_sk")

    # Drop rows with null inv_quantity_on_hand (SQL avg ignores them)
    joined = joined.dropna(subset=["inv_quantity_on_hand"]).reset_index(drop=True)

    pn_codes_raw, pn_uniques = joined["i_product_name"].factorize()
    br_codes_raw, br_uniques = joined["i_brand"].factorize()
    cl_codes_raw, cl_uniques = joined["i_class"].factorize()
    ca_codes_raw, ca_uniques = joined["i_category"].factorize()

    def _codes_to_int32_cupy(codes_raw) -> "cupy.ndarray":
        cp_arr = _to_cupy(codes_raw)
        return cp_arr.astype(cupy.int32)

    c1_t = torch.as_tensor(_codes_to_int32_cupy(pn_codes_raw))
    c2_t = torch.as_tensor(_codes_to_int32_cupy(br_codes_raw))
    c3_t = torch.as_tensor(_codes_to_int32_cupy(cl_codes_raw))
    c4_t = torch.as_tensor(_codes_to_int32_cupy(ca_codes_raw))
    qty_t = torch.as_tensor(
        joined["inv_quantity_on_hand"].astype("float64").to_cupy()
    )

    def _uniques_to_series(u) -> cudf.Series:
        if isinstance(u, cudf.Series):
            return u.reset_index(drop=True)
        try:
            return cudf.Series(u).reset_index(drop=True)
        except Exception:
            return cudf.Series(cupy.asarray(u)).reset_index(drop=True)

    pn_uniques = _uniques_to_series(pn_uniques)
    br_uniques = _uniques_to_series(br_uniques)
    cl_uniques = _uniques_to_series(cl_uniques)
    ca_uniques = _uniques_to_series(ca_uniques)

    r1 = int(len(pn_uniques))
    r2 = int(len(br_uniques))
    r3 = int(len(cl_uniques))
    r4 = int(len(ca_uniques))

    parts_c1, parts_c2, parts_c3, parts_c4, parts_qoh = [], [], [], [], []
    for level in (4, 3, 2, 1, 0):
        oc1, oc2, oc3, oc4, oavg = _query_core(
            c1_t, c2_t, c3_t, c4_t, qty_t, level, r1, r2, r3, r4
        )
        parts_c1.append(oc1)
        parts_c2.append(oc2)
        parts_c3.append(oc3)
        parts_c4.append(oc4)
        parts_qoh.append(oavg)

    out_c1 = torch.cat(parts_c1)
    out_c2 = torch.cat(parts_c2)
    out_c3 = torch.cat(parts_c3)
    out_c4 = torch.cat(parts_c4)
    out_qoh = torch.cat(parts_qoh)

    pn_out = _codes_to_string_series(out_c1, pn_uniques)
    br_out = _codes_to_string_series(out_c2, br_uniques)
    cl_out = _codes_to_string_series(out_c3, cl_uniques)
    ca_out = _codes_to_string_series(out_c4, ca_uniques)
    qoh_out = cudf.Series(cupy.asarray(out_qoh))
    qoh_out = qoh_out.mask(qoh_out.isna())

    result = cudf.DataFrame({
        "i_product_name": pn_out,
        "i_brand": br_out,
        "i_class": cl_out,
        "i_category": ca_out,
        "qoh": qoh_out,
    })

    result = result.sort_values(
        by=["qoh", "i_product_name", "i_brand", "i_class", "i_category"],
        ascending=True,
        na_position="first",
    ).head(top_n).reset_index(drop=True)

    return result
