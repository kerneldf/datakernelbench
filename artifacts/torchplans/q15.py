import torch
import cudf
import pandas as pd

def _query_core(
    l_suppkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    s_suppkey: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Filter lineitem by shipdate window
    mask = (l_shipdate_days >= shipdate_lo_days) & (l_shipdate_days < shipdate_hi_days)
    suppkey_f = l_suppkey[mask]
    revenue_f = l_extendedprice[mask] * (1.0 - l_discount[mask])

    # Group-by supplier_no using the supplier table's s_suppkey as the domain.
    # Map each lineitem row to an index into s_suppkey via searchsorted (supplier is unique).
    sorted_s, sort_idx = torch.sort(s_suppkey)
    pos = torch.searchsorted(sorted_s, suppkey_f)
    # Guard: only keep rows whose supplier exists in supplier table
    valid = (pos < sorted_s.numel()) & (sorted_s[pos.clamp(max=sorted_s.numel() - 1)] == suppkey_f)
    pos = pos[valid]
    revenue_f = revenue_f[valid]

    # Scatter-sum into per-supplier accumulator (in sorted order)
    n_sup = s_suppkey.numel()
    totals_sorted = torch.zeros(n_sup, dtype=torch.float64, device=s_suppkey.device)
    totals_sorted.scatter_add_(0, pos, revenue_f)

    # Unsort back to original s_suppkey order
    totals = torch.empty_like(totals_sorted)
    totals[sort_idx] = totals_sorted

    # Only suppliers that actually had revenue entries are candidates;
    # suppliers with zero totals were never in lineitem window -> treat as not present.
    present = torch.zeros(n_sup, dtype=torch.bool, device=s_suppkey.device)
    present_sorted = torch.zeros(n_sup, dtype=torch.bool, device=s_suppkey.device)
    present_sorted.scatter_(0, pos, torch.ones_like(pos, dtype=torch.bool))
    present[sort_idx] = present_sorted

    # Max revenue over present suppliers
    max_rev = totals[present].max()

    # Select suppliers equal to max revenue
    sel_mask = present & (totals == max_rev)
    sel_idx = torch.nonzero(sel_mask, as_tuple=False).squeeze(1)

    # Order by s_suppkey
    sel_keys = s_suppkey[sel_idx]
    order = torch.argsort(sel_keys)
    sel_idx = sel_idx[order]

    return sel_idx, s_suppkey[sel_idx], totals[sel_idx]


def run_query(
    tables: dict[str, cudf.DataFrame],
    shipdate_lo: str = "1996-01-01",
    shipdate_hi: str = "1996-04-01",
) -> cudf.DataFrame:
    """
    SQL:
      WITH revenue AS (
        SELECT l_suppkey AS supplier_no,
               SUM(l_extendedprice * (1 - l_discount)) AS total_revenue
        FROM lineitem
        WHERE l_shipdate >= DATE '1996-01-01' AND l_shipdate < DATE '1996-04-01'
        GROUP BY l_suppkey
      )
      SELECT s_suppkey, s_name, s_address, s_phone, total_revenue
      FROM supplier, revenue
      WHERE s_suppkey = supplier_no
        AND total_revenue = (SELECT MAX(total_revenue) FROM revenue)
      ORDER BY s_suppkey;
    Description: TPC-H Q15 — find supplier(s) with the top revenue in a given quarter.
    Params:
      shipdate_lo (str): inclusive lower bound shipdate.
      shipdate_hi (str): exclusive upper bound shipdate.
    """
    df_lineitem = tables["lineitem"]
    df_supplier = tables["supplier"]

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    l_suppkey_t = torch.as_tensor(df_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64)
    l_price_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_disc_t = torch.as_tensor(df_lineitem["l_discount"].to_cupy(), dtype=torch.float64)
    l_shipdate_days_t = torch.as_tensor(
        ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    s_suppkey_t = torch.as_tensor(df_supplier["s_suppkey"].to_cupy(), dtype=torch.int64)

    sel_idx_t, sel_keys_t, sel_rev_t = _query_core(
        l_suppkey_t,
        l_price_t,
        l_disc_t,
        l_shipdate_days_t,
        s_suppkey_t,
        shipdate_lo_days,
        shipdate_hi_days,
    )

    # Use indices to gather string/phone columns from cuDF supplier table
    sel_idx_series = cudf.Series(sel_idx_t)
    supplier_sel = df_supplier.iloc[sel_idx_series].reset_index(drop=True)

    return cudf.DataFrame({
        "s_suppkey": supplier_sel["s_suppkey"],
        "s_name": supplier_sel["s_name"],
        "s_address": supplier_sel["s_address"],
        "s_phone": supplier_sel["s_phone"],
        "total_revenue": cudf.Series(sel_rev_t),
    })
