import torch
import cudf
import cupy as cp
import numpy as np

def _query_core(
    ss_customer_sk: torch.Tensor,
    ss_quantity: torch.Tensor,
    ss_sales_price: torch.Tensor,
    sr_return_quantity: torch.Tensor,
    sr_is_null: torch.Tensor,
    top_n: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    effective_qty = torch.where(
        sr_is_null,
        ss_quantity.to(torch.float64),
        (ss_quantity - sr_return_quantity).to(torch.float64),
    )
    act_sales = effective_qty * ss_sales_price

    unique_customers, inverse = torch.unique(ss_customer_sk, return_inverse=True)
    sum_sales = torch.zeros(unique_customers.shape[0], dtype=torch.float64, device=act_sales.device)
    sum_sales.scatter_add_(0, inverse, act_sales)

    order1 = torch.argsort(unique_customers, stable=True)
    customers_s1 = unique_customers[order1]
    sums_s1 = sum_sales[order1]
    order2 = torch.argsort(sums_s1, stable=True)
    customers_sorted = customers_s1[order2]
    sums_sorted = sums_s1[order2]

    k = min(top_n, customers_sorted.shape[0])
    return customers_sorted[:k], sums_sorted[:k]


def _to_torch_int64(np_arr: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np_arr.astype(np.int64, copy=False)).cuda()


def _to_torch_f64(np_arr: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np_arr.astype(np.float64, copy=False)).cuda()


def run_query(tables: dict[str, cudf.DataFrame], reason_desc: str = "reason 28", top_n: int = 100) -> cudf.DataFrame:
    """
    SQL: SELECT ss_customer_sk, sum(act_sales) sumsales FROM (SELECT ss_item_sk, ss_ticket_number, ss_customer_sk,
         CASE WHEN sr_return_quantity IS NOT NULL THEN (ss_quantity-sr_return_quantity)*ss_sales_price
              ELSE (ss_quantity*ss_sales_price) END act_sales
         FROM store_sales LEFT OUTER JOIN store_returns ON (sr_item_sk=ss_item_sk AND sr_ticket_number=ss_ticket_number),
         reason WHERE sr_reason_sk = r_reason_sk AND r_reason_desc = 'reason 28') t
         GROUP BY ss_customer_sk ORDER BY sumsales NULLS FIRST, ss_customer_sk NULLS FIRST LIMIT 100;
    Description: Computes per-customer net sales for items with returns matching a specific reason description.
    Params:
        reason_desc (str): reason description filter literal.
        top_n (int): row limit.
    """
    df_store_sales = tables["store_sales"]
    df_store_returns = tables["store_returns"]
    df_reason = tables["reason"]

    # Move everything to host pandas first to avoid any cudf->arrow null mask problems
    reason_pdf = df_reason[["r_reason_sk", "r_reason_desc"]].to_pandas()
    sr_pdf = df_store_returns[[
        "sr_item_sk", "sr_ticket_number", "sr_reason_sk", "sr_return_quantity"
    ]].to_pandas()
    ss_pdf = df_store_sales[[
        "ss_item_sk", "ss_ticket_number", "ss_customer_sk", "ss_quantity", "ss_sales_price"
    ]].to_pandas()

    empty_df = cudf.DataFrame({
        "ss_customer_sk": cudf.Series(np.array([], dtype=np.int64)),
        "sumsales": cudf.Series(np.array([], dtype=np.float64)),
    })

    matching_reason_sks = reason_pdf.loc[
        reason_pdf["r_reason_desc"] == reason_desc, "r_reason_sk"
    ].dropna().astype(np.int64).tolist()

    if not matching_reason_sks:
        return empty_df

    sr_pdf = sr_pdf.dropna(subset=["sr_item_sk", "sr_ticket_number", "sr_reason_sk"]).copy()
    sr_pdf = sr_pdf[sr_pdf["sr_reason_sk"].astype(np.int64).isin(matching_reason_sks)]

    if len(sr_pdf) == 0:
        return empty_df

    sr_pdf["sr_rq_isnull"] = sr_pdf["sr_return_quantity"].isnull().to_numpy().astype(np.int8)
    sr_pdf["sr_return_quantity"] = sr_pdf["sr_return_quantity"].fillna(0).astype(np.int64)
    sr_pdf["sr_item_sk"] = sr_pdf["sr_item_sk"].astype(np.int64)
    sr_pdf["sr_ticket_number"] = sr_pdf["sr_ticket_number"].astype(np.int64)

    ss_pdf = ss_pdf.dropna(subset=["ss_item_sk", "ss_ticket_number", "ss_customer_sk"]).copy()
    ss_pdf["ss_item_sk"] = ss_pdf["ss_item_sk"].astype(np.int64)
    ss_pdf["ss_ticket_number"] = ss_pdf["ss_ticket_number"].astype(np.int64)
    ss_pdf["ss_customer_sk"] = ss_pdf["ss_customer_sk"].astype(np.int64)
    ss_pdf["ss_quantity"] = ss_pdf["ss_quantity"].fillna(0).astype(np.int64)
    ss_pdf["ss_sales_price"] = ss_pdf["ss_sales_price"].fillna(0.0).astype(np.float64)

    joined = ss_pdf.merge(
        sr_pdf[["sr_item_sk", "sr_ticket_number", "sr_return_quantity", "sr_rq_isnull"]],
        left_on=["ss_item_sk", "ss_ticket_number"],
        right_on=["sr_item_sk", "sr_ticket_number"],
        how="inner",
    )

    if len(joined) == 0:
        return empty_df

    ss_customer_sk_t = _to_torch_int64(joined["ss_customer_sk"].to_numpy())
    ss_quantity_t = _to_torch_int64(joined["ss_quantity"].to_numpy())
    ss_sales_price_t = _to_torch_f64(joined["ss_sales_price"].to_numpy())
    sr_return_qty_t = _to_torch_int64(joined["sr_return_quantity"].to_numpy())
    sr_is_null_t = torch.from_numpy(joined["sr_rq_isnull"].to_numpy().astype(np.int8)).cuda().to(torch.bool)

    customers_t, sumsales_t = _query_core(
        ss_customer_sk_t,
        ss_quantity_t,
        ss_sales_price_t,
        sr_return_qty_t,
        sr_is_null_t,
        top_n,
    )

    customers_np = customers_t.detach().cpu().numpy().astype(np.int64)
    sumsales_np = sumsales_t.detach().cpu().numpy().astype(np.float64)

    return cudf.DataFrame({
        "ss_customer_sk": cudf.Series(customers_np),
        "sumsales": cudf.Series(sumsales_np),
    })
