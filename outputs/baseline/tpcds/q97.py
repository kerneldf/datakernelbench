import torch
import cudf


def _query_core(
    only_left_count: int,
    only_right_count: int,
    both_count: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Materialize the three precomputed counts as int64 torch scalars.
    The relational set logic is performed in run_query via cuDF native ops.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return (
        torch.tensor(only_left_count, dtype=torch.int64, device=device),
        torch.tensor(only_right_count, dtype=torch.int64, device=device),
        torch.tensor(both_count, dtype=torch.int64, device=device),
    )


def run_query(
    tables: dict[str, cudf.DataFrame],
    month_seq_lo: int = 1200,
    month_seq_hi: int = 1211,
) -> cudf.DataFrame:
    """
    SQL: WITH ssci AS (SELECT ss_customer_sk customer_sk, ss_item_sk item_sk
                       FROM store_sales, date_dim
                       WHERE ss_sold_date_sk = d_date_sk
                         AND d_month_seq BETWEEN 1200 AND 1211
                       GROUP BY ss_customer_sk, ss_item_sk),
              csci AS (SELECT cs_bill_customer_sk customer_sk, cs_item_sk item_sk
                       FROM catalog_sales, date_dim
                       WHERE cs_sold_date_sk = d_date_sk
                         AND d_month_seq BETWEEN 1200 AND 1211
                       GROUP BY cs_bill_customer_sk, cs_item_sk)
         SELECT sum(CASE WHEN ssci.customer_sk IS NOT NULL AND csci.customer_sk IS NULL THEN 1 ELSE 0 END) store_only,
                sum(CASE WHEN ssci.customer_sk IS NULL AND csci.customer_sk IS NOT NULL THEN 1 ELSE 0 END) catalog_only,
                sum(CASE WHEN ssci.customer_sk IS NOT NULL AND csci.customer_sk IS NOT NULL THEN 1 ELSE 0 END) store_and_catalog
         FROM ssci FULL OUTER JOIN csci
              ON (ssci.customer_sk = csci.customer_sk AND ssci.item_sk = csci.item_sk)
         LIMIT 100;
    Description: Counts customer-item pairs that bought only via store, only via catalog,
                 or both, within a 12-month window (by d_month_seq).
    Params:
        month_seq_lo (int): inclusive lower bound on d_month_seq.
        month_seq_hi (int): inclusive upper bound on d_month_seq.
    """
    df_store_sales = tables["store_sales"]
    df_catalog_sales = tables["catalog_sales"]
    df_date_dim = tables["date_dim"]

    # Filter date_dim by d_month_seq range
    dd = df_date_dim[
        (df_date_dim["d_month_seq"] >= month_seq_lo)
        & (df_date_dim["d_month_seq"] <= month_seq_hi)
    ][["d_date_sk"]]

    # ssci: distinct (customer_sk, item_sk) on the store side
    ss = df_store_sales[["ss_sold_date_sk", "ss_customer_sk", "ss_item_sk"]].merge(
        dd, left_on="ss_sold_date_sk", right_on="d_date_sk"
    )
    ssci = (
        ss[["ss_customer_sk", "ss_item_sk"]]
        .rename(columns={"ss_customer_sk": "customer_sk", "ss_item_sk": "item_sk"})
        .drop_duplicates()
        .reset_index(drop=True)
    )

    # csci: distinct (customer_sk, item_sk) on the catalog side
    cs = df_catalog_sales[
        ["cs_sold_date_sk", "cs_bill_customer_sk", "cs_item_sk"]
    ].merge(dd, left_on="cs_sold_date_sk", right_on="d_date_sk")
    csci = (
        cs[["cs_bill_customer_sk", "cs_item_sk"]]
        .rename(columns={"cs_bill_customer_sk": "customer_sk", "cs_item_sk": "item_sk"})
        .drop_duplicates()
        .reset_index(drop=True)
    )

    n_left = len(ssci)
    n_right = len(csci)

    if n_left == 0 and n_right == 0:
        only_left_count = 0
        only_right_count = 0
        both_count = 0
    elif n_left == 0:
        only_left_count = 0
        only_right_count = n_right
        both_count = 0
    elif n_right == 0:
        only_left_count = n_left
        only_right_count = 0
        both_count = 0
    else:
        # Intersection size via inner join (both sides already distinct).
        inner = ssci.merge(csci, on=["customer_sk", "item_sk"], how="inner")
        both_count = int(len(inner))
        only_left_count = int(n_left - both_count)
        only_right_count = int(n_right - both_count)

    store_only_t, catalog_only_t, store_and_catalog_t = _query_core(
        only_left_count, only_right_count, both_count
    )

    return cudf.DataFrame(
        {
            "store_only": cudf.Series([int(store_only_t.item())], dtype="int64"),
            "catalog_only": cudf.Series([int(catalog_only_t.item())], dtype="int64"),
            "store_and_catalog": cudf.Series([int(store_and_catalog_t.item())], dtype="int64"),
        }
    )
