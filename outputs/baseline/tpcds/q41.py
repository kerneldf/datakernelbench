import torch
import cudf


def _query_core(
    i1_manufact_id: torch.Tensor,
    i1_manufact_codes: torch.Tensor,
    qualifying_manufact_codes: torch.Tensor,
    manufact_id_lo: int,
    manufact_id_hi: int,
) -> torch.Tensor:
    """
    Returns a boolean mask over i1 rows such that:
      - i_manufact_id is within [lo, hi], AND
      - i_manufact code appears in the set of qualifying codes.
    """
    range_mask = (i1_manufact_id >= manufact_id_lo) & (i1_manufact_id <= manufact_id_hi)
    member_mask = torch.isin(i1_manufact_codes, qualifying_manufact_codes)
    return range_mask & member_mask


def run_query(
    tables: dict[str, cudf.DataFrame],
    manufact_id_lo: int = 738,
    manufact_id_hi: int = 778,
    top_n: int = 100,
) -> cudf.DataFrame:
    """
    SQL: SELECT distinct(i_product_name) FROM item i1
         WHERE i_manufact_id BETWEEN 738 AND 778
           AND (SELECT count(*) FROM item
                WHERE i_manufact = i1.i_manufact AND <big disjunctive predicate>) > 0
         ORDER BY i_product_name LIMIT 100;
    Description: Finds distinct product names from items in a given manufact_id range
                 whose i_manufact matches at least one item satisfying a complex
                 category/color/units/size predicate.
    Params:
      manufact_id_lo (int): inclusive lower bound on i_manufact_id (default 738).
      manufact_id_hi (int): inclusive upper bound on i_manufact_id (default 778 = 738+40).
      top_n (int): row limit (default 100).
    """
    df_item = tables["item"]

    cat = df_item["i_category"]
    col = df_item["i_color"]
    units = df_item["i_units"]
    size = df_item["i_size"]

    b1 = (
        (cat == "Women")
        & ((col == "powder") | (col == "khaki"))
        & ((units == "Ounce") | (units == "Oz"))
        & ((size == "medium") | (size == "extra large"))
    )
    b2 = (
        (cat == "Women")
        & ((col == "brown") | (col == "honeydew"))
        & ((units == "Bunch") | (units == "Ton"))
        & ((size == "N/A") | (size == "small"))
    )
    b3 = (
        (cat == "Men")
        & ((col == "floral") | (col == "deep"))
        & ((units == "N/A") | (units == "Dozen"))
        & (size == "petite")
    )
    b4 = (
        (cat == "Men")
        & ((col == "light") | (col == "cornflower"))
        & ((units == "Box") | (units == "Pound"))
        & ((size == "medium") | (size == "extra large"))
    )
    b5 = (
        (cat == "Women")
        & ((col == "midnight") | (col == "snow"))
        & ((units == "Pallet") | (units == "Gross"))
        & ((size == "medium") | (size == "extra large"))
    )
    b6 = (
        (cat == "Women")
        & ((col == "cyan") | (col == "papaya"))
        & ((units == "Cup") | (units == "Dram"))
        & ((size == "N/A") | (size == "small"))
    )
    b7 = (
        (cat == "Men")
        & ((col == "orange") | (col == "frosted"))
        & ((units == "Each") | (units == "Tbl"))
        & (size == "petite")
    )
    b8 = (
        (cat == "Men")
        & ((col == "forest") | (col == "ghost"))
        & ((units == "Lb") | (units == "Bundle"))
        & ((size == "medium") | (size == "extra large"))
    )

    cond_mask = b1 | b2 | b3 | b4 | b5 | b6 | b7 | b8

    # Encode i_manufact as integer codes via categorical (handles strings or ints).
    manufact_cat = df_item["i_manufact"].astype("category")
    manufact_codes = manufact_cat.cat.codes.astype("int64")  # -1 for nulls

    # Qualifying manufact codes: those rows where the predicate holds and code != -1.
    qualifying_codes_series = manufact_codes[cond_mask & (manufact_codes >= 0)].unique()

    # Tensors for compute core
    i1_manufact_id_t = torch.as_tensor(
        df_item["i_manufact_id"].fillna(-1).astype("int64").to_cupy()
    )
    i1_manufact_codes_t = torch.as_tensor(manufact_codes.to_cupy())
    qualifying_codes_t = torch.as_tensor(qualifying_codes_series.to_cupy())

    keep_mask_t = _query_core(
        i1_manufact_id_t,
        i1_manufact_codes_t,
        qualifying_codes_t,
        int(manufact_id_lo),
        int(manufact_id_hi),
    )

    keep_mask = cudf.Series(keep_mask_t)
    filtered = df_item[keep_mask]

    result = (
        filtered[["i_product_name"]]
        .dropna()
        .drop_duplicates()
        .sort_values("i_product_name")
        .head(int(top_n))
        .reset_index(drop=True)
    )
    return result
