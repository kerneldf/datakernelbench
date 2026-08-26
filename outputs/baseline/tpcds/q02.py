import torch
import cudf
from typing import Tuple


def _query_core(
    d_week_seq1: torch.Tensor,
    sun1: torch.Tensor,
    mon1: torch.Tensor,
    tue1: torch.Tensor,
    wed1: torch.Tensor,
    thu1: torch.Tensor,
    fri1: torch.Tensor,
    sat1: torch.Tensor,
    sun2: torch.Tensor,
    mon2: torch.Tensor,
    tue2: torch.Tensor,
    wed2: torch.Tensor,
    thu2: torch.Tensor,
    fri2: torch.Tensor,
    sat2: torch.Tensor,
) -> Tuple[torch.Tensor, ...]:
    def round2(x: torch.Tensor) -> torch.Tensor:
        return torch.round(x * 100.0) / 100.0

    r1 = round2(sun1 / sun2)
    r2 = round2(mon1 / mon2)
    r3 = round2(tue1 / tue2)
    r4 = round2(wed1 / wed2)
    r5 = round2(thu1 / thu2)
    r6 = round2(fri1 / fri2)
    r7 = round2(sat1 / sat2)

    order = torch.argsort(d_week_seq1, stable=True)
    return (
        d_week_seq1[order],
        r1[order],
        r2[order],
        r3[order],
        r4[order],
        r5[order],
        r6[order],
        r7[order],
    )


def run_query(tables: dict[str, cudf.DataFrame], year_val: int = 2001) -> cudf.DataFrame:
    """
    SQL: TPC-DS Q59 - Compares per-day-of-week sales between year_val (2001) and
         year_val+1 (2002) by joining wswscs (weekly per-day sums from web_sales
         UNION ALL catalog_sales joined with date_dim) to date_dim filtered by
         d_year=year_val (and year_val+1), then self-joining on
         d_week_seq1 = d_week_seq2 - 53. Note the date_dim joins are NOT distinct,
         so each week_seq is duplicated by the number of date_dim rows in that
         year having that week_seq (typically 7).
    Description: Builds wscs as UNION ALL, joins to date_dim for d_week_seq /
                 d_day_name, groups per d_week_seq for the seven daily sums, then
                 joins (without de-duplicating week_seq) to date_dim for the two
                 years and self-joins on the 53-week shift.
    Params: year_val (int): the base year of the comparison.
    """
    df_web = tables["web_sales"]
    df_cat = tables["catalog_sales"]
    df_dd = tables["date_dim"]

    ws = cudf.DataFrame({
        "sold_date_sk": df_web["ws_sold_date_sk"],
        "sales_price": df_web["ws_ext_sales_price"].astype("float64"),
    })
    cs = cudf.DataFrame({
        "sold_date_sk": df_cat["cs_sold_date_sk"],
        "sales_price": df_cat["cs_ext_sales_price"].astype("float64"),
    })
    wscs = cudf.concat([ws, cs], ignore_index=True)
    wscs = wscs.dropna(subset=["sold_date_sk"])

    dd_small = df_dd[["d_date_sk", "d_week_seq", "d_day_name"]]
    joined = wscs.merge(dd_small, left_on="sold_date_sk", right_on="d_date_sk")

    sp = joined["sales_price"].astype("float64")
    dn = joined["d_day_name"]
    joined["sun_sales"] = sp * (dn == "Sunday").astype("float64")
    joined["mon_sales"] = sp * (dn == "Monday").astype("float64")
    joined["tue_sales"] = sp * (dn == "Tuesday").astype("float64")
    joined["wed_sales"] = sp * (dn == "Wednesday").astype("float64")
    joined["thu_sales"] = sp * (dn == "Thursday").astype("float64")
    joined["fri_sales"] = sp * (dn == "Friday").astype("float64")
    joined["sat_sales"] = sp * (dn == "Saturday").astype("float64")

    wswscs = (
        joined.groupby("d_week_seq", as_index=False)
        .agg({
            "sun_sales": "sum",
            "mon_sales": "sum",
            "tue_sales": "sum",
            "wed_sales": "sum",
            "thu_sales": "sum",
            "fri_sales": "sum",
            "sat_sales": "sum",
        })
    )

    # NOTE: SQL does NOT distinct these — joins multiply rows
    weeks_y1 = df_dd[df_dd["d_year"] == year_val][["d_week_seq"]]
    weeks_y2 = df_dd[df_dd["d_year"] == (year_val + 1)][["d_week_seq"]]

    y = wswscs.merge(weeks_y1, on="d_week_seq", how="inner").rename(columns={
        "d_week_seq": "d_week_seq1",
        "sun_sales": "sun_sales1",
        "mon_sales": "mon_sales1",
        "tue_sales": "tue_sales1",
        "wed_sales": "wed_sales1",
        "thu_sales": "thu_sales1",
        "fri_sales": "fri_sales1",
        "sat_sales": "sat_sales1",
    })

    z = wswscs.merge(weeks_y2, on="d_week_seq", how="inner").rename(columns={
        "d_week_seq": "d_week_seq2",
        "sun_sales": "sun_sales2",
        "mon_sales": "mon_sales2",
        "tue_sales": "tue_sales2",
        "wed_sales": "wed_sales2",
        "thu_sales": "thu_sales2",
        "fri_sales": "fri_sales2",
        "sat_sales": "sat_sales2",
    })

    z["d_week_seq1"] = z["d_week_seq2"].astype("int64") - 53
    final = y.merge(z, on="d_week_seq1", how="inner")

    (
        wseq_t,
        r1_t,
        r2_t,
        r3_t,
        r4_t,
        r5_t,
        r6_t,
        r7_t,
    ) = _query_core(
        torch.as_tensor(final["d_week_seq1"].astype("int64").to_cupy(), dtype=torch.int64),
        torch.as_tensor(final["sun_sales1"].astype("float64").to_cupy(), dtype=torch.float64),
        torch.as_tensor(final["mon_sales1"].astype("float64").to_cupy(), dtype=torch.float64),
        torch.as_tensor(final["tue_sales1"].astype("float64").to_cupy(), dtype=torch.float64),
        torch.as_tensor(final["wed_sales1"].astype("float64").to_cupy(), dtype=torch.float64),
        torch.as_tensor(final["thu_sales1"].astype("float64").to_cupy(), dtype=torch.float64),
        torch.as_tensor(final["fri_sales1"].astype("float64").to_cupy(), dtype=torch.float64),
        torch.as_tensor(final["sat_sales1"].astype("float64").to_cupy(), dtype=torch.float64),
        torch.as_tensor(final["sun_sales2"].astype("float64").to_cupy(), dtype=torch.float64),
        torch.as_tensor(final["mon_sales2"].astype("float64").to_cupy(), dtype=torch.float64),
        torch.as_tensor(final["tue_sales2"].astype("float64").to_cupy(), dtype=torch.float64),
        torch.as_tensor(final["wed_sales2"].astype("float64").to_cupy(), dtype=torch.float64),
        torch.as_tensor(final["thu_sales2"].astype("float64").to_cupy(), dtype=torch.float64),
        torch.as_tensor(final["fri_sales2"].astype("float64").to_cupy(), dtype=torch.float64),
        torch.as_tensor(final["sat_sales2"].astype("float64").to_cupy(), dtype=torch.float64),
    )

    return cudf.DataFrame({
        "d_week_seq1": wseq_t,
        "r1": r1_t,
        "r2": r2_t,
        "r3": r3_t,
        "r4": r4_t,
        "r5": r5_t,
        "r6": r6_t,
        "round((sat_sales1 / sat_sales2), 2)": r7_t,
    })
