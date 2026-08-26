import torch
import cudf
import dask_cudf
import pandas as pd


def _query_core(
    l_shipdate_day: torch.Tensor,
    l_returnflag_code: torch.Tensor,
    l_linestatus_code: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_tax: torch.Tensor,
    max_shipdate_day: int,
) -> tuple[torch.Tensor, ...]:
    keep = l_shipdate_day <= max_shipdate_day

    if not bool(torch.any(keep).item()):
        device = l_shipdate_day.device
        return (
            torch.empty((0,), dtype=torch.int64, device=device),
            torch.empty((0,), dtype=torch.float64, device=device),
            torch.empty((0,), dtype=torch.float64, device=device),
            torch.empty((0,), dtype=torch.float64, device=device),
            torch.empty((0,), dtype=torch.float64, device=device),
            torch.empty((0,), dtype=torch.float64, device=device),
            torch.empty((0,), dtype=torch.int64, device=device),
        )

    # Stable compact composite key:
    # key = ASCII(l_returnflag) * 256 + ASCII(l_linestatus)
    key = (
        l_returnflag_code[keep].to(torch.int64) * 256
        + l_linestatus_code[keep].to(torch.int64)
    )

    quantity = l_quantity[keep].to(torch.float64)
    extendedprice = l_extendedprice[keep].to(torch.float64)
    discount = l_discount[keep].to(torch.float64)
    tax = l_tax[keep].to(torch.float64)

    disc_price = extendedprice * (1.0 - discount)
    charge = disc_price * (1.0 + tax)

    keys, inverse = torch.unique(key, sorted=True, return_inverse=True)
    n_keys = keys.shape[0]
    device = quantity.device

    sum_qty = torch.zeros((n_keys,), dtype=torch.float64, device=device)
    sum_base_price = torch.zeros((n_keys,), dtype=torch.float64, device=device)
    sum_disc_price = torch.zeros((n_keys,), dtype=torch.float64, device=device)
    sum_charge = torch.zeros((n_keys,), dtype=torch.float64, device=device)
    sum_discount = torch.zeros((n_keys,), dtype=torch.float64, device=device)
    count_order = torch.zeros((n_keys,), dtype=torch.int64, device=device)

    sum_qty.scatter_add_(0, inverse, quantity)
    sum_base_price.scatter_add_(0, inverse, extendedprice)
    sum_disc_price.scatter_add_(0, inverse, disc_price)
    sum_charge.scatter_add_(0, inverse, charge)
    sum_discount.scatter_add_(0, inverse, discount)
    count_order.scatter_add_(
        0,
        inverse,
        torch.ones_like(inverse, dtype=torch.int64, device=device),
    )

    return (
        keys,
        sum_qty,
        sum_base_price,
        sum_disc_price,
        sum_charge,
        sum_discount,
        count_order,
    )


def _process_partition(
    df_part: cudf.DataFrame,
    max_shipdate_day: int,
) -> cudf.DataFrame:
    # Dates are loaded as datetime64[s]; cast to seconds since epoch, then days.
    shipdate_day = (df_part["l_shipdate"].astype("int64") // 86400).astype("int32")

    # TPC-H l_returnflag domain is single-character strings: A, N, R.
    # Encode to ASCII codes using deterministic cuDF string comparisons.
    returnflag = df_part["l_returnflag"]
    returnflag_code = (
        (returnflag == "A").astype("int16") * 65
        + (returnflag == "N").astype("int16") * 78
        + (returnflag == "R").astype("int16") * 82
    ).astype("int16")

    # TPC-H l_linestatus domain is single-character strings: F, O.
    linestatus = df_part["l_linestatus"]
    linestatus_code = (
        (linestatus == "F").astype("int16") * 70
        + (linestatus == "O").astype("int16") * 79
    ).astype("int16")

    (
        keys,
        sum_qty,
        sum_base_price,
        sum_disc_price,
        sum_charge,
        sum_discount,
        count_order,
    ) = _query_core(
        torch.as_tensor(shipdate_day.to_cupy(), dtype=torch.int32),
        torch.as_tensor(returnflag_code.to_cupy(), dtype=torch.int16),
        torch.as_tensor(linestatus_code.to_cupy(), dtype=torch.int16),
        torch.as_tensor(df_part["l_quantity"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["l_discount"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["l_tax"].to_cupy(), dtype=torch.float64),
        max_shipdate_day,
    )

    return cudf.DataFrame(
        {
            "key": cudf.Series(keys),
            "sum_qty": cudf.Series(sum_qty),
            "sum_base_price": cudf.Series(sum_base_price),
            "sum_disc_price": cudf.Series(sum_disc_price),
            "sum_charge": cudf.Series(sum_charge),
            "sum_discount": cudf.Series(sum_discount),
            "count_order": cudf.Series(count_order),
        }
    )


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    max_shipdate: str = "1998-09-02",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            l_returnflag,
            l_linestatus,
            sum(l_quantity) AS sum_qty,
            sum(l_extendedprice) AS sum_base_price,
            sum(l_extendedprice * (1 - l_discount)) AS sum_disc_price,
            sum(l_extendedprice * (1 - l_discount) * (1 + l_tax)) AS sum_charge,
            avg(l_quantity) AS avg_qty,
            avg(l_extendedprice) AS avg_price,
            avg(l_discount) AS avg_disc,
            count(*) AS count_order
        FROM
            lineitem
        WHERE
            l_shipdate <= CAST('1998-09-02' AS date)
        GROUP BY
            l_returnflag,
            l_linestatus
        ORDER BY
            l_returnflag,
            l_linestatus;

    Description:
        Implements TPC-H Q1 as a single-table Torch aggregation. The ship-date
        literal is normalized once to days since epoch. Each dask-cuDF partition
        is converted to tensors, filtered, encoded by a stable composite integer
        key for (l_returnflag, l_linestatus), and locally aggregated in Torch.
        dask-cuDF then performs the final small global reduction. Average columns
        and string key decoding are computed after materializing the reduced
        cuDF result.

    Params:
        max_shipdate (str): inclusive upper ship-date bound. Defaults to
            '1998-09-02'.
    """
    max_shipdate_day = int(pd.to_datetime(max_shipdate).timestamp() // 86400)

    df_lineitem = tables["lineitem"][
        [
            "l_returnflag",
            "l_linestatus",
            "l_quantity",
            "l_extendedprice",
            "l_discount",
            "l_tax",
            "l_shipdate",
        ]
    ]

    meta = cudf.DataFrame(
        {
            "key": cudf.Series(dtype="int64"),
            "sum_qty": cudf.Series(dtype="float64"),
            "sum_base_price": cudf.Series(dtype="float64"),
            "sum_disc_price": cudf.Series(dtype="float64"),
            "sum_charge": cudf.Series(dtype="float64"),
            "sum_discount": cudf.Series(dtype="float64"),
            "count_order": cudf.Series(dtype="int64"),
        }
    )

    partials = df_lineitem.map_partitions(
        _process_partition,
        max_shipdate_day,
        meta=meta,
    )

    reduced = partials.groupby("key").agg(
        {
            "sum_qty": "sum",
            "sum_base_price": "sum",
            "sum_disc_price": "sum",
            "sum_charge": "sum",
            "sum_discount": "sum",
            "count_order": "sum",
        }
    )

    out = reduced.compute().reset_index()

    if out.shape[0] == 0:
        return cudf.DataFrame(
            {
                "l_returnflag": cudf.Series(dtype="object"),
                "l_linestatus": cudf.Series(dtype="object"),
                "sum_qty": cudf.Series(dtype="float64"),
                "sum_base_price": cudf.Series(dtype="float64"),
                "sum_disc_price": cudf.Series(dtype="float64"),
                "sum_charge": cudf.Series(dtype="float64"),
                "avg_qty": cudf.Series(dtype="float64"),
                "avg_price": cudf.Series(dtype="float64"),
                "avg_disc": cudf.Series(dtype="float64"),
                "count_order": cudf.Series(dtype="int64"),
            }
        )

    out["avg_qty"] = out["sum_qty"] / out["count_order"]
    out["avg_price"] = out["sum_base_price"] / out["count_order"]
    out["avg_disc"] = out["sum_discount"] / out["count_order"]

    out["returnflag_code"] = (out["key"] // 256).astype("int16")
    out["linestatus_code"] = (out["key"] % 256).astype("int16")

    returnflag_lookup = cudf.DataFrame(
        {
            "returnflag_code": cudf.Series([65, 78, 82], dtype="int16"),
            "l_returnflag": cudf.Series(["A", "N", "R"]),
        }
    )
    linestatus_lookup = cudf.DataFrame(
        {
            "linestatus_code": cudf.Series([70, 79], dtype="int16"),
            "l_linestatus": cudf.Series(["F", "O"]),
        }
    )

    out = out.merge(returnflag_lookup, on="returnflag_code", how="left")
    out = out.merge(linestatus_lookup, on="linestatus_code", how="left")

    out = out[
        [
            "l_returnflag",
            "l_linestatus",
            "sum_qty",
            "sum_base_price",
            "sum_disc_price",
            "sum_charge",
            "avg_qty",
            "avg_price",
            "avg_disc",
            "count_order",
        ]
    ]

    out = out.sort_values(["l_returnflag", "l_linestatus"]).reset_index(drop=True)
    return out
