import torch
import cudf
import dask_cudf


def _query_core_avg(
    c_acctbal: torch.Tensor,
    positive_acctbal_min: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    keep = c_acctbal > positive_acctbal_min
    vals = c_acctbal[keep]
    total = torch.sum(vals)
    count = torch.sum(keep.to(torch.int64))
    return total, count


def _process_partition_avg(
    df_part: cudf.DataFrame,
    positive_acctbal_min: float,
) -> cudf.DataFrame:
    c_acctbal = torch.as_tensor(df_part["c_acctbal"].to_cupy(), dtype=torch.float64)
    total_t, count_t = _query_core_avg(c_acctbal, positive_acctbal_min)

    return cudf.DataFrame(
        {
            "sum_acctbal": cudf.Series([float(total_t.item())], dtype="float64"),
            "cnt_acctbal": cudf.Series([int(count_t.item())], dtype="int64"),
        }
    )


def _query_core_main(
    cntrycode: torch.Tensor,
    c_acctbal: torch.Tensor,
    avg_acctbal: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    keep = c_acctbal > avg_acctbal
    cntrycode_kept = cntrycode[keep]
    acctbal_kept = c_acctbal[keep]

    keys, inverse = torch.unique(cntrycode_kept, sorted=True, return_inverse=True)

    counts = torch.zeros(keys.shape[0], dtype=torch.int64, device=cntrycode.device)
    counts.scatter_add_(
        0,
        inverse,
        torch.ones(inverse.shape[0], dtype=torch.int64, device=cntrycode.device),
    )

    sums = torch.zeros(keys.shape[0], dtype=torch.float64, device=c_acctbal.device)
    sums.scatter_add_(0, inverse, acctbal_kept.to(torch.float64))

    return keys, counts, sums


def _process_partition_main(
    df_part: cudf.DataFrame,
    avg_acctbal: float,
) -> cudf.DataFrame:
    cntrycode = torch.as_tensor(df_part["cntrycode"].to_cupy(), dtype=torch.int16)
    c_acctbal = torch.as_tensor(df_part["c_acctbal"].to_cupy(), dtype=torch.float64)

    keys_t, counts_t, sums_t = _query_core_main(cntrycode, c_acctbal, avg_acctbal)

    return cudf.DataFrame(
        {
            "cntrycode": cudf.Series(keys_t),
            "numcust": cudf.Series(counts_t),
            "totacctbal": cudf.Series(sums_t),
        }
    )


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    country_codes: tuple[str, ...] = ("13", "31", "23", "29", "30", "18", "17"),
    positive_acctbal_min: float = 0.0,
    phone_prefix_sql_start: int = 1,
    phone_prefix_len: int = 2,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            cntrycode,
            count(*) AS numcust,
            sum(c_acctbal) AS totacctbal
        FROM (
            SELECT
                substring(c_phone FROM 1 FOR 2) AS cntrycode,
                c_acctbal
            FROM customer
            WHERE
                substring(c_phone FROM 1 FOR 2) IN ('13', '31', '23', '29', '30', '18', '17')
                AND c_acctbal > (
                    SELECT avg(c_acctbal)
                    FROM customer
                    WHERE
                        c_acctbal > 0.00
                        AND substring(c_phone FROM 1 FOR 2) IN ('13', '31', '23', '29', '30', '18', '17')
                )
                AND NOT EXISTS (
                    SELECT *
                    FROM orders
                    WHERE o_custkey = c_custkey
                )
        ) AS custsale
        GROUP BY cntrycode
        ORDER BY cntrycode;

    Description:
        Implements TPC-H Q22 as a two-stage dask-cuDF/Torch plan.
        Stage 1 computes the scalar average account balance for positive-balance
        customers whose phone prefix is in the requested country-code list.
        Stage 2 lazily anti-joins candidate customers against orders, computes
        partition-local grouped count/sum aggregates in Torch, and reduces those
        partial aggregates globally with dask-cuDF.

    Params:
        country_codes: SQL IN-list of two-character phone country prefixes.
        positive_acctbal_min: Lower bound for the AVG subquery predicate, default 0.00.
        phone_prefix_sql_start: SQL 1-based substring start position, default 1.
        phone_prefix_len: SQL substring length, default 2.
    """
    empty_result = cudf.DataFrame(
        {
            "cntrycode": cudf.Series(dtype="str"),
            "numcust": cudf.Series(dtype="int64"),
            "totacctbal": cudf.Series(dtype="float64"),
        }
    )

    if len(country_codes) == 0:
        return empty_result

    codes_int = tuple(int(code) for code in country_codes)
    prefix_start = phone_prefix_sql_start - 1
    prefix_stop = prefix_start + phone_prefix_len

    df_customer = tables["customer"][["c_custkey", "c_phone", "c_acctbal"]]

    df_customer_codes = df_customer.assign(
        cntrycode=df_customer["c_phone"]
        .str.slice(prefix_start, prefix_stop)
        .astype("int16")
    )

    # Stage 1: AVG(c_acctbal) over positive-balance customers in selected countries.
    df_avg_input = df_customer_codes[
        df_customer_codes["cntrycode"].isin(codes_int)
        & (df_customer_codes["c_acctbal"] > positive_acctbal_min)
    ][["c_acctbal"]]

    meta_avg = cudf.DataFrame(
        {
            "sum_acctbal": cudf.Series(dtype="float64"),
            "cnt_acctbal": cudf.Series(dtype="int64"),
        }
    )

    partials_avg = df_avg_input.map_partitions(
        _process_partition_avg,
        positive_acctbal_min,
        meta=meta_avg,
    )

    avg_totals = partials_avg.sum().compute()
    total_acctbal = float(avg_totals["sum_acctbal"])
    total_count = int(avg_totals["cnt_acctbal"])

    if total_count == 0:
        return empty_result

    avg_acctbal = total_acctbal / float(total_count)

    # Stage 2: candidate customers, lazy NOT EXISTS via left join to distinct order keys.
    df_candidates = df_customer_codes[
        df_customer_codes["cntrycode"].isin(codes_int)
        & (df_customer_codes["c_acctbal"] > avg_acctbal)
    ][["c_custkey", "cntrycode", "c_acctbal"]]

    df_orders = tables["orders"][["o_custkey"]].drop_duplicates()
    df_order_keys = df_orders.assign(has_order=1)

    df_joined = df_candidates.merge(
        df_order_keys,
        left_on="c_custkey",
        right_on="o_custkey",
        how="left",
    )

    df_no_orders = df_joined[df_joined["has_order"].isnull()][
        ["cntrycode", "c_acctbal"]
    ]

    meta_main = cudf.DataFrame(
        {
            "cntrycode": cudf.Series(dtype="int16"),
            "numcust": cudf.Series(dtype="int64"),
            "totacctbal": cudf.Series(dtype="float64"),
        }
    )

    partials_main = df_no_orders.map_partitions(
        _process_partition_main,
        avg_acctbal,
        meta=meta_main,
    )

    reduced = (
        partials_main.groupby("cntrycode")
        .agg({"numcust": "sum", "totacctbal": "sum"})
        .compute()
        .reset_index()
    )

    if reduced.shape[0] == 0:
        return empty_result

    reduced = reduced.sort_values("cntrycode").reset_index(drop=True)
    reduced["cntrycode"] = reduced["cntrycode"].astype("str")

    return reduced[["cntrycode", "numcust", "totacctbal"]]
