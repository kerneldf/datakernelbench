import numpy as np
import torch
import cudf
import dask_cudf


def _query_core_avg(
    l_partkey: torch.Tensor,
    l_quantity: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    keys, inverse = torch.unique(l_partkey, return_inverse=True)

    qty_sums = torch.zeros(keys.shape[0], dtype=torch.float64, device=l_quantity.device)
    qty_counts = torch.zeros(keys.shape[0], dtype=torch.float64, device=l_quantity.device)

    qty_sums.scatter_add_(0, inverse, l_quantity.to(torch.float64))
    qty_counts.scatter_add_(0, inverse, torch.ones_like(l_quantity, dtype=torch.float64))

    return keys, qty_sums, qty_counts


def _process_partition_avg(df_part: cudf.DataFrame) -> cudf.DataFrame:
    if df_part.shape[0] == 0:
        return cudf.DataFrame(
            {
                "l_partkey": cudf.Series(dtype="int64"),
                "qty_sum": cudf.Series(dtype="float64"),
                "qty_count": cudf.Series(dtype="float64"),
            }
        )

    keys, qty_sums, qty_counts = _query_core_avg(
        torch.as_tensor(df_part["l_partkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_part["l_quantity"].to_cupy(), dtype=torch.float64),
    )

    return cudf.DataFrame(
        {
            "l_partkey": cudf.Series(keys),
            "qty_sum": cudf.Series(qty_sums),
            "qty_count": cudf.Series(qty_counts),
        }
    )


def _query_core_main(
    l_partkey: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    qty_threshold_lookup: torch.Tensor,
) -> torch.Tensor:
    if qty_threshold_lookup.shape[0] == 0:
        return torch.zeros((), dtype=torch.float64, device=l_extendedprice.device)

    valid_key = (l_partkey >= 0) & (l_partkey < qty_threshold_lookup.shape[0])
    safe_key = torch.clamp(l_partkey, min=0, max=qty_threshold_lookup.shape[0] - 1)

    threshold = torch.where(
        valid_key,
        qty_threshold_lookup[safe_key],
        torch.zeros_like(l_quantity, dtype=torch.float64),
    )

    keep = valid_key & (threshold > 0.0) & (l_quantity < threshold)
    return torch.sum(l_extendedprice[keep].to(torch.float64))


def _process_partition_main(
    df_part: cudf.DataFrame,
    qty_threshold_lookup_host: bytes,
) -> float:
    if df_part.shape[0] == 0 or len(qty_threshold_lookup_host) == 0:
        return 0.0

    l_partkey = torch.as_tensor(df_part["l_partkey"].to_cupy(), dtype=torch.int64)
    qty_threshold_lookup = torch.frombuffer(
        qty_threshold_lookup_host,
        dtype=torch.float64,
    ).to(device=l_partkey.device)

    result = _query_core_main(
        l_partkey,
        torch.as_tensor(df_part["l_quantity"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["l_extendedprice"].to_cupy(), dtype=torch.float64),
        qty_threshold_lookup,
    )

    return float(result.item())


def _build_threshold_lookup(df_thresholds: cudf.DataFrame) -> bytes:
    if df_thresholds.shape[0] == 0:
        return b""

    max_key = int(df_thresholds["l_partkey"].max())
    if max_key < 0:
        return b""

    dense = np.zeros(max_key + 1, dtype=np.float64)

    keys = (
        df_thresholds["l_partkey"]
        .astype("int64")
        .to_pandas()
        .to_numpy(dtype=np.int64, copy=False)
    )
    values = (
        df_thresholds["qty_threshold"]
        .astype("float64")
        .to_pandas()
        .to_numpy(dtype=np.float64, copy=False)
    )

    valid = keys >= 0
    dense[keys[valid]] = values[valid]

    return dense.tobytes()


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    brand: str = "Brand#23",
    container: str = "MED BOX",
    avg_factor: float = 0.2,
    yearly_divisor: float = 7.0,
) -> float:
    """
    SQL:
        SELECT
            sum(l_extendedprice) / 7.0 AS avg_yearly
        FROM
            lineitem,
            part
        WHERE
            p_partkey = l_partkey
            AND p_brand = 'Brand#23'
            AND p_container = 'MED BOX'
            AND l_quantity < (
                SELECT
                    0.2 * avg(l_quantity)
                FROM
                    lineitem
                WHERE
                    l_partkey = p_partkey
            );

    Description:
        Implements TPC-H Q17-style correlated average filtering. The part table is filtered
        lazily by brand/container, then joined with lineitem to restrict to relevant part keys.
        Stage 1 computes partition-local Torch SUM/COUNT partials of l_quantity per l_partkey,
        followed by a small Dask/cuDF global reduce to produce the 0.2 * AVG(l_quantity)
        threshold per relevant part key. The threshold table is encoded as a compact dense
        host lookup buffer. Stage 2 rescans the lazily joined relevant lineitems and uses Torch
        per partition to sum l_extendedprice where l_quantity is below the part-specific
        threshold. The final scalar is divided by 7.0.

    Params:
        tables: Dictionary containing dask_cudf DataFrames named "lineitem" and "part".
        brand: SQL literal for p_brand, default 'Brand#23'.
        container: SQL literal for p_container, default 'MED BOX'.
        avg_factor: SQL literal multiplier for AVG(l_quantity), default 0.2.
        yearly_divisor: SQL literal divisor applied to SUM(l_extendedprice), default 7.0.
    """
    df_part = tables["part"]
    df_lineitem = tables["lineitem"]

    df_partkeys = df_part[
        (df_part["p_brand"] == brand) & (df_part["p_container"] == container)
    ][["p_partkey"]].rename(columns={"p_partkey": "l_partkey"})

    df_relevant_lineitem = df_lineitem[
        ["l_partkey", "l_quantity", "l_extendedprice"]
    ].merge(df_partkeys, on="l_partkey", how="inner")

    meta_avg = cudf.DataFrame(
        {
            "l_partkey": cudf.Series(dtype="int64"),
            "qty_sum": cudf.Series(dtype="float64"),
            "qty_count": cudf.Series(dtype="float64"),
        }
    )

    partials_avg = df_relevant_lineitem[["l_partkey", "l_quantity"]].map_partitions(
        _process_partition_avg,
        meta=meta_avg,
    )

    avg_totals = (
        partials_avg.groupby("l_partkey")
        .agg({"qty_sum": "sum", "qty_count": "sum"})
        .compute()
        .reset_index()
    )

    if avg_totals.shape[0] == 0:
        return 0.0

    avg_totals["qty_threshold"] = (
        float(avg_factor) * avg_totals["qty_sum"] / avg_totals["qty_count"]
    )

    qty_threshold_lookup = _build_threshold_lookup(
        avg_totals[["l_partkey", "qty_threshold"]]
    )

    if len(qty_threshold_lookup) == 0:
        return 0.0

    partials_main = df_relevant_lineitem[
        ["l_partkey", "l_quantity", "l_extendedprice"]
    ].map_partitions(
        _process_partition_main,
        qty_threshold_lookup,
        meta=float,
    )

    total_extendedprice = float(partials_main.sum().compute())
    return total_extendedprice / float(yearly_divisor)
