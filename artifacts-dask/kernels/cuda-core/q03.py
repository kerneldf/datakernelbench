import os
import tempfile
from typing import Any

import numpy as np
import pandas as pd
import torch
import cupy as cp
import cudf
import dask_cudf


_CUDA_SOURCE = r'''
#include <torch/extension.h>

__global__ void q3_revenue_kernel(
    const double* __restrict__ extendedprice,
    const double* __restrict__ discount,
    double* __restrict__ revenue,
    int64_t n
) {
    int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        revenue[i] = extendedprice[i] * (1.0 - discount[i]);
    }
}

torch::Tensor q3_revenue_launcher(torch::Tensor extendedprice, torch::Tensor discount) {
    TORCH_CHECK(extendedprice.is_cuda(), "extendedprice must be CUDA");
    TORCH_CHECK(discount.is_cuda(), "discount must be CUDA");
    TORCH_CHECK(extendedprice.scalar_type() == torch::kFloat64, "extendedprice must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    extendedprice = extendedprice.contiguous();
    discount = discount.contiguous();
    int64_t n = extendedprice.numel();
    auto out = torch::empty({n}, extendedprice.options());
    if (n > 0) {
        int block = 256;
        int grid = (int)((n + block - 1) / block);
        q3_revenue_kernel<<<grid, block>>>(
            extendedprice.data_ptr<double>(),
            discount.data_ptr<double>(),
            out.data_ptr<double>(),
            n
        );
    }
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q3_revenue_launcher", &q3_revenue_launcher, "Q3 revenue projection CUDA");
}
'''


_EXT: Any = None


def _load_cuda() -> Any:
    """Compile the embedded CUDA extension lazily.

    This is the only allowed module-level state: a compiled kernel handle. Query
    results and input-derived intermediates are not cached across calls.
    """
    from torch.utils.cpp_extension import load

    tmpdir = tempfile.mkdtemp(prefix="q3_cuda_")
    cu_path = os.path.join(tmpdir, "_q3_cuda.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q3_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O2"],
        extra_cuda_cflags=["-O2", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


def _get_ext() -> Any:
    """Return the lazily compiled CUDA extension."""
    global _EXT
    if _EXT is None:
        _EXT = _load_cuda()
    return _EXT


def _tensor_to_cudf_series(tensor: torch.Tensor) -> cudf.Series:
    arr = cp.from_dlpack(tensor.contiguous())
    return cudf.Series(arr)


def _query_core_agg(
    l_orderkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    o_orderdate_day: torch.Tensor,
    o_shippriority: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Partition-local GPU tensor aggregation.

    Runs inside each dask-cuDF partition after cuDF columns are converted to
    Torch GPU tensors. TPC-H orders have a single order date and ship priority
    per order key, so grouping the joined rows by l_orderkey produces the same
    SQL groups as grouping by (l_orderkey, o_orderdate, o_shippriority), while
    avoiding the reference's 3-column stack/unique temporary.
    """
    if l_orderkey.numel() == 0:
        return (
            l_orderkey,
            o_orderdate_day,
            o_shippriority,
            torch.empty((0,), dtype=torch.float64, device=l_extendedprice.device),
        )

    revenue_row = l_extendedprice * (1.0 - l_discount)

    unique_orderkey, inverse = torch.unique(
        l_orderkey.to(torch.int64),
        sorted=True,
        return_inverse=True,
    )

    revenue_sum = torch.zeros(
        unique_orderkey.shape[0],
        dtype=torch.float64,
        device=revenue_row.device,
    )
    revenue_sum.scatter_add_(0, inverse, revenue_row)

    orderdate_out = torch.empty(
        unique_orderkey.shape[0],
        dtype=torch.int32,
        device=o_orderdate_day.device,
    )
    orderdate_out.scatter_(0, inverse, o_orderdate_day.to(torch.int32))

    shippriority_out = torch.empty(
        unique_orderkey.shape[0],
        dtype=torch.int64,
        device=o_shippriority.device,
    )
    shippriority_out.scatter_(0, inverse, o_shippriority.to(torch.int64))

    return (
        unique_orderkey.to(torch.int64),
        orderdate_out,
        shippriority_out,
        revenue_sum,
    )


def _process_partition_agg(df_part: cudf.DataFrame) -> cudf.DataFrame:
    o_orderdate_day = (df_part["o_orderdate"].astype("int64") // 86400).astype("int32")

    l_orderkey, o_orderdate_day_out, o_shippriority, revenue = _query_core_agg(
        torch.as_tensor(df_part["l_orderkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_part["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["l_discount"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(o_orderdate_day.to_cupy(), dtype=torch.int32),
        torch.as_tensor(df_part["o_shippriority"].to_cupy(), dtype=torch.int64),
    )

    return cudf.DataFrame(
        {
            "l_orderkey": _tensor_to_cudf_series(l_orderkey),
            "o_orderdate_day": _tensor_to_cudf_series(o_orderdate_day_out),
            "o_shippriority": _tensor_to_cudf_series(o_shippriority),
            "revenue": _tensor_to_cudf_series(revenue),
        }
    )


def _query_core_top(
    l_orderkey: torch.Tensor,
    o_orderdate_day: torch.Tensor,
    o_shippriority: torch.Tensor,
    revenue: torch.Tensor,
    limit_n: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Partition-local top candidate selection on GPU tensors.

    Runs after dask-cuDF global aggregation. It avoids two full stable sorts by
    first selecting the top revenue candidates with GPU topk, then sorting only
    the tiny candidate set by the final SQL ordering.
    """
    n = revenue.numel()
    if n == 0:
        return l_orderkey, o_orderdate_day, o_shippriority, revenue

    k = min(int(limit_n), int(n))
    if k <= 0:
        return l_orderkey[:0], o_orderdate_day[:0], o_shippriority[:0], revenue[:0]

    if n > k:
        selected = torch.topk(revenue, k=k, largest=True, sorted=False).indices
    else:
        selected = torch.arange(n, device=revenue.device, dtype=torch.int64)

    cand_rev = revenue[selected]
    cand_day = o_orderdate_day[selected]
    by_day = torch.argsort(cand_day, descending=False, stable=True)
    by_rev = torch.argsort(cand_rev[by_day], descending=True, stable=True)
    selected = selected[by_day[by_rev]]

    return (
        l_orderkey[selected],
        o_orderdate_day[selected],
        o_shippriority[selected],
        revenue[selected],
    )


def _process_partition_top(df_part: cudf.DataFrame, limit_n: int) -> cudf.DataFrame:
    l_orderkey, o_orderdate_day, o_shippriority, revenue = _query_core_top(
        torch.as_tensor(df_part["l_orderkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_part["o_orderdate_day"].to_cupy(), dtype=torch.int32),
        torch.as_tensor(df_part["o_shippriority"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_part["revenue"].to_cupy(), dtype=torch.float64),
        limit_n,
    )

    return cudf.DataFrame(
        {
            "l_orderkey": _tensor_to_cudf_series(l_orderkey),
            "o_orderdate_day": _tensor_to_cudf_series(o_orderdate_day),
            "o_shippriority": _tensor_to_cudf_series(o_shippriority),
            "revenue": _tensor_to_cudf_series(revenue),
        }
    )


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    mktsegment: str = "BUILDING",
    cutoff_date: str = "1995-03-15",
    limit_n: int = 10,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            l_orderkey,
            sum(l_extendedprice * (1 - l_discount)) AS revenue,
            o_orderdate,
            o_shippriority
        FROM
            customer,
            orders,
            lineitem
        WHERE
            c_mktsegment = 'BUILDING'
            AND c_custkey = o_custkey
            AND l_orderkey = o_orderkey
            AND o_orderdate < CAST('1995-03-15' AS date)
            AND l_shipdate > CAST('1995-03-15' AS date)
        GROUP BY
            l_orderkey,
            o_orderdate,
            o_shippriority
        ORDER BY
            revenue DESC,
            o_orderdate
        LIMIT 10;

    Description:
        Implements TPC-H Q3 using lazy dask-cuDF filters and joins. Each joined
        partition is converted to tensors for partition-local GPU aggregation.
        The core aggregation exploits the orderkey functional dependency to
        reduce grouping work, and the top stage uses topk to avoid full-column
        sorts before the final small materialized ORDER BY / LIMIT. No result or
        input-derived intermediate is cached between calls.

    Params:
        mktsegment (str): customer market segment literal.
        cutoff_date (str): exclusive upper bound for o_orderdate and exclusive
            lower bound for l_shipdate.
        limit_n (int): number of rows to return.
    """
    cutoff_day = int(pd.to_datetime(cutoff_date).timestamp() // 86400)
    cutoff_ts = np.datetime64("1970-01-01", "s") + np.timedelta64(
        cutoff_day * 86400, "s"
    )

    df_customer = tables["customer"][["c_custkey", "c_mktsegment"]]
    df_customer = df_customer[df_customer["c_mktsegment"] == mktsegment][["c_custkey"]]

    df_orders = tables["orders"][
        ["o_orderkey", "o_custkey", "o_orderdate", "o_shippriority"]
    ]
    df_orders = df_orders[df_orders["o_orderdate"] < cutoff_ts]

    df_lineitem = tables["lineitem"][
        ["l_orderkey", "l_extendedprice", "l_discount", "l_shipdate"]
    ]
    df_lineitem = df_lineitem[df_lineitem["l_shipdate"] > cutoff_ts][
        ["l_orderkey", "l_extendedprice", "l_discount"]
    ]

    df_orders_customer = df_orders.merge(
        df_customer,
        left_on="o_custkey",
        right_on="c_custkey",
    )[["o_orderkey", "o_orderdate", "o_shippriority"]]

    df_joined = df_lineitem.merge(
        df_orders_customer,
        left_on="l_orderkey",
        right_on="o_orderkey",
    )[["l_orderkey", "l_extendedprice", "l_discount", "o_orderdate", "o_shippriority"]]

    meta_agg = cudf.DataFrame(
        {
            "l_orderkey": cudf.Series(dtype="int64"),
            "o_orderdate_day": cudf.Series(dtype="int32"),
            "o_shippriority": cudf.Series(dtype="int64"),
            "revenue": cudf.Series(dtype="float64"),
        }
    )

    partials = df_joined.map_partitions(
        _process_partition_agg,
        meta=meta_agg,
    )

    grouped = (
        partials.groupby(["l_orderkey", "o_orderdate_day", "o_shippriority"])["revenue"]
        .sum()
        .reset_index()
    )

    local_top = grouped.map_partitions(
        _process_partition_top,
        limit_n,
        meta=meta_agg,
    )

    candidates = local_top.compute()

    if candidates.shape[0] == 0:
        return cudf.DataFrame(
            {
                "l_orderkey": cudf.Series(dtype="int64"),
                "revenue": cudf.Series(dtype="float64"),
                "o_orderdate": cudf.Series(dtype="datetime64[s]"),
                "o_shippriority": cudf.Series(dtype="int64"),
            }
        )

    candidates = candidates.sort_values(
        ["revenue", "o_orderdate_day"],
        ascending=[False, True],
    ).head(limit_n)

    candidates["o_orderdate"] = (
        candidates["o_orderdate_day"].astype("int64") * 86400
    ).astype("datetime64[s]")

    return candidates[
        ["l_orderkey", "revenue", "o_orderdate", "o_shippriority"]
    ].reset_index(drop=True)
