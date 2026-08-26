import os
import tempfile
from typing import Any

import cudf
import dask_cudf
import pandas as pd
import torch
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cstdint>

#define BLOCK_SIZE 256

__global__ void q10_revenue_kernel(
    const double* __restrict__ price_ptr,
    const double* __restrict__ discount_ptr,
    double* __restrict__ out_ptr,
    int64_t n_elements
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;

    for (; idx < n_elements; idx += stride) {
        double price = price_ptr[idx];
        double disc = discount_ptr[idx];
        out_ptr[idx] = price * (1.0 - disc);
    }
}

torch::Tensor q10_revenue_launcher(
    torch::Tensor extendedprice,
    torch::Tensor discount
) {
    TORCH_CHECK(extendedprice.is_cuda(), "extendedprice must be a CUDA tensor");
    TORCH_CHECK(discount.is_cuda(), "discount must be a CUDA tensor");
    TORCH_CHECK(extendedprice.scalar_type() == torch::kFloat64, "extendedprice must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(extendedprice.numel() == discount.numel(), "extendedprice and discount length mismatch");
    TORCH_CHECK(extendedprice.device() == discount.device(), "extendedprice and discount must be on same device");

    extendedprice = extendedprice.contiguous();
    discount = discount.contiguous();

    int64_t n = extendedprice.numel();
    auto out = torch::empty({n}, extendedprice.options().dtype(torch::kFloat64));
    if (n == 0) {
        return out;
    }

    int dev = extendedprice.get_device();
    cudaDeviceProp* prop = at::cuda::getDeviceProperties(dev);
    int64_t needed_blocks_64 = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    int max_blocks = prop->multiProcessorCount * 16;
    int blocks = static_cast<int>(needed_blocks_64 < max_blocks ? needed_blocks_64 : max_blocks);
    if (blocks < 1) {
        blocks = 1;
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);
    q10_revenue_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
        extendedprice.data_ptr<double>(),
        discount.data_ptr<double>(),
        out.data_ptr<double>(),
        n
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q10_revenue_launcher", &q10_revenue_launcher, "TPC-H Q10 revenue projection (CUDA)");
}
'''


_EXT: Any = None


def _load_cuda() -> Any:
    """Compile the CUDA extension from embedded source on each importing worker."""
    tmpdir = tempfile.mkdtemp(prefix="q10_cuda_v2_")
    cu_path = os.path.join(tmpdir, "_q10_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)

    return load(
        name="q10_cuda_ext_v2",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


def _get_ext() -> Any:
    """Lazily load compiled CUDA kernels; this caches only code, never query data."""
    global _EXT
    if _EXT is None:
        _EXT = _load_cuda()
    return _EXT


def _query_core_revenue(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
) -> torch.Tensor:
    """
    GPU tensor path: a hand-written CUDA kernel computes
    l_extendedprice * (1 - l_discount) in one coalesced pass.

    This avoids PyTorch expression temporaries in the partition hot path while
    preserving float64 arithmetic used by the reference plan.
    """
    return _get_ext().q10_revenue_launcher(l_extendedprice, l_discount)


def _process_partition_revenue_by_customer(df_part: cudf.DataFrame) -> cudf.DataFrame:
    """
    Partition cuDF + CUDA stage.

    Input is one dask-cuDF partition after the orders-lineitem join. The CUDA
    kernel projects per-row revenue on GPU tensors, and cuDF performs a compact
    partition-local GROUP BY on the integer customer key only. Delaying the
    string/customer/nation dimension join until after global top-k removes the
    expensive string-bearing groupby from the large joined fact stream.
    """
    df_work = df_part.reset_index(drop=True)

    revenue = _query_core_revenue(
        torch.as_tensor(df_work["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_work["l_discount"].to_cupy(), dtype=torch.float64),
    )

    df_out = cudf.DataFrame(
        {
            "c_custkey": df_work["c_custkey"],
            "revenue": cudf.Series(revenue),
        }
    )
    return df_out.groupby(["c_custkey"], dropna=False, as_index=False).agg({"revenue": "sum"})


def _empty_result() -> cudf.DataFrame:
    """Create an empty result with the required output columns and dtypes."""
    return cudf.DataFrame(
        {
            "c_custkey": cudf.Series(dtype="int64"),
            "c_name": cudf.Series(dtype="object"),
            "revenue": cudf.Series(dtype="float64"),
            "c_acctbal": cudf.Series(dtype="float64"),
            "n_name": cudf.Series(dtype="object"),
            "c_address": cudf.Series(dtype="object"),
            "c_phone": cudf.Series(dtype="object"),
            "c_comment": cudf.Series(dtype="object"),
        }
    )


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    start_date: str = "1993-10-01",
    end_date: str = "1994-01-01",
    returnflag: str = "R",
    result_limit: int = 20,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            c_custkey,
            c_name,
            sum(l_extendedprice * (1 - l_discount)) AS revenue,
            c_acctbal,
            n_name,
            c_address,
            c_phone,
            c_comment
        FROM
            customer,
            orders,
            lineitem,
            nation
        WHERE
            c_custkey = o_custkey
            AND l_orderkey = o_orderkey
            AND o_orderdate >= CAST('1993-10-01' AS date)
            AND o_orderdate < CAST('1994-01-01' AS date)
            AND l_returnflag = 'R'
            AND c_nationkey = n_nationkey
        GROUP BY
            c_custkey,
            c_name,
            c_acctbal,
            c_phone,
            n_name,
            c_address,
            c_comment
        ORDER BY
            revenue DESC
        LIMIT 20;

    Description:
        Implements TPC-H Q10 returned-customer revenue.

        dask-cuDF performs lazy column pruning, the return-flag filter, the
        orders date filter, and the orders-lineitem join. The large fact stream
        is then reduced partition-locally by a top-level map_partitions callable:
        CUDA computes per-row revenue in one fused projection kernel, and cuDF
        groups only by integer customer key. A final dask-cuDF reduce computes
        global revenue per customer and materializes only that compact result.
        The top revenue customer keys are then used to filter the customer table
        and join nation/customer descriptive columns for the final SELECT list.

        This is faster than grouping the large joined stream by multiple string
        columns: expensive customer/nation strings are joined only for the small
        top-k key set, while the memory-bound numeric projection is handled by a
        coalesced hand-written CUDA kernel.

    Params:
        start_date (str): inclusive lower bound for o_orderdate.
        end_date (str): exclusive upper bound for o_orderdate.
        returnflag (str): required l_returnflag value.
        result_limit (int): number of rows to return after revenue-desc ordering.
    """
    epoch = pd.Timestamp("1970-01-01")
    start_day = int((pd.to_datetime(start_date) - epoch) // pd.Timedelta(days=1))
    end_day = int((pd.to_datetime(end_date) - epoch) // pd.Timedelta(days=1))
    start_ts = epoch + pd.Timedelta(days=start_day)
    end_ts = epoch + pd.Timedelta(days=end_day)

    output_cols = [
        "c_custkey",
        "c_name",
        "revenue",
        "c_acctbal",
        "n_name",
        "c_address",
        "c_phone",
        "c_comment",
    ]

    if result_limit <= 0:
        return _empty_result().head(0)

    df_orders = tables["orders"][["o_orderkey", "o_custkey", "o_orderdate"]]
    df_orders = df_orders[
        (df_orders["o_orderdate"] >= start_ts) & (df_orders["o_orderdate"] < end_ts)
    ][["o_orderkey", "o_custkey"]]

    df_lineitem = tables["lineitem"][
        ["l_orderkey", "l_returnflag", "l_extendedprice", "l_discount"]
    ]
    df_lineitem = df_lineitem[df_lineitem["l_returnflag"] == returnflag][
        ["l_orderkey", "l_extendedprice", "l_discount"]
    ]

    df_fact = df_orders.merge(
        df_lineitem,
        left_on="o_orderkey",
        right_on="l_orderkey",
    )[
        ["o_custkey", "l_extendedprice", "l_discount"]
    ].rename(columns={"o_custkey": "c_custkey"})

    meta_partial = cudf.DataFrame(
        {
            "c_custkey": cudf.Series(dtype="int64"),
            "revenue": cudf.Series(dtype="float64"),
        }
    )

    partials = df_fact.map_partitions(
        _process_partition_revenue_by_customer,
        meta=meta_partial,
    )

    revenue_by_customer = (
        partials.groupby(["c_custkey"])["revenue"].sum().compute().reset_index()
    )

    if len(revenue_by_customer) == 0:
        return _empty_result().head(0)

    top_revenue = revenue_by_customer.sort_values(
        "revenue", ascending=False
    ).head(result_limit)

    top_keys = tuple(int(x) for x in top_revenue["c_custkey"].to_pandas().tolist())
    if len(top_keys) == 0:
        return _empty_result().head(0)

    df_customer = tables["customer"][
        [
            "c_custkey",
            "c_name",
            "c_acctbal",
            "c_nationkey",
            "c_address",
            "c_phone",
            "c_comment",
        ]
    ]
    df_customer = df_customer[df_customer["c_custkey"].isin(top_keys)]

    df_nation = tables["nation"][["n_nationkey", "n_name"]]

    dims = df_customer.merge(
        df_nation,
        left_on="c_nationkey",
        right_on="n_nationkey",
    )[
        [
            "c_custkey",
            "c_name",
            "c_acctbal",
            "c_phone",
            "n_name",
            "c_address",
            "c_comment",
        ]
    ].compute()

    result = top_revenue.merge(dims, on="c_custkey", how="inner")
    result = result.sort_values("revenue", ascending=False).head(result_limit)
    result = result[output_cols].reset_index(drop=True)

    return result
