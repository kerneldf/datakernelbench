import os
import tempfile
from typing import Any

import cudf
import pandas as pd
import torch
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 256

__global__ void q3_revenue_kernel(
    const double* __restrict__ price,
    const double* __restrict__ discount,
    double* __restrict__ revenue,
    int64_t n
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        revenue[idx] = price[idx] * (1.0 - discount[idx]);
    }
}

torch::Tensor q3_revenue_launcher(torch::Tensor price, torch::Tensor discount) {
    TORCH_CHECK(price.scalar_type() == torch::kFloat64, "price must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(price.numel() == discount.numel(), "price and discount length mismatch");

    if (!price.is_cuda()) price = price.cuda();
    if (!discount.is_cuda()) discount = discount.cuda();

    price = price.contiguous();
    discount = discount.contiguous();

    auto out = torch::empty({price.numel()}, price.options().dtype(torch::kFloat64));
    int64_t n = price.numel();

    if (n > 0) {
        int blocks = static_cast<int>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        q3_revenue_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
            price.data_ptr<double>(),
            discount.data_ptr<double>(),
            out.data_ptr<double>(),
            n
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q3_revenue_launcher", &q3_revenue_launcher, "TPC-H Q3 revenue projection (CUDA)");
}
'''


def _load_cuda() -> Any:
    """Compile the embedded CUDA projection kernel.

    The hand-written CUDA kernel runs the row-wise decimal expression
    l_extendedprice * (1 - l_discount) on GPU in one coalesced pass.  cuDF still
    performs joins and groupby/sort because those are highly optimized library
    primitives for variable-cardinality relational work.
    """
    tmpdir = tempfile.mkdtemp(prefix="q3_cuda_")
    cu_path = os.path.join(tmpdir, "_q3_kernel.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)

    return load(
        name="q3_cuda_ext_v2",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


_EXT = _load_cuda()


def _empty_result() -> cudf.DataFrame:
    """Return an empty cuDF result with the exact SQL output schema."""
    return cudf.DataFrame(
        {
            "l_orderkey": cudf.Series([], dtype="int64"),
            "revenue": cudf.Series([], dtype="float64"),
            "o_orderdate": cudf.Series([], dtype="datetime64[s]"),
            "o_shippriority": cudf.Series([], dtype="int32"),
        }
    )


def _cuda_revenue(price: cudf.Series, discount: cudf.Series) -> torch.Tensor:
    """Compute revenue on GPU with the compiled CUDA kernel.

    cuDF columns expose device memory through CuPy; torch wraps those buffers
    without host copies, then the CUDA extension writes one float64 revenue value
    per surviving lineitem row.  This fuses the arithmetic expression into one
    lightweight kernel and avoids intermediate Python/Torch expression kernels.
    """
    price_t = torch.as_tensor(price.to_cupy(), dtype=torch.float64)
    discount_t = torch.as_tensor(discount.to_cupy(), dtype=torch.float64)
    return _EXT.q3_revenue_launcher(price_t, discount_t)


def run_query(
    tables: dict[str, cudf.DataFrame],
    mktsegment: str = "BUILDING",
    orderdate_hi: str = "1995-03-15",
    shipdate_lo: str = "1995-03-15",
    top_n: int = 10,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT l_orderkey,
               sum(l_extendedprice * (1 - l_discount)) AS revenue,
               o_orderdate,
               o_shippriority
        FROM customer, orders, lineitem
        WHERE c_mktsegment = 'BUILDING'
          AND c_custkey = o_custkey
          AND l_orderkey = o_orderkey
          AND o_orderdate < CAST('1995-03-15' AS date)
          AND l_shipdate > CAST('1995-03-15' AS date)
        GROUP BY l_orderkey, o_orderdate, o_shippriority
        ORDER BY revenue DESC, o_orderdate
        LIMIT 10;

    Description:
        TPC-H Q3 - Shipping Priority.  cuDF performs string filtering, date
        predicate pushdown, joins, groupby aggregation, and final ordering on
        GPU.  The row-wise revenue projection over the filtered lineitem rows is
        computed by a hand-written CUDA kernel in one coalesced pass using
        float64 arithmetic.  Compared with the reference Torch plan, this avoids
        materializing a large joined table before applying date predicates and
        replaces Torch unique/scatter/sort grouping with cuDF's optimized GPU
        groupby on a compact per-order revenue table.

    Params:
        tables (dict[str, cudf.DataFrame]): Input TPC-H tables keyed by name.
        mktsegment (str): Customer market segment filter.
        orderdate_hi (str): Exclusive upper bound on o_orderdate.
        shipdate_lo (str): Exclusive lower bound on l_shipdate.
        top_n (int): LIMIT value.
    """
    if int(top_n) <= 0:
        return _empty_result()

    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    orderdate_hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)

    cust_f = df_customer[df_customer["c_mktsegment"] == mktsegment][["c_custkey"]]
    if len(cust_f) == 0:
        return _empty_result()

    o_orderdate_days = (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")
    orders_f = df_orders.loc[
        o_orderdate_days < orderdate_hi_days,
        ["o_orderkey", "o_custkey", "o_orderdate", "o_shippriority"],
    ]
    if len(orders_f) == 0:
        return _empty_result()

    co = cust_f.merge(orders_f, left_on="c_custkey", right_on="o_custkey")
    if len(co) == 0:
        return _empty_result()

    l_shipdate_days = (df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")
    li = df_lineitem.loc[
        l_shipdate_days > shipdate_lo_days,
        ["l_orderkey", "l_extendedprice", "l_discount"],
    ]
    if len(li) == 0:
        return _empty_result()

    revenue_t = _cuda_revenue(li["l_extendedprice"], li["l_discount"])

    li_rev = cudf.DataFrame(
        {
            "l_orderkey": li["l_orderkey"].astype("int64"),
            "revenue": revenue_t,
        }
    )

    li_g = li_rev.groupby("l_orderkey", as_index=False).agg({"revenue": "sum"})
    if len(li_g) == 0:
        return _empty_result()

    joined = co.merge(li_g, left_on="o_orderkey", right_on="l_orderkey")
    if len(joined) == 0:
        return _empty_result()

    joined = joined.sort_values(
        ["revenue", "o_orderdate"],
        ascending=[False, True],
    ).head(int(top_n))

    return cudf.DataFrame(
        {
            "l_orderkey": joined["l_orderkey"].astype("int64"),
            "revenue": joined["revenue"].astype("float64"),
            "o_orderdate": joined["o_orderdate"].astype("datetime64[s]"),
            "o_shippriority": joined["o_shippriority"].astype("int32"),
        }
    ).reset_index(drop=True)
