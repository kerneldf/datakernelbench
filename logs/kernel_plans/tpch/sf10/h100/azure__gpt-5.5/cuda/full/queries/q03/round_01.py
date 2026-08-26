from __future__ import annotations

import os
import tempfile
from typing import Any

import cupy as cp
import cudf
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

__global__ void q3_revenue_kernel(
    const double* __restrict__ extendedprice_ptr,
    const double* __restrict__ discount_ptr,
    double* __restrict__ revenue_ptr,
    int64_t n_elements
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_elements) {
        revenue_ptr[idx] = extendedprice_ptr[idx] * (1.0 - discount_ptr[idx]);
    }
}

torch::Tensor q3_revenue_launcher(
    torch::Tensor extendedprice,
    torch::Tensor discount
) {
    TORCH_CHECK(extendedprice.is_cuda(), "extendedprice must be a CUDA tensor");
    TORCH_CHECK(discount.is_cuda(), "discount must be a CUDA tensor");
    TORCH_CHECK(extendedprice.scalar_type() == torch::kFloat64, "extendedprice must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(extendedprice.numel() == discount.numel(), "extendedprice and discount must have same length");
    TORCH_CHECK(extendedprice.get_device() == discount.get_device(), "inputs must be on the same CUDA device");

    extendedprice = extendedprice.contiguous();
    discount = discount.contiguous();

    int64_t n = extendedprice.numel();
    auto revenue = torch::empty({n}, extendedprice.options());

    if (n > 0) {
        int blocks = static_cast<int>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
        q3_revenue_kernel<<<blocks, BLOCK_SIZE, 0, at::cuda::getCurrentCUDAStream()>>>(
            extendedprice.data_ptr<double>(),
            discount.data_ptr<double>(),
            revenue.data_ptr<double>(),
            n
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return revenue;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q3_revenue_launcher", &q3_revenue_launcher, "TPC-H Q3 revenue projection (CUDA)");
}
'''


def _load_cuda() -> Any:
    """
    Compile the hand-written CUDA extension from an in-module .cu string.

    The device code runs the memory-bound revenue projection on the GPU with
    coalesced float64 loads/stores. The host module keeps cuDF joins/groupby in
    Python while using this extension for the row-wise arithmetic hot section.
    """
    tmpdir = tempfile.mkdtemp(prefix="q3_cuda_")
    cu_path = os.path.join(tmpdir, "_q3_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q3_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


_EXT: Any = _load_cuda()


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


def _to_torch_float64(series: cudf.Series) -> torch.Tensor:
    """
    Convert a numeric cuDF column to a CUDA torch.float64 tensor.

    This is a zero-copy GPU handoff through CuPy where possible; the CUDA
    extension then consumes the tensor directly without CPU materialization.
    """
    return torch.as_tensor(series.to_cupy(), dtype=torch.float64)


def _query_core(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
) -> torch.Tensor:
    """
    Run the row-wise Q3 revenue projection on the GPU using hand-written CUDA.

    cuDF performs joins/filter prep and later groupby/sort. This CUDA kernel
    fuses the arithmetic expression `l_extendedprice * (1 - l_discount)` into
    one coalesced pass, avoiding PyTorch eager temporaries for the projection.
    """
    return _EXT.q3_revenue_launcher(l_extendedprice, l_discount)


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
        TPC-H Q3 - Shipping Priority. cuDF handles string filtering, date
        predicate pushdown, joins, groupby aggregation, and final ordering.
        The row-wise revenue projection after the join runs in a hand-written
        CUDA kernel over float64 columns. Compared with the reference Torch
        plan, this avoids Torch boolean-mask materialization, multi-column
        torch.unique, and scatter aggregation; predicate pushdown also reduces
        join volume before the CUDA projection and cuDF aggregation.

    Params:
        tables (dict[str, cudf.DataFrame]): Input TPCH tables.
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

    o_orderdate_days = (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")
    orders_mask = o_orderdate_days < orderdate_hi_days
    orders_f = df_orders[orders_mask][["o_orderkey", "o_custkey", "o_shippriority"]].copy()
    orders_f["o_orderdate_days"] = o_orderdate_days[orders_mask]
    orders_f["o_shippriority"] = orders_f["o_shippriority"].astype("int32")

    l_shipdate_days = (df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")
    lineitem_mask = l_shipdate_days > shipdate_lo_days
    lineitem_f = df_lineitem[lineitem_mask][["l_orderkey", "l_extendedprice", "l_discount"]]

    if len(cust_f) == 0 or len(orders_f) == 0 or len(lineitem_f) == 0:
        return _empty_result()

    co = cust_f.merge(orders_f, left_on="c_custkey", right_on="o_custkey", how="inner")
    if len(co) == 0:
        return _empty_result()

    co = co[["o_orderkey", "o_orderdate_days", "o_shippriority"]]

    joined = co.merge(lineitem_f, left_on="o_orderkey", right_on="l_orderkey", how="inner")
    if len(joined) == 0:
        return _empty_result()

    price_t = _to_torch_float64(joined["l_extendedprice"])
    discount_t = _to_torch_float64(joined["l_discount"])
    revenue_t = _query_core(price_t, discount_t)

    torch.cuda.current_stream(device=revenue_t.device).synchronize()

    revenue_cp = cp.from_dlpack(revenue_t)
    work = joined[["l_orderkey", "o_orderdate_days", "o_shippriority"]].copy()
    work["revenue"] = cudf.Series(revenue_cp, index=work.index)

    grouped = (
        work.groupby(["l_orderkey", "o_orderdate_days", "o_shippriority"], sort=False)["revenue"]
        .sum()
        .reset_index()
    )

    if len(grouped) == 0:
        return _empty_result()

    ordered = grouped.sort_values(
        by=["revenue", "o_orderdate_days"],
        ascending=[False, True],
    ).head(int(top_n))

    out = cudf.DataFrame()
    out["l_orderkey"] = ordered["l_orderkey"]
    out["revenue"] = ordered["revenue"]
    out["o_orderdate"] = (ordered["o_orderdate_days"].astype("int64") * 86400).astype("datetime64[s]")
    out["o_shippriority"] = ordered["o_shippriority"].astype("int32")
    return out[["l_orderkey", "revenue", "o_orderdate", "o_shippriority"]].reset_index(drop=True)
