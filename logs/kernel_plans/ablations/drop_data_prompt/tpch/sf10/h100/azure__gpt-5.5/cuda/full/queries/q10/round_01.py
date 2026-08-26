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
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>

#define BLOCK_SIZE 256

__global__ void q10_dense_revenue_kernel(
    const int64_t* __restrict__ custkey_ptr,
    const double* __restrict__ price_ptr,
    const double* __restrict__ discount_ptr,
    double* __restrict__ revenue_ptr,
    int64_t n_rows,
    int64_t out_size
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_rows) {
        return;
    }

    int64_t key = custkey_ptr[idx];
    if (key >= 0 && key < out_size) {
        double price = price_ptr[idx];
        double disc = discount_ptr[idx];
        double rev = price * (1.0 - disc);
        atomicAdd(revenue_ptr + key, rev);
    }
}

torch::Tensor q10_aggregate_launcher(
    torch::Tensor custkey,
    torch::Tensor price,
    torch::Tensor discount,
    int64_t out_size
) {
    TORCH_CHECK(out_size >= 0, "out_size must be non-negative");

    if (!custkey.is_cuda()) {
        custkey = custkey.cuda();
    }
    if (!price.is_cuda()) {
        price = price.cuda();
    }
    if (!discount.is_cuda()) {
        discount = discount.cuda();
    }

    TORCH_CHECK(custkey.scalar_type() == torch::kInt64, "custkey must be int64");
    TORCH_CHECK(price.scalar_type() == torch::kFloat64, "price must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(custkey.numel() == price.numel(), "custkey and price length mismatch");
    TORCH_CHECK(price.numel() == discount.numel(), "price and discount length mismatch");

    custkey = custkey.contiguous();
    price = price.contiguous();
    discount = discount.contiguous();

    auto out = torch::zeros({out_size}, price.options().dtype(torch::kFloat64));
    int64_t n_rows = price.numel();

    if (n_rows > 0 && out_size > 0) {
        int blocks = static_cast<int>((n_rows + BLOCK_SIZE - 1) / BLOCK_SIZE);
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        q10_dense_revenue_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
            custkey.data_ptr<int64_t>(),
            price.data_ptr<double>(),
            discount.data_ptr<double>(),
            out.data_ptr<double>(),
            n_rows,
            out_size
        );
        cudaError_t err = cudaGetLastError();
        TORCH_CHECK(err == cudaSuccess, cudaGetErrorString(err));
    }

    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q10_aggregate_launcher", &q10_aggregate_launcher, "TPC-H Q10 dense customer revenue aggregate (CUDA)");
}
'''


def _load_cuda() -> Any:
    """Compile the CUDA extension once; all handwritten GPU code lives in _CUDA_SOURCE."""
    tmpdir = tempfile.mkdtemp(prefix="q10_cuda_")
    cu_path = os.path.join(tmpdir, "_q10_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q10_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


_EXT = _load_cuda()


def _query_core(
    c_custkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    output_size: int,
) -> torch.Tensor:
    """
    Runs on GPU in handwritten CUDA.

    The kernel fuses projection and aggregation for the joined Q10 fact rows:
    revenue = l_extendedprice * (1 - l_discount), accumulated into a dense
    customer-key indexed float64 array. This replaces torch.unique plus
    scatter_add with one coalesced CUDA pass over the compact joined rows and
    avoids materializing a per-row revenue tensor.
    """
    return _EXT.q10_aggregate_launcher(
        c_custkey,
        l_extendedprice,
        l_discount,
        int(output_size),
    )


def _empty_result(df_customer: cudf.DataFrame, df_nation: cudf.DataFrame) -> cudf.DataFrame:
    """Build an empty cuDF result with the exact SELECT column order and source dtypes."""
    return cudf.DataFrame(
        {
            "c_custkey": df_customer["c_custkey"].head(0).reset_index(drop=True),
            "c_name": df_customer["c_name"].head(0).reset_index(drop=True),
            "revenue": cudf.Series([], dtype="float64"),
            "c_acctbal": df_customer["c_acctbal"].head(0).reset_index(drop=True),
            "n_name": df_nation["n_name"].head(0).reset_index(drop=True),
            "c_address": df_customer["c_address"].head(0).reset_index(drop=True),
            "c_phone": df_customer["c_phone"].head(0).reset_index(drop=True),
            "c_comment": df_customer["c_comment"].head(0).reset_index(drop=True),
        }
    )


def run_query(
    tables: dict[str, cudf.DataFrame],
    orderdate_lo: str = "1993-10-01",
    orderdate_hi: str = "1994-01-01",
    returnflag_val: str = "R",
    top_n: int = 20,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT c_custkey, c_name,
               sum(l_extendedprice * (1 - l_discount)) AS revenue,
               c_acctbal, n_name, c_address, c_phone, c_comment
        FROM customer, orders, lineitem, nation
        WHERE c_custkey = o_custkey
          AND l_orderkey = o_orderkey
          AND o_orderdate >= CAST('1993-10-01' AS date)
          AND o_orderdate < CAST('1994-01-01' AS date)
          AND l_returnflag = 'R'
          AND c_nationkey = n_nationkey
        GROUP BY c_custkey, c_name, c_acctbal, c_phone, n_name, c_address, c_comment
        ORDER BY revenue DESC
        LIMIT 20;

    Description:
        TPC-H Q10 returned item reporting. cuDF performs relational work that is
        string-heavy or join-oriented: date/returnflag filtering, lineitem-orders
        join, and final dimension lookups. The numeric hot path after the compact
        join runs in handwritten CUDA: one fused GPU kernel computes each row's
        revenue and atomically accumulates directly into a dense customer-key
        revenue array in float64. This removes the reference plan's extra
        revenue-per-row allocation and torch.unique/inverse/scatter_add grouping
        sequence, reducing temporary data and GPU kernel overhead for the
        memory-bound aggregation stage.

    Params:
        tables (dict[str, cudf.DataFrame]): Input TPC-H tables keyed by
            'customer', 'orders', 'lineitem', and 'nation'.
        orderdate_lo (str): Inclusive lower bound for o_orderdate.
        orderdate_hi (str): Exclusive upper bound for o_orderdate.
        returnflag_val (str): Required l_returnflag value.
        top_n (int): Number of highest-revenue customers to return.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]
    df_nation = tables["nation"]

    top_n_int = int(top_n)
    if top_n_int == 0 or len(df_customer) == 0:
        return _empty_result(df_customer, df_nation)

    lo_days = int(pd.to_datetime(orderdate_lo).timestamp() // 86400)
    hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)

    o_days = (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")
    orders_f = df_orders[(o_days >= lo_days) & (o_days < hi_days)][["o_orderkey", "o_custkey"]]

    lineitem_f = df_lineitem[df_lineitem["l_returnflag"] == returnflag_val][
        ["l_orderkey", "l_extendedprice", "l_discount"]
    ]

    joined = lineitem_f.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")
    if len(joined) == 0:
        return _empty_result(df_customer, df_nation)

    max_custkey = int(df_customer["c_custkey"].max())
    output_size = max_custkey + 1
    if output_size <= 0:
        return _empty_result(df_customer, df_nation)

    custkey_t = torch.as_tensor(joined["o_custkey"].to_cupy(), dtype=torch.int64)
    price_t = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64)
    discount_t = torch.as_tensor(joined["l_discount"].to_cupy(), dtype=torch.float64)

    revenue_dense = _query_core(custkey_t, price_t, discount_t, output_size)

    nonzero_keys = torch.nonzero(revenue_dense != 0.0, as_tuple=False).flatten()
    group_count = int(nonzero_keys.numel())
    if group_count == 0:
        return _empty_result(df_customer, df_nation)

    k = min(top_n_int, group_count)
    revenue_vals = revenue_dense[nonzero_keys]
    top_rev, top_pos = torch.topk(revenue_vals, k, largest=True, sorted=True)
    top_keys = nonzero_keys[top_pos].to(torch.int64)

    agg_df = cudf.DataFrame(
        {
            "c_custkey": top_keys,
            "revenue": top_rev,
        }
    )

    cust_cols = df_customer[
        ["c_custkey", "c_name", "c_acctbal", "c_phone", "c_address", "c_comment", "c_nationkey"]
    ]
    agg_df = agg_df.merge(cust_cols, on="c_custkey")
    agg_df = agg_df.merge(
        df_nation[["n_nationkey", "n_name"]],
        left_on="c_nationkey",
        right_on="n_nationkey",
    )

    agg_df = agg_df.sort_values("revenue", ascending=False).head(top_n_int)

    return cudf.DataFrame(
        {
            "c_custkey": agg_df["c_custkey"].reset_index(drop=True),
            "c_name": agg_df["c_name"].reset_index(drop=True),
            "revenue": agg_df["revenue"].reset_index(drop=True),
            "c_acctbal": agg_df["c_acctbal"].reset_index(drop=True),
            "n_name": agg_df["n_name"].reset_index(drop=True),
            "c_address": agg_df["c_address"].reset_index(drop=True),
            "c_phone": agg_df["c_phone"].reset_index(drop=True),
            "c_comment": agg_df["c_comment"].reset_index(drop=True),
        }
    )
