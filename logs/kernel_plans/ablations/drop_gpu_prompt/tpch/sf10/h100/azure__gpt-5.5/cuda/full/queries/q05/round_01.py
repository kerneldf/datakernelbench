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
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cstdint>

#define BLOCK_SIZE 256
#define MAX_GROUPS 128

__global__ void q5_group_revenue_kernel(
    const int64_t* __restrict__ nation_id_ptr,
    const double* __restrict__ price_ptr,
    const double* __restrict__ discount_ptr,
    double* __restrict__ out_ptr,
    int64_t n_elements,
    int32_t num_groups
) {
    __shared__ double group_sum[MAX_GROUPS];

    for (int g = threadIdx.x; g < num_groups; g += blockDim.x) {
        group_sum[g] = 0.0;
    }
    __syncthreads();

    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_elements) {
        int64_t gid64 = nation_id_ptr[idx];
        if (gid64 >= 0 && gid64 < num_groups) {
            double rev = price_ptr[idx] * (1.0 - discount_ptr[idx]);
            atomicAdd(&group_sum[static_cast<int>(gid64)], rev);
        }
    }
    __syncthreads();

    for (int g = threadIdx.x; g < num_groups; g += blockDim.x) {
        double v = group_sum[g];
        if (v != 0.0) {
            atomicAdd(&out_ptr[g], v);
        }
    }
}

torch::Tensor q5_aggregate_launcher(
    torch::Tensor nation_id,
    torch::Tensor price,
    torch::Tensor discount,
    int64_t num_nations
) {
    TORCH_CHECK(num_nations >= 0, "num_nations must be non-negative");
    TORCH_CHECK(num_nations <= MAX_GROUPS, "num_nations exceeds MAX_GROUPS");
    TORCH_CHECK(nation_id.is_cuda(), "nation_id must be a CUDA tensor");
    TORCH_CHECK(price.is_cuda(), "price must be a CUDA tensor");
    TORCH_CHECK(discount.is_cuda(), "discount must be a CUDA tensor");
    TORCH_CHECK(nation_id.scalar_type() == torch::kInt64, "nation_id must be int64");
    TORCH_CHECK(price.scalar_type() == torch::kFloat64, "price must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(nation_id.numel() == price.numel(), "nation_id and price length mismatch");
    TORCH_CHECK(discount.numel() == price.numel(), "discount and price length mismatch");

    c10::cuda::CUDAGuard device_guard(price.device());

    nation_id = nation_id.contiguous();
    price = price.contiguous();
    discount = discount.contiguous();

    auto out = torch::zeros({num_nations}, price.options().dtype(torch::kFloat64));
    int64_t n = price.numel();

    if (n == 0 || num_nations == 0) {
        return out;
    }

    int blocks = static_cast<int>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    q5_group_revenue_kernel<<<blocks, BLOCK_SIZE, 0, at::cuda::getCurrentCUDAStream()>>>(
        nation_id.data_ptr<int64_t>(),
        price.data_ptr<double>(),
        discount.data_ptr<double>(),
        out.data_ptr<double>(),
        n,
        static_cast<int32_t>(num_nations)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q5_aggregate_launcher", &q5_aggregate_launcher, "TPC-H Q5 grouped revenue aggregation (CUDA)");
}
'''


def _load_cuda() -> Any:
    """Compile the hand-written CUDA extension from an in-module source string."""
    tmpdir = tempfile.mkdtemp(prefix="q5_cuda_")
    cu_path = os.path.join(tmpdir, "_q5_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q5_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


_EXT = _load_cuda()


def _query_core(
    nation_id: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    num_nations: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Runs the numeric hot path on GPU in a custom CUDA kernel.

    The kernel performs a single coalesced pass over compact post-join rows and
    accumulates revenue into small per-nation groups using shared-memory block
    aggregation plus one global atomic per populated group per block. This avoids
    the PyTorch eager temporary for `price * (1 - discount)` and avoids
    row-level global atomics/scatter_add.
    """
    revenue = _EXT.q5_aggregate_launcher(
        nation_id,
        l_extendedprice,
        l_discount,
        int(num_nations),
    )
    order = torch.argsort(revenue, descending=True)
    nation_ids = torch.arange(int(num_nations), dtype=torch.int64, device=revenue.device)
    return nation_ids.index_select(0, order), revenue.index_select(0, order)


def run_query(
    tables: dict[str, cudf.DataFrame],
    region_name: str = "ASIA",
    orderdate_lo: str = "1994-01-01",
    orderdate_hi: str = "1995-01-01",
) -> cudf.DataFrame:
    """
    SQL: SELECT n_name, sum(l_extendedprice * (1 - l_discount)) AS revenue
         FROM customer, orders, lineitem, supplier, nation, region
         WHERE c_custkey = o_custkey AND l_orderkey = o_orderkey
           AND l_suppkey = s_suppkey AND c_nationkey = s_nationkey
           AND s_nationkey = n_nationkey AND n_regionkey = r_regionkey
           AND r_name = 'ASIA'
           AND o_orderdate >= DATE '1994-01-01'
           AND o_orderdate <  DATE '1995-01-01'
         GROUP BY n_name ORDER BY revenue DESC;

    Description: TPC-H Q5 — local supplier volume for a region over one year.
      cuDF performs string filtering, date filtering, and relational joins,
      with region/nation filters pushed into customer and supplier before the
      large lineitem join to reduce intermediate rows. The final numeric
      projection and GROUP BY sum run in a fused hand-written CUDA kernel,
      which is faster for the memory-bound aggregation because it makes one
      pass over the compact joined columns and avoids PyTorch eager temporaries.

    Params:
      region_name (str): region to filter on.
      orderdate_lo (str): inclusive lower bound on order date.
      orderdate_hi (str): exclusive upper bound on order date.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]
    df_region = tables["region"]

    lo_days = int(pd.to_datetime(orderdate_lo).timestamp() // 86400)
    hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)

    region_f = df_region[df_region["r_name"] == region_name]
    nation_f = df_nation.merge(
        region_f[["r_regionkey"]],
        left_on="n_regionkey",
        right_on="r_regionkey",
    )

    nations_unique = (
        nation_f[["n_nationkey", "n_name"]]
        .drop_duplicates()
        .sort_values("n_nationkey")
        .reset_index(drop=True)
    )
    num_nations = int(len(nations_unique))
    nations_unique["nation_id"] = cudf.Series(range(num_nations), dtype="int64")

    if num_nations == 0:
        return cudf.DataFrame(
            {
                "n_name": nations_unique["n_name"],
                "revenue": cudf.Series([], dtype="float64"),
            }
        )

    customer_f = df_customer[["c_custkey", "c_nationkey"]].merge(
        nations_unique[["n_nationkey", "nation_id"]],
        left_on="c_nationkey",
        right_on="n_nationkey",
    )
    customer_f = customer_f[["c_custkey", "nation_id"]].rename(
        columns={"nation_id": "c_nation_id"}
    )

    supplier_f = df_supplier[["s_suppkey", "s_nationkey"]].merge(
        nations_unique[["n_nationkey", "nation_id"]],
        left_on="s_nationkey",
        right_on="n_nationkey",
    )
    supplier_f = supplier_f[["s_suppkey", "nation_id"]].rename(
        columns={"nation_id": "s_nation_id"}
    )

    orderdate_days = (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")
    orders_mask = (orderdate_days >= lo_days) & (orderdate_days < hi_days)
    orders_f = df_orders.loc[orders_mask, ["o_orderkey", "o_custkey"]]

    co = orders_f.merge(
        customer_f,
        left_on="o_custkey",
        right_on="c_custkey",
    )
    co = co[["o_orderkey", "c_nation_id"]]

    col = co.merge(
        df_lineitem[["l_orderkey", "l_suppkey", "l_extendedprice", "l_discount"]],
        left_on="o_orderkey",
        right_on="l_orderkey",
    )
    col = col[["l_suppkey", "c_nation_id", "l_extendedprice", "l_discount"]]

    joined = col.merge(
        supplier_f,
        left_on="l_suppkey",
        right_on="s_suppkey",
    )
    final_df = joined[joined["c_nation_id"] == joined["s_nation_id"]]

    nation_ids_t, revenue_t = _query_core(
        torch.as_tensor(final_df["s_nation_id"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(final_df["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(final_df["l_discount"].to_cupy(), dtype=torch.float64),
        num_nations,
    )

    result = cudf.DataFrame(
        {
            "rank": cudf.Series(range(num_nations), dtype="int64"),
            "nation_id": cudf.Series(nation_ids_t, dtype="int64"),
            "revenue": cudf.Series(revenue_t, dtype="float64"),
        }
    )
    result = result.merge(
        nations_unique[["nation_id", "n_name"]],
        on="nation_id",
    )
    result = result.sort_values("rank").reset_index(drop=True)

    return cudf.DataFrame(
        {
            "n_name": result["n_name"],
            "revenue": result["revenue"],
        }
    )
