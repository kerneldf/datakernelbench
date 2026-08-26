import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <iostream>

#define MAX_GROUPS 64
#define BLOCK_SIZE 1024

__global__ void q8_kernel(
    const int64_t* __restrict__ inv,
    const double* __restrict__ price,
    const double* __restrict__ discount,
    const uint8_t* __restrict__ is_brazil,
    double* __restrict__ sum_total,
    double* __restrict__ sum_brazil,
    int64_t n_elements,
    int num_groups
) {
    __shared__ double s_sum_total[MAX_GROUPS];
    __shared__ double s_sum_brazil[MAX_GROUPS];

    // Initialize shared memory
    for (int i = threadIdx.x; i < num_groups; i += blockDim.x) {
        s_sum_total[i] = 0.0;
        s_sum_brazil[i] = 0.0;
    }
    __syncthreads();

    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Grid-stride loop
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    
    for (int64_t i = idx; i < n_elements; i += stride) {
        int64_t gid = inv[i];
        if (gid >= 0 && gid < num_groups) {
            double vol = price[i] * (1.0 - discount[i]);
            // Shared memory atomics are faster than global for repeated group hits within a block
            atomicAdd(&s_sum_total[gid], vol);
            if (is_brazil[i]) {
                atomicAdd(&s_sum_brazil[gid], vol);
            }
        }
    }
    __syncthreads();

    // Write block results to global memory
    if (threadIdx.x < num_groups) {
        atomicAdd(&sum_total[threadIdx.x], s_sum_total[threadIdx.x]);
        atomicAdd(&sum_brazil[threadIdx.x], s_sum_brazil[threadIdx.x]);
    }
}

std::vector<torch::Tensor> q8_launcher(
    torch::Tensor inv,
    torch::Tensor price,
    torch::Tensor discount,
    torch::Tensor is_brazil,
    int num_groups
) {
    TORCH_CHECK(inv.scalar_type() == torch::kInt64, "inv must be int64");
    TORCH_CHECK(price.scalar_type() == torch::kFloat64, "price must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(is_brazil.scalar_type() == torch::kByte, "is_brazil must be Byte (uint8)");
    TORCH_CHECK(num_groups <= MAX_GROUPS, "num_groups exceeds MAX_GROUPS");

    int64_t n = inv.numel();
    if (n == 0) {
        return {torch::zeros({num_groups}, torch::kFloat64), torch::zeros({num_groups}, torch::kFloat64)};
    }

    // Ensure CUDA and contiguous
    inv = inv.cuda().contiguous();
    price = price.cuda().contiguous();
    discount = discount.cuda().contiguous();
    is_brazil = is_brazil.cuda().contiguous();

    auto opts = price.options();
    auto sum_total = torch::zeros({num_groups}, opts);
    auto sum_brazil = torch::zeros({num_groups}, opts);

    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    // Cap blocks to avoid launch overhead on small data, but for 60M rows we want many blocks
    // H100 has many SMs, so let's use enough to saturate.
    // A safe upper bound for blocks is often SM count * some factor, but dynamic is fine.
    // Let's just use calculated blocks.
    
    q8_kernel<<<blocks, BLOCK_SIZE>>>(
        inv.data_ptr<int64_t>(),
        price.data_ptr<double>(),
        discount.data_ptr<double>(),
        is_brazil.data_ptr<uint8_t>(),
        sum_total.data_ptr<double>(),
        sum_brazil.data_ptr<double>(),
        n,
        num_groups
    );

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(err));
    }

    return {sum_total, sum_brazil};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q8_launcher", &q8_launcher, "TPC-H Q8 Aggregation (CUDA)");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q8_cuda_")
    cu_path = os.path.join(tmpdir, "_q8_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    
    # H100 is sm_90
    return load(
        name="q8_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )

_EXT = _load_cuda()

def _launch_q8(
    inv: torch.Tensor,
    price: torch.Tensor,
    discount: torch.Tensor,
    is_brazil: torch.Tensor,
    num_groups: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    sum_total, sum_brazil = _EXT.q8_launcher(inv, price, discount, is_brazil, num_groups)
    return sum_total, sum_brazil

def run_query(
    tables: dict[str, cudf.DataFrame],
    region_name: str = "AMERICA",
    part_type: str = "ECONOMY ANODIZED STEEL",
    nation_name: str = "BRAZIL",
    orderdate_lo: str = "1995-01-01",
    orderdate_hi: str = "1996-12-31",
) -> cudf.DataFrame:
    """
    SQL: SELECT o_year, sum(CASE WHEN nation='BRAZIL' THEN volume ELSE 0 END)/sum(volume) AS mkt_share
         FROM (SELECT extract(year FROM o_orderdate) AS o_year,
                      l_extendedprice*(1-l_discount) AS volume,
                      n2.n_name AS nation
               FROM part, supplier, lineitem, orders, customer, nation n1, nation n2, region
               WHERE p_partkey=l_partkey AND s_suppkey=l_suppkey AND l_orderkey=o_orderkey
                 AND o_custkey=c_custkey AND c_nationkey=n1.n_nationkey
                 AND n1.n_regionkey=r_regionkey AND r_name='AMERICA'
                 AND s_nationkey=n2.n_nationkey
                 AND o_orderdate BETWEEN DATE '1995-01-01' AND DATE '1996-12-31'
                 AND p_type='ECONOMY ANODIZED STEEL') AS all_nations
         GROUP BY o_year ORDER BY o_year;
    Description: TPC-H Q8 — market share of a given nation within a region for a specific part type over two years.
                 Optimized with fused CUDA kernel for aggregation (volume calculation + conditional sum + group sum).
                 cuDF handles joins/filters; CUDA handles the hot aggregation path.
    Params:
        region_name (str): region filter for customer's nation.
        part_type (str): part type filter.
        nation_name (str): nation whose market share is computed (supplier nation).
        orderdate_lo (str): order date lower bound (inclusive).
        orderdate_hi (str): order date upper bound (inclusive).
    """
    df_part = tables["part"]
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_customer = tables["customer"]
    df_nation = tables["nation"]
    df_region = tables["region"]

    # Date bounds as epoch-day int32
    lo_days = int(pd.to_datetime(orderdate_lo).timestamp() // 86400)
    hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)

    # Filter region -> nation n1 (customer side)
    region_f = df_region[df_region["r_name"] == region_name][["r_regionkey"]]
    n1 = df_nation.merge(region_f, left_on="n_regionkey", right_on="r_regionkey")[
        ["n_nationkey"]
    ].rename(columns={"n_nationkey": "n1_nationkey"})

    # Customers in that region
    cust_r = df_customer.merge(n1, left_on="c_nationkey", right_on="n1_nationkey")[
        ["c_custkey"]
    ]

    # Filter orders by date range
    o_days = (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")
    orders_f = df_orders[(o_days >= lo_days) & (o_days <= hi_days)][
        ["o_orderkey", "o_custkey", "o_orderdate"]
    ]
    # Orders by customers in region
    orders_f = orders_f.merge(cust_r, left_on="o_custkey", right_on="c_custkey")[
        ["o_orderkey", "o_orderdate"]
    ]

    # Filter part by type
    part_f = df_part[df_part["p_type"] == part_type][["p_partkey"]]

    # Lineitem joined with part (filter by p_partkey)
    li = df_lineitem.merge(part_f, left_on="l_partkey", right_on="p_partkey")[
        ["l_orderkey", "l_suppkey", "l_extendedprice", "l_discount"]
    ]

    # Join lineitem with filtered orders
    li = li.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")[
        ["l_suppkey", "l_extendedprice", "l_discount", "o_orderdate"]
    ]

    # Join supplier -> nation n2 to get supplier nation name
    sup_n2 = df_supplier.merge(
        df_nation, left_on="s_nationkey", right_on="n_nationkey"
    )[["s_suppkey", "n_name"]]

    li = li.merge(sup_n2, left_on="l_suppkey", right_on="s_suppkey")[
        ["l_extendedprice", "l_discount", "o_orderdate", "n_name"]
    ]

    # Build tensors
    # o_year for grouping
    o_year_series = (li["o_orderdate"].dt.year).astype("int32")
    o_year_t = torch.as_tensor(o_year_series.to_cupy(), dtype=torch.int32)
    
    # Price and discount for volume calculation in kernel
    price_t = torch.as_tensor(li["l_extendedprice"].to_cupy(), dtype=torch.float64)
    disc_t = torch.as_tensor(li["l_discount"].to_cupy(), dtype=torch.float64)
    
    # Boolean mask for Brazil - convert to uint8 (Byte) for CUDA kernel
    is_brazil_t = torch.as_tensor(
        (li["n_name"] == nation_name).astype("bool").to_cupy(),
        dtype=torch.uint8
    )

    # Identify groups (unique years)
    # torch.unique returns sorted unique values, which matches the ORDER BY requirement
    unique_years, inv = torch.unique(o_year_t, return_inverse=True)
    num_groups = unique_years.shape[0]

    # Launch fused CUDA kernel
    # Computes sum_total and sum_brazil for each group index
    sum_total, sum_brazil = _launch_q8(inv, price_t, disc_t, is_brazil_t, num_groups)

    # Compute market share
    # Avoid division by zero
    mkt_share = torch.where(sum_total > 0, sum_brazil / sum_total, torch.zeros_like(sum_total))

    # unique_years is already sorted ascending
    return cudf.DataFrame({
        "o_year": unique_years,
        "mkt_share": mkt_share,
    })
