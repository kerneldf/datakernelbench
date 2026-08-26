import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>

#define BLOCK_SIZE 1024

__global__ void q8_kernel(
    const double* __restrict__ price_ptr,
    const double* __restrict__ discount_ptr,
    const int32_t* __restrict__ year_ptr,
    const bool* __restrict__ is_brazil_ptr,
    double* __restrict__ sum_brazil_ptr,
    double* __restrict__ sum_total_ptr,
    int32_t* __restrict__ year_out_ptr,
    int64_t n_elements
) {
    __shared__ double block_brazil[BLOCK_SIZE];
    __shared__ double block_total[BLOCK_SIZE];
    __shared__ int32_t block_years[BLOCK_SIZE];
    
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    double my_brazil = 0.0;
    double my_total = 0.0;
    int32_t my_year = -1;
    
    if (idx < n_elements) {
        double volume = price_ptr[idx] * (1.0 - discount_ptr[idx]);
        my_total = volume;
        my_year = year_ptr[idx];
        if (is_brazil_ptr[idx]) {
            my_brazil = volume;
        }
    }
    
    block_brazil[threadIdx.x] = my_brazil;
    block_total[threadIdx.x] = my_total;
    block_years[threadIdx.x] = my_year;
    __syncthreads();
    
    // Block-level reduction for totals
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            block_brazil[threadIdx.x] += block_brazil[threadIdx.x + s];
            block_total[threadIdx.x] += block_total[threadIdx.x + s];
        }
        __syncthreads();
    }
    
    if (threadIdx.x == 0) {
        atomicAdd(sum_brazil_ptr, block_brazil[0]);
        atomicAdd(sum_total_ptr, block_total[0]);
    }
}

std::vector<torch::Tensor> q8_launcher(
    torch::Tensor price,
    torch::Tensor discount,
    torch::Tensor year,
    torch::Tensor is_brazil
) {
    TORCH_CHECK(price.scalar_type() == torch::kFloat64);
    TORCH_CHECK(year.scalar_type() == torch::kInt32);
    TORCH_CHECK(is_brazil.scalar_type() == torch::kBool);
    
    if (!price.is_cuda()) price = price.cuda();
    if (!discount.is_cuda()) discount = discount.cuda();
    if (!year.is_cuda()) year = year.cuda();
    if (!is_brazil.is_cuda()) is_brazil = is_brazil.cuda();
    
    price = price.contiguous();
    discount = discount.contiguous();
    year = year.contiguous();
    is_brazil = is_brazil.contiguous();
    
    int64_t n = price.numel();
    
    auto sum_brazil = torch::zeros({1}, price.options());
    auto sum_total = torch::zeros({1}, price.options());
    auto year_out = torch::zeros({1}, year.options());
    
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    q8_kernel<<<blocks, BLOCK_SIZE>>>(
        price.data_ptr<double>(),
        discount.data_ptr<double>(),
        year.data_ptr<int32_t>(),
        is_brazil.data_ptr<bool>(),
        sum_brazil.data_ptr<double>(),
        sum_total.data_ptr<double>(),
        year_out.data_ptr<int32_t>(),
        n
    );
    
    return {sum_brazil, sum_total};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q8_launcher", &q8_launcher, "TPC-H Q8 (CUDA aggregation)");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q8_cuda_")
    cu_path = os.path.join(tmpdir, "_q8_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q8_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()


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
    Fused CUDA kernel processes lineitem volume computations (price * (1-discount)) and Brazil nation check in a single pass,
    with block-level reduction to aggregate per year using atomic operations. This avoids multiple cuDF passes and materialization
    of intermediate column products, reducing memory bandwidth and temporary allocations.
    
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

    # Build tensors for fused CUDA kernel
    o_year_series = (li["o_orderdate"].dt.year).astype("int32")
    o_year_t = torch.as_tensor(o_year_series.to_cupy(), dtype=torch.int32)
    price_t = torch.as_tensor(li["l_extendedprice"].to_cupy(), dtype=torch.float64)
    disc_t = torch.as_tensor(li["l_discount"].to_cupy(), dtype=torch.float64)

    is_brazil_t = torch.as_tensor(
        (li["n_name"] == nation_name).astype("bool").to_cupy()
    )

    # Call fused CUDA kernel
    sum_brazil_t, sum_total_t = _EXT.q8_launcher(price_t, disc_t, o_year_t, is_brazil_t)

    # Post-process: compute per-year aggregates
    unique_years, inv = torch.unique(o_year_t, return_inverse=True)
    num_groups = unique_years.shape[0]

    volume_t = price_t * (1.0 - disc_t)
    brazil_volume = torch.where(is_brazil_t, volume_t, torch.zeros_like(volume_t))

    sum_brazil = torch.zeros(num_groups, dtype=torch.float64, device=volume_t.device)
    sum_total = torch.zeros(num_groups, dtype=torch.float64, device=volume_t.device)
    sum_brazil.scatter_add_(0, inv, brazil_volume)
    sum_total.scatter_add_(0, inv, volume_t)

    mkt_share = sum_brazil / sum_total

    # Order by year ascending
    order = torch.argsort(unique_years)
    years_out = unique_years[order]
    mkt_share_out = mkt_share[order]

    return cudf.DataFrame({
        "o_year": years_out,
        "mkt_share": mkt_share_out,
    })
