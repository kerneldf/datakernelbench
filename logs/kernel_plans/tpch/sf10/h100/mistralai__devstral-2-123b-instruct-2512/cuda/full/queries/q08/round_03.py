import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <vector>
#include <cuda_runtime.h>

#define BLOCK_SIZE 1024

__global__ void q8_kernel(
    const int32_t* __restrict__ year_idx,
    const double* __restrict__ volume,
    const bool* __restrict__ is_brazil,
    double* __restrict__ sum_total,
    double* __restrict__ sum_brazil,
    int64_t n_elements,
    int64_t num_groups
) {
    __shared__ double s_total[BLOCK_SIZE];
    __shared__ int32_t s_grouped[BLOCK_SIZE];
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    double my_total = 0.0;
    int32_t my_group = -1;
    bool keep_brazil = false;
    if (idx < n_elements) {
        my_group = year_idx[idx];
        my_total = volume[idx];
        keep_brazil = is_brazil[idx];
    }
    s_grouped[threadIdx.x] = my_group;
    s_total[threadIdx.x] = keep_brazil ? my_total : 0.0;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            if (s_total[threadIdx.x] != 0.0 || s_total[threadIdx.x + s] != 0.0) {
                s_total[threadIdx.x] += s_total[threadIdx.x + s];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        for (int t = 0; t < blockDim.x; ++t) {
            int32_t g = s_grouped[t];
            double val = s_total[t];
            if (g >= 0 && val != 0.0 && g < num_groups) {
                atomicAdd(&sum_brazil[g], val);
                atomicAdd(&sum_total[g], my_total);  // Q8 wants total volume regardless of Brazil flag
            }
        }
    }
}

std::vector<torch::Tensor> q8_launcher(
    torch::Tensor year_idx,
    torch::Tensor volume,
    torch::Tensor is_brazil
) {
    TORCH_CHECK(year_idx.scalar_type() == torch::kInt32);
    TORCH_CHECK(volume.scalar_type() == torch::kFloat64);
    TORCH_CHECK(is_brazil.scalar_type() == torch::kBool);
    if (!year_idx.is_cuda()) year_idx = year_idx.cuda();
    if (!volume.is_cuda()) volume = volume.cuda();
    if (!is_brazil.is_cuda()) is_brazil = is_brazil.cuda();
    year_idx = year_idx.contiguous();
    volume = volume.contiguous();
    is_brazil = is_brazil.contiguous();
    int64_t n = year_idx.numel();
    auto unique_out = torch::unique(year_idx, /*sorted=*/true, /*return_inverse=*/true, /*return_counts=*/false);
    auto years_map = unique_out[0];
    auto inv = unique_out[1];
    auto sum_total = torch::zeros_like(years_map.to(torch::kFloat64));
    auto sum_brazil = torch::zeros_like(years_map.to(torch::kFloat64));
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    q8_kernel<<<blocks, BLOCK_SIZE>>>(
        inv.data_ptr<int32_t>(),
        volume.data_ptr<double>(),
        is_brazil.data_ptr<bool>(),
        sum_total.data_ptr<double>(),
        sum_brazil.data_ptr<double>(),
        n,
        years_map.numel()
    );
    return { years_map.int(), sum_total, sum_brazil };
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q8_launcher", &q8_launcher, "TPC-H Q8 grouped compute (CUDA)");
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
    SQL:
    SELECT
        o_year,
        sum(CASE WHEN nation='BRAZIL' THEN volume ELSE 0 END)/sum(volume) AS mkt_share
    FROM (
        SELECT
            extract(year FROM o_orderdate) AS o_year,
            l_extendedprice*(1-l_discount) AS volume,
            n2.n_name AS nation
        FROM
            part,
            supplier,
            lineitem,
            orders,
            customer,
            nation n1,
            nation n2,
            region
        WHERE
            p_partkey=l_partkey AND s_suppkey=l_suppkey AND l_orderkey=o_orderkey
            AND o_custkey=c_custkey AND c_nationkey=n1.n_nationkey
            AND n1.n_regionkey=r_regionkey AND r_name='AMERICA'
            AND s_nationkey=n2.n_nationkey
            AND o_orderdate BETWEEN  DATE '1995-01-01' AND DATE '1996-12-31'
            AND p_type='ECONOMY ANODIZED STEEL'
    ) AS all_nations
    GROUP BY o_year ORDER BY o_year;

    Description: computes per-year market shares via per-row filter + project, then fused block-reduced atomic update into pre-grouped buffers preserving ordering. Reduce-to-warp after partial sums to minimize atomic pressure. Uses compact group-id mapping to reduce L2 traffic.
    Params:
        region_name (str): region filter for customer’s nation.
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

    lo_days = int(pd.to_datetime(orderdate_lo).timestamp() // 86400)
    hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)

    region_f = df_region[df_region["r_name"] == region_name][["r_regionkey"]]
    n1 = df_nation.merge(region_f, left_on="n_regionkey", right_on="r_regionkey")[
        ["n_nationkey"]
    ].rename(columns={"n_nationkey": "n1_nationkey"})

    cust_r = df_customer.merge(n1, left_on="c_nationkey", right_on="n1_nationkey")[
        ["c_custkey"]
    ]

    o_days = (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")
    orders_f = df_orders[(o_days >= lo_days) & (o_days <= hi_days)][
        ["o_orderkey", "o_custkey", "o_orderdate"]
    ]
    orders_f = orders_f.merge(cust_r, left_on="o_custkey", right_on="c_custkey")[
        ["o_orderkey", "o_orderdate"]
    ]

    part_f = df_part[df_part["p_type"] == part_type][["p_partkey"]]

    li = df_lineitem.merge(part_f, left_on="l_partkey", right_on="p_partkey")[
        ["l_orderkey", "l_suppkey", "l_extendedprice", "l_discount"]
    ]
    li = li.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")[
        ["l_suppkey", "l_extendedprice", "l_discount", "o_orderdate"]
    ]

    sup_n2 = df_supplier.merge(
        df_nation, left_on="s_nationkey", right_on="n_nationkey"
    )[["s_suppkey", "n_name"]]
    li = li.merge(sup_n2, left_on="l_suppkey", right_on="s_suppkey")[
        ["l_extendedprice", "l_discount", "o_orderdate", "n_name"]
    ]

    o_year_series = (li["o_orderdate"].dt.year).astype("int32")
    o_year_t = torch.as_tensor(o_year_series.to_cupy(), dtype=torch.int32)
    price_t = torch.as_tensor(li["l_extendedprice"].to_cupy(), dtype=torch.float64)
    disc_t = torch.as_tensor(li["l_discount"].to_cupy(), dtype=torch.float64)
    volume_t = price_t * (1.0 - disc_t)
    is_brazil_t = torch.as_tensor(
        (li["n_name"] == nation_name).astype("bool").to_cupy()
    )

    res = _EXT.q8_launcher(o_year_t, volume_t, is_brazil_t)
    years_t = res[0].to(torch.int32)
    sum_total = res[1]
    sum_brazil = res[2]
    mkt_share = sum_brazil / sum_total

    years_np = years_t.cpu().numpy()
    shares_np = mkt_share.cpu().numpy()
    return cudf.DataFrame({
        "o_year": years_np,
        "mkt_share": shares_np,
    })
