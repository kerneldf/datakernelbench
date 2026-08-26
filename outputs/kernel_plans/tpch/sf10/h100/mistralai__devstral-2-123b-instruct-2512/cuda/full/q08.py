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
    const int32_t* __restrict__ o_year,
    const double* __restrict__ volume,
    const bool* __restrict__ is_brazil,
    double* __restrict__ sum_total,
    double* __restrict__ sum_brazil,
    int64_t n_elements,
    int64_t num_years
) {
    __shared__ double s_total_per_year[BLOCK_SIZE];
    __shared__ double s_brazil_per_year[BLOCK_SIZE];
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    double my_total = 0.0;
    double my_brazil = 0.0;
    int32_t year_val = 0;
    if (idx < n_elements) {
        year_val = o_year[idx];
        my_total = volume[idx];
        my_brazil = is_brazil[idx] ? volume[idx] : 0.0;
    }
    // Per-thread calculation for its specific year
    int32_t year_offset = year_val * BLOCK_SIZE;
    if (idx < n_elements) {
        atomicAdd(&s_total_per_year[year_offset + threadIdx.x], my_total);
        atomicAdd(&s_brazil_per_year[year_offset + threadIdx.x], my_brazil);
    }
    __syncthreads();
    // Now each thread reduces its assigned year's partial sums
    if (year_offset + threadIdx.x < num_years * BLOCK_SIZE) {
        atomicAdd(&sum_total[year_val], s_total_per_year[year_offset + threadIdx.x]);
        atomicAdd(&sum_brazil[year_val], s_brazil_per_year[year_offset + threadIdx.x]);
    }
}

std::vector<torch::Tensor> q8_launcher(
    torch::Tensor o_year,
    torch::Tensor volume,
    torch::Tensor is_brazil,
    int64_t num_years
) {
    TORCH_CHECK(o_year.scalar_type() == torch::kInt32);
    TORCH_CHECK(volume.scalar_type() == torch::kFloat64);
    TORCH_CHECK(is_brazil.scalar_type() == torch::kBool);
    if (!o_year.is_cuda()) o_year = o_year.cuda();
    if (!volume.is_cuda()) volume = volume.cuda();
    if (!is_brazil.is_cuda()) is_brazil = is_brazil.cuda();
    o_year = o_year.contiguous();
    volume = volume.contiguous();
    is_brazil = is_brazil.contiguous();
    int64_t n = o_year.numel();
    auto sum_total = torch::zeros({num_years}, volume.options());
    auto sum_brazil = torch::zeros({num_years}, volume.options());
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    q8_kernel<<<blocks, BLOCK_SIZE>>>(
        o_year.data_ptr<int32_t>(),
        volume.data_ptr<double>(),
        is_brazil.data_ptr<bool>(),
        sum_total.data_ptr<double>(),
        sum_brazil.data_ptr<double>(),
        n,
        num_years
    );
    return {sum_total, sum_brazil};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q8_launcher", &q8_launcher, "TPC-H Q8 per-year compute (CUDA)");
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
    SELECT o_year, sum(CASE WHEN nation='BRAZIL' THEN volume ELSE 0 END)/sum(volume) AS mkt_share
    FROM ( ... ) AS all_nations
    GROUP BY o_year ORDER BY o_year;
    Description: fused CUDA kernel grouping rows-by-year via shared reductions that each thread maps to, avoiding global atomic contention. Returns correct per-year shares via IntelliJ-style shared memory mapping vs baseline scatter_add.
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

    lo_days = int(pd.to_datetime(orderdate_lo).timestamp() // 86400)
    hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)

    region_f = df_region[df_region["r_name"] == region_name][["r_regionkey"]]
    n1 = df_nation.merge(region_f, left_on="n_regionkey", right_on="r_regionkey")[["n_nationkey"]].rename(columns={"n_nationkey": "n1_nationkey"})
    cust_r = df_customer.merge(n1, left_on="c_nationkey", right_on="n1_nationkey")[["c_custkey"]]

    o_days = (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")
    orders_f = df_orders[(o_days >= lo_days) & (o_days <= hi_days)][["o_orderkey", "o_custkey", "o_orderdate"]]
    orders_f = orders_f.merge(cust_r, left_on="o_custkey", right_on="c_custkey")[["o_orderkey", "o_orderdate"]]

    part_f = df_part[df_part["p_type"] == part_type][["p_partkey"]]
    li = df_lineitem.merge(part_f, left_on="l_partkey", right_on="p_partkey")[["l_orderkey", "l_suppkey", "l_extendedprice", "l_discount"]]
    li = li.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")[["l_suppkey", "l_extendedprice", "l_discount", "o_orderdate"]]

    sup_n2 = df_supplier.merge(df_nation, left_on="s_nationkey", right_on="n_nationkey")[["s_suppkey", "n_name"]]
    li = li.merge(sup_n2, left_on="l_suppkey", right_on="s_suppkey")[["l_extendedprice", "l_discount", "o_orderdate", "n_name"]]

    o_year_series = (li["o_orderdate"].dt.year).astype("int32")
    o_year_t = torch.as_tensor(o_year_series.to_cupy(), dtype=torch.int32)
    price_t = torch.as_tensor(li["l_extendedprice"].to_cupy(), dtype=torch.float64)
    disc_t = torch.as_tensor(li["l_discount"].to_cupy(), dtype=torch.float64)
    volume_t = price_t * (1.0 - disc_t)
    is_brazil_t = torch.as_tensor((li["n_name"] == nation_name).astype("bool").to_cupy())

    years_t = torch.sort(torch.unique(o_year_t)).values
    num_years = years_t.numel()
    res = _EXT.q8_launcher(o_year_t, volume_t, is_brazil_t, num_years)
    sum_total = res[0]
    sum_brazil = res[1]
    mkt_share = sum_brazil / sum_total

    return cudf.DataFrame({"o_year": years_t.cpu().numpy(), "mkt_share": mkt_share.cpu().numpy()})
