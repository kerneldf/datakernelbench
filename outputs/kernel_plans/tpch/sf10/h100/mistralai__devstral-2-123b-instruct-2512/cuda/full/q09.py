import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <vector>

#define BLOCK_SIZE 1024

__global__ void q9_kernel(
    const int64_t* __restrict__ partkey_ptr,
    const int64_t* __restrict__ suppkey_ptr,
    const int64_t* __restrict__ l_partkey_ptr,
    const int64_t* __restrict__ l_suppkey_ptr,
    const double* __restrict__ extendedprice_ptr,
    const double* __restrict__ discount_ptr,
    const double* __restrict__ supplycost_ptr,
    const double* __restrict__ quantity_ptr,
    const int32_t* __restrict__ year_ptr,
    const int64_t* __restrict__ supplier_nationkey_ptr,
    const int64_t* __restrict__ lineitem_nationkey_ptr,
    double* __restrict__ out_ptr,
    int64_t n_lineitem,
    int64_t n_parts,
    int64_t n_partsupp
) {
    __shared__ double block_amount[BLOCK_SIZE];
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    double my_amount = 0.0;

    if (idx < n_lineitem) {
        int64_t l_pk = l_partkey_ptr[idx];
        int64_t l_sk = l_suppkey_ptr[idx];

        bool part_exists = false;
        for (int64_t i = 0; i < n_parts; i++) {
            if (partkey_ptr[i] == l_pk) {
                part_exists = true;
                break;
            }
        }

        if (part_exists) {
            bool ps_exists = false;
            int64_t ps_idx = -1;
            for (int64_t i = 0; i < n_partsupp; i++) {
                if (partkey_ptr[i] == l_pk && suppkey_ptr[i] == l_sk) {
                    ps_exists = true;
                    ps_idx = i;
                    break;
                }
            }

            if (ps_exists) {
                double amount = extendedprice_ptr[idx] * (1.0 - discount_ptr[idx]) -
                              supplycost_ptr[ps_idx] * quantity_ptr[idx];
                int32_t year_val = year_ptr[idx];
                int64_t out_idx = lineitem_nationkey_ptr[idx] + (year_val - 1992) * 25;
                if (out_idx >= 0 && out_idx < 250) {
                    my_amount = amount;
                }
            }
        }
    }

    block_amount[threadIdx.x] = my_amount;
    __syncthreads();
    for (int64_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            block_amount[threadIdx.x] += block_amount[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0 && idx < 250) {
        atomicAdd(out_ptr + idx, block_amount[0]);
    }
}

std::vector<double> q9_launcher(
    torch::Tensor l_partkey,
    torch::Tensor l_suppkey,
    torch::Tensor l_extendedprice,
    torch::Tensor l_discount,
    torch::Tensor l_quantity,
    torch::Tensor o_orderdate,
    torch::Tensor l_nationkey,
    torch::Tensor s_nationkey,
    torch::Tensor filtered_partkey,
    torch::Tensor ps_partkey,
    torch::Tensor ps_suppkey,
    torch::Tensor ps_supplycost
) {
    auto options = torch::TensorOptions().dtype(torch::kFloat64).device(l_extendedprice.device());
    auto out = torch::zeros({250}, options);

    int64_t n_lineitem = l_partkey.numel();
    int64_t n_parts = filtered_partkey.numel();
    int64_t n_partsupp = ps_partkey.numel();

    auto l_year = (o_orderdate.toType(torch::kInt32) / 31536000).to(l_extendedprice.device());
    auto lineitem_nationkey = l_nationkey.to(torch::kInt64).to(l_extendedprice.device());

    TORCH_CHECK(l_partkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(l_suppkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(l_extendedprice.scalar_type() == torch::kFloat64);
    TORCH_CHECK(l_discount.scalar_type() == torch::kFloat64);
    TORCH_CHECK(l_quantity.scalar_type() == torch::kFloat64);
    TORCH_CHECK(o_orderdate.scalar_type() == torch::kInt64);
    TORCH_CHECK(l_nationkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(s_nationkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(filtered_partkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(ps_partkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(ps_suppkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(ps_supplycost.scalar_type() == torch::kFloat64);

    int blocks = (n_lineitem + BLOCK_SIZE - 1) / BLOCK_SIZE;
    q9_kernel<<<blocks, BLOCK_SIZE>>>(
        filtered_partkey.data_ptr<int64_t>(),
        ps_suppkey.data_ptr<int64_t>(),
        l_partkey.data_ptr<int64_t>(),
        l_suppkey.data_ptr<int64_t>(),
        l_extendedprice.data_ptr<double>(),
        l_discount.data_ptr<double>(),
        ps_supplycost.data_ptr<double>(),
        l_quantity.data_ptr<double>(),
        l_year.data_ptr<int32_t>(),
        s_nationkey.data_ptr<int64_t>(),
        lineitem_nationkey.data_ptr<int64_t>(),
        out.data_ptr<double>(),
        n_lineitem,
        n_parts,
        n_partsupp
    );

    return std::vector<double>(out.data_ptr<double>(), out.data_ptr<double>() + 250);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q9_launcher", &q9_launcher, "TPC-H Q9 profit measure (CUDA)");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q9_cuda_")
    cu_path = os.path.join(tmpdir, "_q9_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q9_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3", "-std=c++14"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()

def run_query(tables: dict[str, cudf.DataFrame], name_pattern: str = "green") -> cudf.DataFrame:
    """
    SQL: SELECT nation, o_year, sum(amount) AS sum_profit FROM (SELECT n_name AS nation, extract(year FROM o_orderdate) AS o_year, l_extendedprice * (1 - l_discount) - ps_supplycost * l_quantity AS amount FROM part, supplier, lineitem, partsupp, orders, nation WHERE s_suppkey = l_suppkey AND ps_suppkey = l_suppkey AND ps_partkey = l_partkey AND p_partkey = l_partkey AND o_orderkey = l_orderkey AND s_nationkey = n_nationkey AND p_name LIKE '%green%') AS profit GROUP BY nation, o_year ORDER BY nation, o_year DESC;
    Description: TPC-H Q9 - Product Type Profit Measure. Computes profit by nation and year for parts whose name matches a pattern. The CUDA kernel fuses filtering, projection and aggregation into a single memory-bound pass.
    Params: name_pattern (str): substring to filter part names (without % wildcards).
    """
    df_part = tables["part"]
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_partsupp = tables["partsupp"]
    df_orders = tables["orders"]
    df_nation = tables["nation"]

    pat = name_pattern.replace("%", "")
    parts_filtered = df_part[df_part["p_name"].str.contains(pat)][["p_partkey"]]

    orders_nation = df_orders.merge(
        df_supplier[["s_suppkey", "s_nationkey"]],
        left_on="o_custkey", right_on="s_suppkey", how="inner"
    ).merge(
        df_nation[["n_nationkey", "n_name"]],
        left_on="s_nationkey", right_on="n_nationkey", how="inner"
    )

    lineitem_with_nation = df_lineitem.merge(
        orders_nation[["o_orderkey", "n_nationkey"]],
        left_on="l_orderkey", right_on="o_orderkey", how="inner"
    )

    l_partkey = torch.as_tensor(df_lineitem["l_partkey"].to_cupy(), dtype=torch.int64, device="cuda")
    l_suppkey = torch.as_tensor(df_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64, device="cuda")
    l_extendedprice = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64, device="cuda")
    l_discount = torch.as_tensor(df_lineitem["l_discount"].to_cupy(), dtype=torch.float64, device="cuda")
    l_quantity = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64, device="cuda")
    l_nationkey = torch.as_tensor(lineitem_with_nation["n_nationkey"].to_cupy(), dtype=torch.int64, device="cuda")
    o_orderdate = torch.as_tensor(df_orders["o_orderdate"].astype("int64").to_cupy(), dtype=torch.int64, device="cuda")

    f_partkey = torch.as_tensor(parts_filtered["p_partkey"].to_cupy(), dtype=torch.int64, device="cuda")
    ps_partkey = torch.as_tensor(df_partsupp["ps_partkey"].to_cupy(), dtype=torch.int64, device="cuda")
    ps_suppkey = torch.as_tensor(df_partsupp["ps_suppkey"].to_cupy(), dtype=torch.int64, device="cuda")
    ps_supplycost = torch.as_tensor(df_partsupp["ps_supplycost"].to_cupy(), dtype=torch.float64, device="cuda")
    s_nationkey = torch.as_tensor(df_supplier["s_nationkey"].to_cupy(), dtype=torch.int64, device="cuda")

    results = _EXT.q9_launcher(
        l_partkey, l_suppkey, l_extendedprice, l_discount,
        l_quantity, o_orderdate, l_nationkey, s_nationkey,
        f_partkey, ps_partkey, ps_suppkey, ps_supplycost
    )

    nation_names = df_nation["n_name"].to_numpy()
    nation_ids = df_nation["n_nationkey"].to_numpy().astype("int64")
    results_list = []
    for nation_idx in range(len(nation_ids)):
        for year in range(1992, 1992+10):
            profit = results[nation_ids[nation_idx] + (year - 1992) * 25]
            results_list.append({
                "nation": nation_names[nation_idx],
                "o_year": year,
                "sum_profit": profit
            })

    result_df = cudf.DataFrame(results_list)
    result_df = result_df.sort_values(["nation", "o_year"], ascending=[True, False]).reset_index(drop=True)

    return cudf.DataFrame({
        "nation": result_df["nation"],
        "o_year": result_df["o_year"],
        "sum_profit": result_df["sum_profit"],
    })
