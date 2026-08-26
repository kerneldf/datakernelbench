import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 1024
#define NUM_NATIONS 25

__global__ void q9_kernel(
    const double* __restrict__ price,
    const double* __restrict__ discount,
    const double* __restrict__ supplycost,
    const double* __restrict__ quantity,
    const int32_t* __restrict__ nation_id,
    const int32_t* __restrict__ year_idx,
    int32_t num_years,
    double* __restrict__ out_buffer,
    int64_t n_elements
) {
    extern __shared__ double s_buffer[];
    
    int total_groups = NUM_NATIONS * num_years;
    for (int i = threadIdx.x; i < total_groups; i += blockDim.x) {
        s_buffer[i] = 0.0;
    }
    __syncthreads();
    
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elements) {
        double p = price[idx];
        double d = discount[idx];
        double sc = supplycost[idx];
        double q = quantity[idx];
        int32_t nid = nation_id[idx];
        int32_t yid = year_idx[idx];
        
        double amount = p * (1.0 - d) - sc * q;
        int64_t group_idx = (int64_t)nid * num_years + yid;
        
        atomicAdd(&s_buffer[group_idx], amount);
    }
    __syncthreads();
    
    if (threadIdx.x == 0) {
        for (int i = 0; i < total_groups; ++i) {
            double val = s_buffer[i];
            if (val != 0.0) {
                atomicAdd(&out_buffer[i], val);
            }
        }
    }
}

torch::Tensor q9_launcher(
    torch::Tensor price,
    torch::Tensor discount,
    torch::Tensor supplycost,
    torch::Tensor quantity,
    torch::Tensor nation_id,
    torch::Tensor year_idx,
    int32_t num_years
) {
    TORCH_CHECK(price.scalar_type() == torch::kFloat64);
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64);
    TORCH_CHECK(supplycost.scalar_type() == torch::kFloat64);
    TORCH_CHECK(quantity.scalar_type() == torch::kFloat64);
    TORCH_CHECK(nation_id.scalar_type() == torch::kInt32);
    TORCH_CHECK(year_idx.scalar_type() == torch::kInt32);

    if (!price.is_cuda()) price = price.cuda();
    if (!discount.is_cuda()) discount = discount.cuda();
    if (!supplycost.is_cuda()) supplycost = supplycost.cuda();
    if (!quantity.is_cuda()) quantity = quantity.cuda();
    if (!nation_id.is_cuda()) nation_id = nation_id.cuda();
    if (!year_idx.is_cuda()) year_idx = year_idx.cuda();

    price = price.contiguous();
    discount = discount.contiguous();
    supplycost = supplycost.contiguous();
    quantity = quantity.contiguous();
    nation_id = nation_id.contiguous();
    year_idx = year_idx.contiguous();

    int64_t n = price.numel();
    int64_t buffer_size = (int64_t)NUM_NATIONS * num_years;
    
    auto options = torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCUDA);
    auto out_buffer = torch::zeros({buffer_size}, options);
    
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    size_t shared_mem_size = buffer_size * sizeof(double);
    
    q9_kernel<<<blocks, BLOCK_SIZE, shared_mem_size>>>(
        price.data_ptr<double>(),
        discount.data_ptr<double>(),
        supplycost.data_ptr<double>(),
        quantity.data_ptr<double>(),
        nation_id.data_ptr<int32_t>(),
        year_idx.data_ptr<int32_t>(),
        num_years,
        out_buffer.data_ptr<double>(),
        n
    );
    
    cudaDeviceSynchronize();
    return out_buffer;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q9_launcher", &q9_launcher, "TPC-H Q9 Profit (CUDA)");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q9_cuda_")
    cu_path = os.path.join(tmpdir, "_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q9_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()

def run_query(tables: dict[str, cudf.DataFrame], name_pattern: str = "green") -> cudf.DataFrame:
    """
    SQL: SELECT nation, o_year, sum(amount) AS sum_profit FROM (SELECT n_name AS nation, extract(year FROM o_orderdate) AS o_year, l_extendedprice * (1 - l_discount) - ps_supplycost * l_quantity AS amount FROM part, supplier, lineitem, partsupp, orders, nation WHERE s_suppkey = l_suppkey AND ps_suppkey = l_suppkey AND ps_partkey = l_partkey AND p_partkey = l_partkey AND o_orderkey = l_orderkey AND s_nationkey = n_nationkey AND p_name LIKE '%green%') AS profit GROUP BY nation, o_year ORDER BY nation, o_year DESC;
    Description: TPC-H Q9 - Product Type Profit Measure. Optimized with fused CUDA kernel for projection and aggregation.
                 Joins performed in cuDF with minimal column projection. CUDA kernel fuses amount calculation and 
                 group-by aggregation using shared-memory reduction to minimize global atomics.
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

    # Minimize columns carried through joins
    li_parts = df_lineitem.merge(parts_filtered, left_on="l_partkey", right_on="p_partkey")[
        ["l_partkey", "l_suppkey", "l_orderkey", "l_extendedprice", "l_discount", "l_quantity"]
    ]

    li_ps = li_parts.merge(
        df_partsupp[["ps_partkey", "ps_suppkey", "ps_supplycost"]],
        left_on=["l_partkey", "l_suppkey"],
        right_on=["ps_partkey", "ps_suppkey"],
    )[["l_orderkey", "l_suppkey", "l_extendedprice", "l_discount", "l_quantity", "ps_supplycost"]]

    li_ps_s = li_ps.merge(
        df_supplier[["s_suppkey", "s_nationkey"]],
        left_on="l_suppkey",
        right_on="s_suppkey",
    )[["l_orderkey", "l_extendedprice", "l_discount", "l_quantity", "ps_supplycost", "s_nationkey"]]

    li_ps_s_o = li_ps_s.merge(
        df_orders[["o_orderkey", "o_orderdate"]],
        left_on="l_orderkey",
        right_on="o_orderkey",
    )[["l_extendedprice", "l_discount", "l_quantity", "ps_supplycost", "s_nationkey", "o_orderdate"]]

    joined = li_ps_s_o.merge(
        df_nation[["n_nationkey", "n_name"]],
        left_on="s_nationkey",
        right_on="n_nationkey",
    )
    
    if len(joined) == 0:
        return cudf.DataFrame({"nation": [], "o_year": [], "sum_profit": []}).astype({
            "nation": "object", "o_year": "int32", "sum_profit": "float64"
        })

    # Extract year and create dense year index
    joined["o_year"] = joined["o_orderdate"].dt.year.astype("int32")
    unique_years = joined["o_year"].unique().to_arrow().to_pylist()
    unique_years.sort()
    year_to_idx = {y: i for i, y in enumerate(unique_years)}
    num_years = len(unique_years)
    
    # Vectorized year index mapping
    joined["year_idx"] = joined["o_year"].map(year_to_idx, na_action="ignore").fillna(-1).astype("int32")
    
    # Move to CUDA tensors - ensure contiguous
    price = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64).contiguous()
    discount = torch.as_tensor(joined["l_discount"].to_cupy(), dtype=torch.float64).contiguous()
    supplycost = torch.as_tensor(joined["ps_supplycost"].to_cupy(), dtype=torch.float64).contiguous()
    quantity = torch.as_tensor(joined["l_quantity"].to_cupy(), dtype=torch.float64).contiguous()
    nation_id = torch.as_tensor(joined["n_nationkey"].to_cupy(), dtype=torch.int32).contiguous()
    year_idx = torch.as_tensor(joined["year_idx"].to_cupy(), dtype=torch.int32).contiguous()
    
    # Launch fused CUDA kernel
    profit_buffer = _EXT.q9_launcher(
        price, discount, supplycost, quantity, nation_id, year_idx, num_years
    )
    
    # Post-process: reshape and extract non-zero entries efficiently
    profit_buffer = profit_buffer.cpu()
    buffer_np = profit_buffer.numpy().reshape(25, num_years)
    
    # Nation lookup ordered by n_nationkey
    nation_lookup = df_nation.sort_values("n_nationkey")[["n_nationkey", "n_name"]]
    nation_names = nation_lookup["n_name"].to_arrow().to_pylist()
    
    # Vectorized extraction of non-zero entries
    mask = buffer_np != 0.0
    nation_indices, year_indices = torch.where(torch.as_tensor(mask))
    nation_indices = nation_indices.numpy()
    year_indices = year_indices.numpy()
    values = buffer_np[mask]
    
    if len(values) == 0:
        return cudf.DataFrame({"nation": [], "o_year": [], "sum_profit": []}).astype({
            "nation": "object", "o_year": "int32", "sum_profit": "float64"
        })
    
    # Build result DataFrame
    result_df = cudf.DataFrame({
        "nation": [nation_names[nid] for nid in nation_indices],
        "o_year": [unique_years[yidx] for yidx in year_indices],
        "sum_profit": values,
    })
    
    result_df = result_df.sort_values(["nation", "o_year"], ascending=[True, False]).reset_index(drop=True)
    result_df["o_year"] = result_df["o_year"].astype("int32")
    result_df["sum_profit"] = result_df["sum_profit"].astype("float64")
    
    return result_df
