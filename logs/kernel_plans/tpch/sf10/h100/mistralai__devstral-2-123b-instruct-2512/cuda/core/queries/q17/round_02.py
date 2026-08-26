import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>

#define BLOCK_SIZE 1024

__global__ void q17_kernel(
    const int64_t* __restrict__ l_partkey,
    const double* __restrict__ l_quantity,
    const double* __restrict__ l_extendedprice,
    const int64_t* __restrict__ part_keys,
    const double* __restrict__ avg_qty,
    double* __restrict__ out_rev,
    int64_t n_lineitems,
    int64_t n_parts
) {
    __shared__ double block_sum[BLOCK_SIZE];
    int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    block_sum[threadIdx.x] = 0.0;

    if (tid < n_lineitems) {
        int64_t key = l_partkey[tid];
        int64_t idx = lower_bound(part_keys, n_parts, key);
        if (idx < n_parts && part_keys[idx] == key) {
            double qty = l_quantity[tid];
            double threshold = 0.2 * avg_qty[idx];
            if (qty < threshold) {
                block_sum[threadIdx.x] = l_extendedprice[tid];
            }
        }
    }

    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            block_sum[threadIdx.x] += block_sum[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        atomicAdd(out_rev, block_sum[0]);
    }
}

__device__ int lower_bound(const int64_t* arr, int n, int64_t val) {
    int low = 0, high = n;
    while (low < high) {
        int mid = low + (high - low) / 2;
        if (arr[mid] < val) low = mid + 1;
        else high = mid;
    }
    return low;
}

double q17_launcher(
    torch::Tensor l_partkey,
    torch::Tensor l_quantity,
    torch::Tensor l_extendedprice,
    torch::Tensor part_keys
) {
    TORCH_CHECK(l_partkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(l_quantity.scalar_type() == torch::kFloat64);
    TORCH_CHECK(l_extendedprice.scalar_type() == torch::kFloat64);
    TORCH_CHECK(part_keys.scalar_type() == torch::kInt64);

    l_partkey = l_partkey.contiguous().cuda();
    l_quantity = l_quantity.contiguous().cuda();
    l_extendedprice = l_extendedprice.contiguous().cuda();
    part_keys = part_keys.contiguous().cuda();

    int64_t n_lineitems = l_partkey.numel();
    int64_t n_parts = part_keys.numel();

    auto sum_qty = torch::zeros({n_parts}, torch::dtype(torch::kFloat64).device(torch::kCUDA));
    auto cnt_qty = torch::zeros({n_parts}, torch::dtype(torch::kFloat64).device(torch::kCUDA));

    sum_compact<<<(n_lineitems + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(
        l_partkey.data_ptr<int64_t>(),
        l_quantity.data_ptr<double>(),
        sum_qty.data_ptr<double>(),
        cnt_qty.data_ptr<double>(),
        part_keys.data_ptr<int64_t>(),
        n_lineitems,
        n_parts
    );

    CUDA_CHECK(cudaDeviceSynchronize());

    sum_threshold<<<1, 1>>>(
        sum_qty.data_ptr<double>(),
        cnt_qty.data_ptr<double>(),
        n_parts
    );

    CUDA_CHECK(cudaDeviceSynchronize());

    auto out_rev = torch::zeros({1}, torch::dtype(torch::kFloat64).device(torch::kCUDA));
    sort_rev<<"<(n_lineitems + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(
        l_partkey.data_ptr<int64_t>(),
        l_quantity.data_ptr<double>(),
        l_extendedprice.data_ptr<double>(),
        part_keys.data_ptr<int64_t>(),
        sum_qty.data_ptr<double>(),
        cnt_qty.data_ptr<double>(),
        out_rev.data_ptr<double>(),
        n_lineitems,
        n_parts
    );

    CUDA_CHECK(cudaDeviceSynchronize());
    return out_rev.item<double>() / 7.0;
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q17_cuda_")
    cu_path = os.path.join(tmpdir, "_q17_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q17_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()

def _query_core(
    l_partkey: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    part_keys: torch.Tensor,
) -> torch.Tensor:
    res = _EXT.q17_launcher(l_partkey, l_quantity, l_extendedprice, part_keys)
    return torch.tensor(res, dtype=torch.float64, device=l_partkey.device)

def run_query(
    tables: dict[str, cudf.DataFrame],
    brand_val: str = "Brand#23",
    container_val: str = "MED BOX",
) -> float:
    """
    SQL:
        SELECT sum(l_extendedprice) / 7.0 AS avg_yearly
        FROM lineitem, part
        WHERE p_partkey = l_partkey
          AND p_brand = 'Brand#23'
          AND p_container = 'MED BOX'
          AND l_quantity < (SELECT 0.2 * avg(l_quantity)
                            FROM lineitem
                            WHERE l_partkey = p_partkey);
    Description: TPC-H Q17. Computes the small-quantity order revenue average for parts of a
        given brand and container. Correlated subquery is evaluated as a grouped average over
        all lineitems for each filtered partkey.
    Params:
        brand_val (str): brand filter literal for p_brand.
        container_val (str): container filter literal for p_container.
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    # Filter the part table first
    part_mask = (df_part["p_brand"] == brand_val) & (df_part["p_container"] == container_val)
    df_part_f = df_part[part_mask]

    part_keys_t = torch.as_tensor(df_part_f["p_partkey"].to_cupy(), dtype=torch.int64)
    l_partkey_t = torch.as_tensor(df_lineitem["l_partkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    l_extendedprice_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)

    res = _query_core(l_partkey_t, l_quantity_t, l_extendedprice_t, part_keys_t)
    return float(res.item()) / 7.0
