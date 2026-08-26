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

#define CUDA_CHECK(cmd) \
    do { \
        cudaError_t e = cmd; \
        if (e != cudaSuccess) { \
            printf("Failed: %s:%d\n", __FILE__,__LINE__); \
            exit(-1); \
        } \
    } while(0)

__device__ int lower_bound(const int64_t* arr, int n, int64_t key) {
    int lo = 0, hi = n;
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        if (arr[mid] < key) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

__global__ void sum_qty_kernel(
    const int64_t* line_part_keys,
    const double* quantities,
    double* sum_buf,
    double* cnt_buf,
    const int64_t* valid_parts,
    int64_t total_lines,
    int64_t total_parts
) {
    const int tid = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    const int64_t total_threads = blockDim.x * gridDim.x;

    __shared__ double block_sum[BLOCK_SIZE];
    __shared__ double block_cnt[BLOCK_SIZE];
    block_sum[threadIdx.x] = 0.0;
    block_cnt[threadIdx.x] = 0.0;

    for (int64_t i = tid; i < total_lines; i += total_threads) {
        const int64_t pk = line_part_keys[i];
        const int64_t pos = lower_bound(valid_parts, total_parts, pk);
        if (pos < total_parts && valid_parts[pos] == pk) {
            block_sum[threadIdx.x] += quantities[i];
            block_cnt[threadIdx.x] += 1.0;
        }
    }
    __syncthreads();

    for (int s = BLOCK_SIZE / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            block_sum[threadIdx.x] += block_sum[threadIdx.x + s];
            block_cnt[threadIdx.x] += block_cnt[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        int64_t final_pos = lower_bound(valid_parts, total_parts, line_part_keys[tid]);
        atomicAdd(&sum_buf[final_pos], block_sum[0]);
        atomicAdd(&cnt_buf[final_pos], block_cnt[0]);
    }
}

__global__ void compute_thresholds_kernel(
    double* thresholds,
    const double* sum_buf,
    const double* cnt_buf,
    int64_t n_parts
) {
    const int tid = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    if (tid < n_parts) {
        thresholds[tid] = 0.2 * (cnt_buf[tid] > 0 ? sum_buf[tid] / cnt_buf[tid] : 0.0);
    }
}

__global__ void revenue_kernel(
    const int64_t* line_part_keys,
    const double* quantities,
    const double* prices,
    double* rev,
    const int64_t* valid_parts,
    const double* thresholds,
    int64_t total_lines,
    int64_t total_parts
) {
    const int tid = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    const int64_t total_threads = blockDim.x * gridDim.x;

    __shared__ double block_rev[BLOCK_SIZE];
    block_rev[threadIdx.x] = 0.0;

    for (int64_t i = tid; i < total_lines; i += total_threads) {
        const int64_t pk = line_part_keys[i];
        const int64_t pos = lower_bound(valid_parts, total_parts, pk);
        if (pos < total_parts && valid_parts[pos] == pk) {
            const double qty = quantities[i];
            if (qty < thresholds[pos]) {
                block_rev[threadIdx.x] += prices[i];
            }
        }
    }
    __syncthreads();

    for (int s = BLOCK_SIZE / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            block_rev[threadIdx.x] += block_rev[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        atomicAdd(rev, block_rev[0]);
    }
}

double q17_launcher(
    torch::Tensor l_partkey,
    torch::Tensor l_quantity,
    torch::Tensor l_extendedprice,
    torch::Tensor part_keys
) {
    int64_t n_lines = l_partkey.numel();
    int64_t n_p = part_keys.numel();
    int64_t n_blocks = (n_lines + BLOCK_SIZE - 1) / BLOCK_SIZE;

    auto sum_temp = torch::zeros({n_p}, torch::dtype(torch::kFloat64).device(torch::kCUDA));
    auto cnt_temp = torch::zeros({n_p}, torch::dtype(torch::kFloat64).device(torch::kCUDA));

    sum_qty_kernel<<<n_blocks, BLOCK_SIZE>>>(
        l_partkey.data_ptr<int64_t>(),
        l_quantity.data_ptr<double>(),
        sum_temp.data_ptr<double>(),
        cnt_temp.data_ptr<double>(),
        part_keys.data_ptr<int64_t>(),
        n_lines, n_p
    );
    CUDA_CHECK(cudaDeviceSynchronize());

    auto thresholds = torch::zeros({n_p}, torch::dtype(torch::kFloat64).device(torch::kCUDA));
    compute_thresholds_kernel<<<1, BLOCK_SIZE>>>(
        thresholds.data_ptr<double>(),
        sum_temp.data_ptr<double>(),
        cnt_temp.data_ptr<double>(),
        n_p
    );
    CUDA_CHECK(cudaDeviceSynchronize());

    auto result = torch::zeros({1}, torch::dtype(torch::kFloat64).device(torch::kCUDA));
    revenue_kernel<<<n_blocks, BLOCK_SIZE>>>(
        l_partkey.data_ptr<int64_t>(),
        l_quantity.data_ptr<double>(),
        l_extendedprice.data_ptr<double>(),
        result.data_ptr<double>(),
        part_keys.data_ptr<int64_t>(),
        thresholds.data_ptr<double>(),
        n_lines, n_p
    );
    CUDA_CHECK(cudaDeviceSynchronize());
    return result.item<double>() / 7.0;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q17_launcher", &q17_launcher, "TPC-H Q17 CUDA launcher");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q17_cuda_final_")
    cu_path = os.path.join(tmpdir, "_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q17_cuda_ext_final",
        sources=[cu_path],
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        is_python_module=True,
        build_directory=build_dir
    )

_EXT = _load_cuda()

def _query_core(
    l_partkey: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    part_keys: torch.Tensor,
) -> torch.Tensor:
    res = _EXT.q17_launcher(l_partkey.cuda(), l_quantity.cuda(), l_extendedprice.cuda(), part_keys.cuda())
    return torch.tensor(res, dtype=torch.float64, device="cuda")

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

    part_mask = (df_part["p_brand"] == brand_val) & (df_part["p_container"] == container_val)
    df_part_f = df_part[part_mask].copy(deep=True)
    part_keys_t = torch.as_tensor(df_part_f["p_partkey"].to_cupy(), dtype=torch.int64)

    l_partkey_t = torch.as_tensor(df_lineitem["l_partkey"].to_cupy(), dtype=torch.int64)
    l_qty_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    l_price_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)

    res = _query_core(l_partkey_t, l_qty_t, l_price_t, part_keys_t)
    return float(res.item())
