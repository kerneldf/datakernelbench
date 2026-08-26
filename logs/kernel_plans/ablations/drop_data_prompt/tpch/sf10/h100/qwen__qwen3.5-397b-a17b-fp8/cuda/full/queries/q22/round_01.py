import os
import tempfile
import torch
import cudf
import pandas as pd
from typing import Tuple
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <cstdio>

#define BLOCK_SIZE 1024

// Device function for binary search in sorted int64 array
__device__ bool binary_search(const int64_t* arr, int64_t n, int64_t val) {
    int64_t left = 0;
    int64_t right = n - 1;
    while (left <= right) {
        int64_t mid = left + ((right - left) >> 1);
        int64_t mid_val = arr[mid];
        if (mid_val == val) return true;
        if (mid_val < val) left = mid + 1;
        else right = mid - 1;
    }
    return false;
}

__global__ void avg_kernel(
    const int32_t* __restrict__ cntrycode,
    const double* __restrict__ acctbal,
    const bool* __restrict__ target_mask,
    int64_t n,
    double* __restrict__ out_sum,
    int64_t* __restrict__ out_count
) {
    __shared__ double s_sum[BLOCK_SIZE];
    __shared__ int64_t s_count[BLOCK_SIZE];

    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    double my_sum = 0.0;
    int64_t my_count = 0;

    if (idx < n) {
        int32_t code = cntrycode[idx];
        double bal = acctbal[idx];
        // Check target mask (code is 0-99)
        if (code >= 0 && code < 100 && target_mask[code]) {
            if (bal > 0.0) {
                my_sum = bal;
                my_count = 1;
            }
        }
    }

    s_sum[threadIdx.x] = my_sum;
    s_count[threadIdx.x] = my_count;
    __syncthreads();

    // Block reduce
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
            s_count[threadIdx.x] += s_count[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(out_sum, s_sum[0]);
        atomicAdd(out_count, s_count[0]);
    }
}

__global__ void agg_kernel(
    const int32_t* __restrict__ cntrycode,
    const double* __restrict__ acctbal,
    const int64_t* __restrict__ custkey,
    const bool* __restrict__ target_mask,
    const int64_t* __restrict__ orders_keys,
    int64_t n_orders,
    double avg_val,
    int64_t n,
    double* __restrict__ g_sums,
    int64_t* __restrict__ g_counts
) {
    // Shared memory for 100 possible country codes (0-99)
    __shared__ double s_sums[100];
    __shared__ int64_t s_counts[100];

    // Init shared memory
    for (int i = threadIdx.x; i < 100; i += blockDim.x) {
        s_sums[i] = 0.0;
        s_counts[i] = 0;
    }
    __syncthreads();

    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Grid-stride loop
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = idx; i < n; i += stride) {
        int32_t code = cntrycode[i];
        
        // Check target country
        if (code < 0 || code >= 100 || !target_mask[code]) continue;

        double bal = acctbal[i];
        if (bal <= avg_val) continue;

        // Not Exists check
        int64_t ckey = custkey[i];
        if (binary_search(orders_keys, n_orders, ckey)) continue;

        // Accumulate in shared memory
        // Using atomicAdd in shared memory is not needed if we use private accum + sync
        // But multiple threads might hit same code. 
        // Optimization: private register accum per thread, then atomicAdd to shared?
        // Simpler: atomicAdd to shared memory (supported on compute capability 2.0+)
        // H100 supports shared memory atomics efficiently.
        atomicAdd(&s_sums[code], bal);
        atomicAdd(&s_counts[code], 1LL);
    }
    __syncthreads();

    // Thread 0 writes block results to global memory
    if (threadIdx.x == 0) {
        for (int c = 0; c < 100; c++) {
            double val = s_sums[c];
            int64_t cnt = s_counts[c];
            if (cnt > 0) {
                atomicAdd(&g_sums[c], val);
                atomicAdd(&g_counts[c], cnt);
            }
        }
    }
}

std::vector<torch::Tensor> q22_launcher(
    torch::Tensor cntrycode,
    torch::Tensor acctbal,
    torch::Tensor custkey,
    torch::Tensor target_mask,
    torch::Tensor orders_keys,
    double avg_val
) {
    TORCH_CHECK(cntrycode.is_cuda(), "cntrycode must be CUDA");
    TORCH_CHECK(acctbal.is_cuda(), "acctbal must be CUDA");
    TORCH_CHECK(custkey.is_cuda(), "custkey must be CUDA");
    TORCH_CHECK(target_mask.is_cuda(), "target_mask must be CUDA");
    TORCH_CHECK(orders_keys.is_cuda(), "orders_keys must be CUDA");

    TORCH_CHECK(cntrycode.scalar_type() == torch::kInt32);
    TORCH_CHECK(acctbal.scalar_type() == torch::kFloat64);
    TORCH_CHECK(custkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(target_mask.scalar_type() == torch::kBool);
    TORCH_CHECK(orders_keys.scalar_type() == torch::kInt64);

    cntrycode = cntrycode.contiguous();
    acctbal = acctbal.contiguous();
    custkey = custkey.contiguous();
    target_mask = target_mask.contiguous();
    orders_keys = orders_keys.contiguous();

    int64_t n = cntrycode.numel();
    int64_t n_orders = orders_keys.numel();

    // Output buffers for 100 country codes
    auto options = acctbal.options();
    auto g_sums = torch::zeros({100}, options);
    auto g_counts = torch::zeros({100}, options.dtype(torch::kInt64));

    // Launch Agg Kernel
    // Grid size: enough to cover N with BLOCK_SIZE
    // For H100, we can use many blocks.
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    // Cap blocks to avoid launch overhead if N is small, but for TPC-H N is large.
    // H100 has 132 SMs, we can launch more blocks to hide latency.
    if (blocks > 132 * 4) blocks = 132 * 4; 
    
    agg_kernel<<<blocks, BLOCK_SIZE>>>(
        cntrycode.data_ptr<int32_t>(),
        acctbal.data_ptr<double>(),
        custkey.data_ptr<int64_t>(),
        target_mask.data_ptr<bool>(),
        orders_keys.data_ptr<int64_t>(),
        n_orders,
        avg_val,
        n,
        g_sums.data_ptr<double>(),
        g_counts.data_ptr<int64_t>()
    );

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA Error: %s\n", cudaGetErrorString(err));
    }

    return {g_counts, g_sums};
}

double avg_launcher(
    torch::Tensor cntrycode,
    torch::Tensor acctbal,
    torch::Tensor target_mask
) {
    TORCH_CHECK(cntrycode.is_cuda(), "cntrycode must be CUDA");
    TORCH_CHECK(acctbal.is_cuda(), "acctbal must be CUDA");
    TORCH_CHECK(target_mask.is_cuda(), "target_mask must be CUDA");

    cntrycode = cntrycode.contiguous();
    acctbal = acctbal.contiguous();
    target_mask = target_mask.contiguous();

    int64_t n = cntrycode.numel();
    
    auto sum_opts = acctbal.options();
    auto count_opts = acctbal.options().dtype(torch::kInt64);
    
    auto d_sum = torch::zeros({1}, sum_opts);
    auto d_count = torch::zeros({1}, count_opts);

    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    if (blocks > 132 * 4) blocks = 132 * 4;

    avg_kernel<<<blocks, BLOCK_SIZE>>>(
        cntrycode.data_ptr<int32_t>(),
        acctbal.data_ptr<double>(),
        target_mask.data_ptr<bool>(),
        n,
        d_sum.data_ptr<double>(),
        d_count.data_ptr<int64_t>()
    );

    cudaGetLastError();
    
    double sum_val = d_sum.item<double>();
    int64_t count_val = d_count.item<int64_t>();
    
    if (count_val == 0) return 0.0;
    return sum_val / (double)count_val;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("avg_launcher", &avg_launcher, "Compute avg acctbal for target countries");
    m.def("q22_launcher", &q22_launcher, "Compute Q22 aggregation");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q22_cuda_")
    cu_path = os.path.join(tmpdir, "_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    
    # H100 is sm_90
    return load(
        name="q22_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()

def run_query(
    tables: dict[str, cudf.DataFrame],
    cntrycodes: tuple[str, ...] = ('13', '31', '23', '29', '30', '18', '17'),
) -> cudf.DataFrame:
    """
    SQL: SELECT cntrycode, count(*) AS numcust, sum(c_acctbal) AS totacctbal
         FROM (SELECT substring(c_phone FROM 1 FOR 2) AS cntrycode, c_acctbal
               FROM customer
               WHERE substring(c_phone FROM 1 FOR 2) IN (...)
                 AND c_acctbal > (SELECT avg(c_acctbal) FROM customer
                                  WHERE c_acctbal > 0.00
                                    AND substring(c_phone FROM 1 FOR 2) IN (...))
                 AND NOT EXISTS (SELECT * FROM orders WHERE o_custkey = c_custkey)
              ) AS custsale
         GROUP BY cntrycode ORDER BY cntrycode;
    Description: TPC-H Q22 optimized with CUDA. 
                 1. cuDF prepares cntrycode (int32) and orders keys (sorted unique).
                 2. CUDA Kernel 1 computes avg(c_acctbal) for target countries with bal > 0.
                 3. CUDA Kernel 2 fuses filter (bal > avg, NOT EXISTS) and group-by aggregation 
                    using block-level reduction and global atomics for 100 possible country codes.
                 This reduces memory passes over the large customer table from ~4 (reference) to 2.
    Params: 
        tables (dict[str, cudf.DataFrame]): Input tables 'customer' and 'orders'.
        cntrycodes (tuple[str, ...]): Target 2-digit country codes.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    # 1. Prepare cntrycode on cuDF (string slice -> int32)
    cntry_series = df_customer["c_phone"].str.slice(0, 2).astype("int32")
    
    # 2. Prepare target mask (size 100)
    target_codes = [int(c) for c in cntrycodes]
    target_mask_host = [False] * 100
    for c in target_codes:
        if 0 <= c < 100:
            target_mask_host[c] = True
    target_mask_t = torch.as_tensor(target_mask_host, dtype=torch.bool, device='cuda')

    # 3. Prepare tensors
    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64).cuda()
    c_acctbal_t = torch.as_tensor(df_customer["c_acctbal"].to_cupy(), dtype=torch.float64).cuda()
    cntrycode_t = torch.as_tensor(cntry_series.to_cupy(), dtype=torch.int32).cuda()

    # 4. Prepare orders keys (sorted unique)
    # cuDF unique + sort
    o_custkey_unique_series = df_orders["o_custkey"].unique().sort_values()
    orders_keys_t = torch.as_tensor(o_custkey_unique_series.to_cupy(), dtype=torch.int64).cuda()

    # 5. Kernel 1: Compute Avg
    avg_val = _EXT.avg_launcher(cntrycode_t, c_acctbal_t, target_mask_t)

    # 6. Kernel 2: Aggregation
    counts_t, sums_t = _EXT.q22_launcher(
        cntrycode_t, c_acctbal_t, c_custkey_t, target_mask_t, orders_keys_t, avg_val
    )

    # 7. Post-process results (CPU)
    counts_h = counts_t.cpu()
    sums_h = sums_t.cpu()

    res_codes = []
    res_counts = []
    res_sums = []

    # Iterate 0-99 (already sorted)
    for code in range(100):
        cnt = counts_h[code].item()
        if cnt > 0:
            res_codes.append(f"{code:02d}")
            res_counts.append(cnt)
            res_sums.append(sums_h[code].item())

    return cudf.DataFrame({
        "cntrycode": res_codes,
        "numcust": res_counts,
        "totacctbal": res_sums,
    })
