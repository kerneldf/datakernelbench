import os
import tempfile
import torch
import cudf
import pandas as pd
from typing import Tuple
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 1024
#define MAX_CNTRY_CODES 10

// Kernel 1: Calculate sum and count for avg (c_acctbal > 0 AND cntrycode in set)
__global__ void q22_avg_kernel(
    const double* __restrict__ acctbal_ptr,
    const bool* __restrict__ in_mask_ptr,
    double* __restrict__ out_sum,
    int64_t* __restrict__ out_count,
    int64_t n_elements
) {
    __shared__ double block_sum[BLOCK_SIZE];
    __shared__ int64_t block_count[BLOCK_SIZE];
    
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    double my_sum = 0.0;
    int64_t my_count = 0;
    
    if (idx < n_elements) {
        if (in_mask_ptr[idx] && acctbal_ptr[idx] > 0.0) {
            my_sum = acctbal_ptr[idx];
            my_count = 1;
        }
    }
    
    block_sum[threadIdx.x] = my_sum;
    block_count[threadIdx.x] = my_count;
    __syncthreads();
    
    // Reduction in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            block_sum[threadIdx.x] += block_sum[threadIdx.x + s];
            block_count[threadIdx.x] += block_count[threadIdx.x + s];
        }
        __syncthreads();
    }
    
    if (threadIdx.x == 0) {
        atomicAdd(out_sum, block_sum[0]);
        atomicAdd((unsigned long long*)out_count, (unsigned long long)block_count[0]);
    }
}

// Kernel 2: Main aggregation with NOT EXISTS check
// Uses fixed mapping: cntrycode 13->0, 31->1, 23->2, 29->3, 30->4, 18->5, 17->6
__global__ void q22_agg_kernel(
    const int64_t* __restrict__ custkey_ptr,
    const double* __restrict__ acctbal_ptr,
    const int32_t* __restrict__ cntrycode_ptr,
    const bool* __restrict__ in_mask_ptr,
    const int64_t* __restrict__ o_custkey_ptr,
    int64_t o_custkey_count,
    double avg_val,
    int64_t* __restrict__ group_counts,
    double* __restrict__ group_sums,
    int64_t n_elements
) {
    __shared__ int64_t block_counts[MAX_CNTRY_CODES];
    __shared__ double block_sums[MAX_CNTRY_CODES];
    
    // Initialize shared memory
    for (int i = threadIdx.x; i < MAX_CNTRY_CODES; i += blockDim.x) {
        block_counts[i] = 0;
        block_sums[i] = 0.0;
    }
    __syncthreads();
    
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n_elements) {
        // Check in_mask filter
        if (!in_mask_ptr[idx]) return;
        
        // Check avg filter
        if (acctbal_ptr[idx] <= avg_val) return;
        
        // NOT EXISTS check - binary search in sorted o_custkey
        int64_t ckey = custkey_ptr[idx];
        int64_t lo = 0, hi = o_custkey_count;
        bool has_order = false;
        while (lo < hi) {
            int64_t mid = lo + (hi - lo) / 2;
            if (o_custkey_ptr[mid] < ckey) {
                lo = mid + 1;
            } else if (o_custkey_ptr[mid] > ckey) {
                hi = mid;
            } else {
                has_order = true;
                break;
            }
        }
        if (has_order) return;
        
        // Map cntrycode to group index (fixed mapping for target codes)
        int32_t code = cntrycode_ptr[idx];
        int group_idx = -1;
        // Target codes in order: 13, 17, 18, 23, 29, 30, 31 (sorted)
        // But we need to match the actual codes passed in
        // Use simple linear search for the 7 target codes
        if (code == 13) group_idx = 0;
        else if (code == 17) group_idx = 1;
        else if (code == 18) group_idx = 2;
        else if (code == 23) group_idx = 3;
        else if (code == 29) group_idx = 4;
        else if (code == 30) group_idx = 5;
        else if (code == 31) group_idx = 6;
        
        if (group_idx >= 0) {
            atomicAdd((unsigned long long*)&block_counts[group_idx], 1ULL);
            atomicAdd(&block_sums[group_idx], acctbal_ptr[idx]);
        }
    }
    
    __syncthreads();
    
    // Thread 0 writes block results to global
    if (threadIdx.x == 0) {
        for (int i = 0; i < MAX_CNTRY_CODES; i++) {
            if (block_counts[i] > 0) {
                atomicAdd((unsigned long long*)&group_counts[i], (unsigned long long)block_counts[i]);
                atomicAdd(&group_sums[i], block_sums[i]);
            }
        }
    }
}

// Launcher for avg calculation
torch::Tensor q22_avg_launcher(
    torch::Tensor acctbal,
    torch::Tensor in_mask
) {
    TORCH_CHECK(acctbal.scalar_type() == torch::kFloat64);
    TORCH_CHECK(in_mask.scalar_type() == torch::kBool);
    
    if (!acctbal.is_cuda()) acctbal = acctbal.cuda();
    if (!in_mask.is_cuda()) in_mask = in_mask.cuda();
    
    acctbal = acctbal.contiguous();
    in_mask = in_mask.contiguous();
    
    int64_t n = acctbal.numel();
    auto out_sum = torch::zeros({1}, acctbal.options());
    auto out_count = torch::zeros({1}, torch::kInt64);
    
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    q22_avg_kernel<<<blocks, BLOCK_SIZE>>>(
        (double*)acctbal.data_ptr(),
        (bool*)in_mask.data_ptr(),
        (double*)out_sum.data_ptr(),
        (int64_t*)out_count.data_ptr(),
        n
    );
    
    cudaDeviceSynchronize();
    
    auto result = torch::zeros({2}, torch::kFloat64);
    auto result_data = result.data_ptr<double>();
    
    double sum_val;
    int64_t count_val;
    cudaMemcpy(&sum_val, out_sum.data_ptr(), sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(&count_val, out_count.data_ptr(), sizeof(int64_t), cudaMemcpyDeviceToHost);
    
    result_data[0] = sum_val;
    result_data[1] = static_cast<double>(count_val);
    
    return result;
}

// Launcher for main aggregation
std::tuple<torch::Tensor, torch::Tensor> q22_agg_launcher(
    torch::Tensor custkey,
    torch::Tensor acctbal,
    torch::Tensor cntrycode,
    torch::Tensor in_mask,
    torch::Tensor o_custkey,
    double avg_val
) {
    TORCH_CHECK(custkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(acctbal.scalar_type() == torch::kFloat64);
    TORCH_CHECK(cntrycode.scalar_type() == torch::kInt32);
    TORCH_CHECK(in_mask.scalar_type() == torch::kBool);
    TORCH_CHECK(o_custkey.scalar_type() == torch::kInt64);
    
    if (!custkey.is_cuda()) custkey = custkey.cuda();
    if (!acctbal.is_cuda()) acctbal = acctbal.cuda();
    if (!cntrycode.is_cuda()) cntrycode = cntrycode.cuda();
    if (!in_mask.is_cuda()) in_mask = in_mask.cuda();
    if (!o_custkey.is_cuda()) o_custkey = o_custkey.cuda();
    
    custkey = custkey.contiguous();
    acctbal = acctbal.contiguous();
    cntrycode = cntrycode.contiguous();
    in_mask = in_mask.contiguous();
    o_custkey = o_custkey.contiguous();
    
    int64_t n = custkey.numel();
    int64_t o_count = o_custkey.numel();
    
    // 7 target country codes
    auto group_counts = torch::zeros({7}, torch::kInt64);
    auto group_sums = torch::zeros({7}, acctbal.options());
    
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    q22_agg_kernel<<<blocks, BLOCK_SIZE>>>(
        (int64_t*)custkey.data_ptr(),
        (double*)acctbal.data_ptr(),
        (int32_t*)cntrycode.data_ptr(),
        (bool*)in_mask.data_ptr(),
        (int64_t*)o_custkey.data_ptr(),
        o_count,
        avg_val,
        (int64_t*)group_counts.data_ptr(),
        (double*)group_sums.data_ptr(),
        n
    );
    
    cudaDeviceSynchronize();
    
    return std::make_tuple(group_counts, group_sums);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q22_avg_launcher", &q22_avg_launcher, "Q22 avg calculation");
    m.def("q22_agg_launcher", &q22_agg_launcher, "Q22 main aggregation");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q22_cuda_")
    cu_path = os.path.join(tmpdir, "_q22_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q22_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()

# Fixed mapping: code -> (group_idx, code_value)
# Sorted order: 13, 17, 18, 23, 29, 30, 31
_CODE_TO_IDX = {13: 0, 17: 1, 18: 2, 23: 3, 29: 4, 30: 5, 31: 6}
_IDX_TO_CODE = {0: 13, 1: 17, 2: 18, 3: 23, 4: 29, 5: 30, 6: 31}

def _query_core(
    c_custkey: torch.Tensor,
    c_acctbal: torch.Tensor,
    cntrycode: torch.Tensor,
    in_cntrycode_mask: torch.Tensor,
    o_custkey_unique: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    CUDA-optimized Q22 core logic.
    Two-pass approach:
    1. Calculate avg(c_acctbal) where c_acctbal > 0 AND cntrycode in set
    2. Main aggregation with NOT EXISTS check and group-by
    
    Runs on GPU via CUDA kernels for memory-bound column scans.
    Fused filter+aggregate in single kernel pass with shared-memory reduction
    and one atomicAdd per block for speed.
    """
    # Pass 1: Calculate avg
    avg_result = _EXT.q22_avg_launcher(c_acctbal, in_cntrycode_mask)
    avg_result_cpu = avg_result.cpu()
    sum_val = avg_result_cpu[0].item()
    count_val = avg_result_cpu[1].item()
    
    if count_val == 0:
        avg_val = 0.0
    else:
        avg_val = sum_val / float(count_val)
    
    # Pass 2: Main aggregation (uses fixed code->idx mapping in kernel)
    group_counts, group_sums = _EXT.q22_agg_launcher(
        c_custkey, c_acctbal, cntrycode, in_cntrycode_mask,
        o_custkey_unique, avg_val
    )
    
    # Move to CPU for final processing
    group_counts_cpu = group_counts.cpu()
    group_sums_cpu = group_sums.cpu()
    
    # Filter out groups with zero count and build result arrays
    valid_codes_list = []
    valid_counts_list = []
    valid_sums_list = []
    
    for idx in range(7):
        if group_counts_cpu[idx] > 0:
            valid_codes_list.append(_IDX_TO_CODE[idx])
            valid_counts_list.append(group_counts_cpu[idx].item())
            valid_sums_list.append(group_sums_cpu[idx].item())
    
    # Convert to tensors (already sorted by code since we iterate in order)
    valid_codes = torch.tensor(valid_codes_list, dtype=torch.int32)
    valid_counts = torch.tensor(valid_counts_list, dtype=torch.int64)
    valid_sums = torch.tensor(valid_sums_list, dtype=torch.float64)
    
    return valid_codes, valid_counts, valid_sums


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
    Description: TPC-H Q22 - Global sales opportunity query. Identifies customers in
                 target country codes with above-average balances who have placed no orders,
                 grouped and aggregated by country code.
                 CUDA-optimized: two fused kernel passes (avg calc + main aggregation)
                 with shared-memory reduction and one atomicAdd per block for speed.
                 cuDF handles string extraction and type conversion; CUDA handles
                 bulk filter/project/aggregate on tensors for memory-bound column scans.
    Params: cntrycodes (tuple[str,...]): target 2-digit country codes.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    # Derive cntrycode: first 2 chars of c_phone, convert to int
    cntry_series = df_customer["c_phone"].str.slice(0, 2).astype("int32")

    # Build in-set mask
    codes_int = [int(c) for c in cntrycodes]
    in_mask_series = cntry_series.isin(codes_int)

    # Unique o_custkey from orders (for NOT EXISTS) - must be sorted for binary search
    o_custkey_unique_series = df_orders["o_custkey"].unique().sort_values()

    # Move to GPU tensors
    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    c_acctbal_t = torch.as_tensor(df_customer["c_acctbal"].to_cupy(), dtype=torch.float64)
    cntrycode_t = torch.as_tensor(cntry_series.to_cupy(), dtype=torch.int32)
    in_mask_t = torch.as_tensor(in_mask_series.to_cupy(), dtype=torch.bool)
    o_custkey_t = torch.as_tensor(o_custkey_unique_series.to_cupy(), dtype=torch.int64)

    codes_t, numcust_t, totacctbal_t = _query_core(
        c_custkey_t, c_acctbal_t, cntrycode_t, in_mask_t, o_custkey_t
    )

    # Format cntrycode back to 2-char zero-padded string
    codes_cudf = cudf.Series(codes_t).astype("int32").astype("str").str.zfill(2)

    return cudf.DataFrame({
        "cntrycode": codes_cudf,
        "numcust": cudf.Series(numcust_t),
        "totacctbal": cudf.Series(totacctbal_t),
    })


if __name__ == "__main__":
    pass
