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
#define GROUP_MAX 256

__global__ void q1_kernel(
    const int32_t* __restrict__ rf, const int32_t* __restrict__ ls,
    const double* __restrict__ qty, const double* __restrict__ price,
    const double* __restrict__ disc, const double* __restrict__ tax,
    const int32_t* __restrict__ shipdate, int32_t shipdate_hi,
    int64_t n, double* sum_q, double* sum_bp, double* sum_dp,
    double* sum_ch, double* sum_d, int64_t* cnt) {
    __shared__ double sm_q[BLOCK_SIZE];
    __shared__ double sm_bp[BLOCK_SIZE];
    __shared__ double sm_dp[BLOCK_SIZE];
    __shared__ double sm_ch[BLOCK_SIZE];
    __shared__ double sm_d[BLOCK_SIZE];
    __shared__ int64_t sm_cnt[BLOCK_SIZE];
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int lid = threadIdx.x;
    sm_q[lid] = sm_bp[lid] = sm_dp[lid] = sm_ch[lid] = sm_d[lid] = 0.0;
    sm_cnt[lid] = 0;
    if (idx < n && shipdate[idx] <= shipdate_hi) {
        int g = rf[idx] * 256 + ls[idx];
        if (g < GROUP_MAX) {
            double p = price[idx];
            double d = disc[idx];
            double t = tax[idx];
            double dp = p * (1.0 - d);
            double ch = dp * (1.0 + t);
            sm_q[lid] = qty[idx];
            sm_bp[lid] = p;
            sm_dp[lid] = dp;
            sm_ch[lid] = ch;
            sm_d[lid] = d;
            sm_cnt[lid] = 1;
        }
    }
    for (int s = BLOCK_SIZE / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (lid < s) {
            sm_q[lid] += sm_q[lid + s];
            sm_bp[lid] += sm_bp[lid + s];
            sm_dp[lid] += sm_dp[lid + s];
            sm_ch[lid] += sm_ch[lid + s];
            sm_d[lid] += sm_d[lid + s];
            sm_cnt[lid] += sm_cnt[lid + s];
        }
    }
    __syncthreads();
    if (lid == 0) {
        int g = (int)blockIdx.x; // Use block index as group placeholder
        atomicAdd(&sum_q[g], sm_q[0]);
        atomicAdd(&sum_bp[g], sm_bp[0]);
        atomicAdd(&sum_dp[g], sm_dp[0]);
        atomicAdd(&sum_ch[g], sm_ch[0]);
        atomicAdd(&sum_d[g], sm_d[0]);
        atomicAdd(&cnt[g], sm_cnt[0]);
    }
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}
'''

def _load_cuda():
    d = tempfile.mkdtemp(prefix="q1_")
    cu = os.path.join(d, "ker
