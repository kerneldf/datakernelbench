import os
import tempfile
from typing import Any
import numpy as np
import torch
import cudf
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#define BLOCK_SIZE 1024
__device__ __forceinline__ int64_t lower_bound(int64_t k, const int64_t* a, int64_t n) {
    int64_t lo = 0, hi = n;
    while (lo < hi) {
        int64_t mid = (lo + hi) >> 1;
        if (a[mid] < k) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}
__global__ void agg_part(const int64_t* pk, const double* qty, const int64_t* spk, int64_t np, int64_t nr, double* sum_q, double* cnt_q) {
    int64_t i = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    if (i >= nr) return;
    int64_t pkey = pk[i];
    int64_t pos = lower_bound(pkey, spk, np);
    if (pos < np && spk[pos] == pkey) {
        atomicAdd(&sum_q[pos], qty[i]);
        atomicAdd(&cnt_q[pos], 1.0);
    }
}
__global__ void calc_rev(const int64_t* pk, const double* qty, const double* price, const int64_t* spk, const double* sum_q, const double* cnt_q, int64_t np, int64_t nr, double* rev) {
    __shared__ double bs[BLOCK_SIZE];
    int64_t i = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    double r = 0.0;
    if (i < nr) {
        int64_t pkey = pk[i];
        int64_t pos = lower_bound(pkey, spk, np);
        if (pos < np && spk[pos] == pkey) {
            double c = cnt_q[pos];
            if (c > 0.0) {
                double avg_q = sum_q[pos] / c;
                if (qty[i] < 0.2 * avg_q) r = price[i];
            }
        }
    }
    bs[threadIdx.x] = r;
    for (int s = BLOCK_SIZE >> 1; s; s >>= 1) {
        if (threadIdx.x < s) bs[threadIdx.x] += bs[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(rev, bs[0]);
}
double q17_launcher(torch::Tensor pk, torch::Tensor qty, torch::Tensor price, torch::Tensor spk) {
    TORCH_CHECK(pk.is_cuda() && qty.is_cuda() && price.is_cuda() && spk.is_cuda());
    pk = pk.contiguous(); qty = qty.contiguous(); price = price.contiguous(); spk = spk.contiguous();
    int64_t nr = pk.size(0), np = spk.size(0);
    if (!nr || !np) return 0.0;
    auto opts = qty.options();
    auto sum_q = torch::zeros({np}, opts), cnt_q = torch::zeros({np}, opts);
    int g = (nr + BLOCK_SIZE - 1) / BLOCK_SIZE;
    agg_part<<<g, BLOCK_SIZE>>>(pk.data_ptr<int64_t>(), qty.data_ptr<double>(), spk.data_ptr<int64_t>(), np, nr, sum_q.data_ptr<double>(), cnt_q.data_ptr<double>());
    cudaDeviceSynchronize();
    auto rev = torch::zeros({1}, opts);
    calc_rev<<<g, BLOCK_SIZE>>>(pk.data_ptr<int64_t>(), qty.data_ptr<double>(), price.data_ptr<double>(), spk.data_ptr<int64_t>(), sum_q.data_ptr<double>(), cnt_q.data_ptr<double>(), np, nr, rev.data_ptr<double>());
    cudaDeviceSynchronize();
    return rev.item<double>();
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("q17_launcher", &q17_launcher, "Q17 CUDA"); }
'''

def _load_cuda() -> Any:
    d = tempfile.mkdtemp(prefix="q17_")
    p = os.path.join(d, "k.cu")
    os.makedirs(os.path.join(d, "b"), exist_ok=True)
    with open(p, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q17_cuda",
        sources=[p],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=os.path.join(d, "b")
    )

_EXT = _load_cuda()

def run_query(
    tables: dict[str, cudf.DataFrame],
    brand_val: str = "Brand#23",
    container_val: str = "MED BOX",
) -> float:
    """
    SQL: TPC-H Q17 - small-quantity order revenue for filtered parts.
    Runs: cuDF for part filter, then fused CUDA kernels for per-part aggregate + revenue.
    """
    df_part = tables["part"]
    mask = (df_part["p_brand"] == brand_val) & (df_part["p_container"] == container_val)
    part_keys = df_part[mask]["p_partkey"].to_cupy().get()
    sorted_keys = torch.from_numpy(np.sort(part_keys)).to(torch.int64).cuda()
    df_line = tables["lineitem"]
    pk = torch.from_numpy(df_line["l_partkey"].to_cupy().get()).to(torch.int64).cuda()
    qty = torch.from_numpy(df_line["l_quantity"].to_cupy().get()).to(torch.float64).cuda()
    price = torch.from_numpy(df_line["l_extendedprice"].to_cupy().get()).to(torch.float64).cuda()
    res = _EXT.q17_launcher(pk, qty, price, sorted_keys)
    return float(res / 7.0)
