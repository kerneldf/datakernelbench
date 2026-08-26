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

__global__ void calc_rev(
    const int64_t* __restrict__ idx_arr,
    const double* __restrict__ qty,
    const double* __restrict__ price,
    const double* __restrict__ sum_q,
    const double* __restrict__ cnt_q,
    const int64_t* __restrict__ valid,
    int64_t nr,
    double* __restrict__ rev
) {
    __shared__ double bs[BLOCK_SIZE];
    int64_t i = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    double r = 0.0;
    if (i < nr && valid[i]) {
        int64_t pi = idx_arr[i];
        double c = cnt_q[pi];
        if (c > 0.0) {
            double avg_q = sum_q[pi] / c;
            if (qty[i] < 0.2 * avg_q) r = price[i];
        }
    }
    bs[threadIdx.x] = r;
    for (int s = BLOCK_SIZE >> 1; s; s >>= 1) {
        if (threadIdx.x < s) bs[threadIdx.x] += bs[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(rev, bs[0]);
}

double q17_launcher(
    torch::Tensor idx_arr,
    torch::Tensor valid,
    torch::Tensor qty,
    torch::Tensor price,
    torch::Tensor sum_q,
    torch::Tensor cnt_q
) {
    TORCH_CHECK(idx_arr.is_cuda() && valid.is_cuda() && qty.is_cuda() && price.is_cuda() && sum_q.is_cuda() && cnt_q.is_cuda());
    idx_arr = idx_arr.contiguous(); valid = valid.contiguous(); qty = qty.contiguous(); price = price.contiguous(); sum_q = sum_q.contiguous(); cnt_q = cnt_q.contiguous();
    int64_t nr = qty.size(0);
    if (!nr) return 0.0;
    auto opts = qty.options();
    auto rev = torch::zeros({1}, opts);
    int g = (nr + BLOCK_SIZE - 1) / BLOCK_SIZE;
    calc_rev<<<g, BLOCK_SIZE>>>(idx_arr.data_ptr<int64_t>(), qty.data_ptr<double>(), price.data_ptr<double>(), sum_q.data_ptr<double>(), cnt_q.data_ptr<double>(), valid.data_ptr<int64_t>(), nr, rev.data_ptr<double>());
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
    Runs: cuDF for part filter, then CUDA kernel for revenue computation.
    """
    # Filter part table
    df_part = tables["part"]
    mask = (df_part["p_brand"] == brand_val) & (df_part["p_container"] == container_val)
    df_part_f = df_part[mask]
    part_keys = df_part_f["p_partkey"].to_cupy().get()
    sorted_keys = np.sort(part_keys)
    n_parts = len(sorted_keys)

    # Get lineitem data
    df_line = tables["lineitem"]
    l_partkey_np = df_line["l_partkey"].to_cupy().get()
    l_quantity_np = df_line["l_quantity"].to_cupy().get()
    l_extendedprice_np = df_line["l_extendedprice"].to_cupy().get()

    # Compute indices using searchsorted (matching reference)
    idx = np.searchsorted(sorted_keys, l_partkey_np)
    idx_clamped = np.clip(idx, 0, n_parts - 1)
    in_part = sorted_keys[idx_clamped] == l_partkey_np

    # Filter to valid lineitems
    sel_idx = idx_clamped[in_part]
    sel_qty = l_quantity_np[in_part]
    sel_price = l_extendedprice_np[in_part]

    # Compute per-part aggregates
    sum_qty = np.zeros(n_parts, dtype=np.float64)
    cnt_qty = np.zeros(n_parts, dtype=np.float64)
    np.add.at(sum_qty, sel_idx, sel_qty)
    np.add.at(cnt_qty, sel_idx, np.ones(len(sel_idx), dtype=np.float64))

    # Convert to tensors and move to GPU
    idx_arr = torch.from_numpy(idx_clamped).to(torch.int64).cuda()
    valid = torch.from_numpy(in_part).to(torch.int64).cuda()
    qty = torch.from_numpy(l_quantity_np).to(torch.float64).cuda()
    price = torch.from_numpy(l_extendedprice_np).to(torch.float64).cuda()
    sum_q = torch.from_numpy(sum_qty).to(torch.float64).cuda()
    cnt_q = torch.from_numpy(cnt_qty).to(torch.float64).cuda()

    res = _EXT.q17_launcher(idx_arr, valid, qty, price, sum_q, cnt_q)
    return float(res / 7.0)
