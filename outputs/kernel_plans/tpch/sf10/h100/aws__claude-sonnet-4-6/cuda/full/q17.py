import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cstdint>

#define BLOCK_SIZE 1024

// Phase 1: For each lineitem row, check membership in filtered part set (sorted part_keys),
// accumulate per-part sum_qty and cnt_qty using atomic adds.
// part_keys must be sorted ascending.
__global__ void q17_phase1_kernel(
    const int64_t* __restrict__ l_partkey,
    const double* __restrict__ l_quantity,
    const int64_t* __restrict__ sorted_part_keys,
    int64_t n_parts,
    double* __restrict__ sum_qty,   // size n_parts
    double* __restrict__ cnt_qty,   // size n_parts
    int64_t n_rows
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_rows) return;

    int64_t pk = l_partkey[idx];
    double qty = l_quantity[idx];

    // Binary search in sorted_part_keys
    int64_t lo = 0, hi = n_parts - 1, pos = -1;
    while (lo <= hi) {
        int64_t mid = (lo + hi) >> 1;
        int64_t v = sorted_part_keys[mid];
        if (v == pk) { pos = mid; break; }
        else if (v < pk) lo = mid + 1;
        else hi = mid - 1;
    }
    if (pos < 0) return;

    atomicAdd(&sum_qty[pos], qty);
    atomicAdd(&cnt_qty[pos], 1.0);
}

// Phase 2: For each lineitem row that belongs to filtered parts and passes the
// quantity threshold, accumulate its extendedprice.
__global__ void q17_phase2_kernel(
    const int64_t* __restrict__ l_partkey,
    const double* __restrict__ l_quantity,
    const double* __restrict__ l_extendedprice,
    const int64_t* __restrict__ sorted_part_keys,
    const double* __restrict__ avg_qty,   // per-part avg quantities (indexed by part position)
    int64_t n_parts,
    double* __restrict__ out_ptr,
    int64_t n_rows
) {
    __shared__ double block_sum[BLOCK_SIZE];

    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    double my_val = 0.0;

    if (idx < n_rows) {
        int64_t pk = l_partkey[idx];
        double qty = l_quantity[idx];

        // Binary search in sorted_part_keys
        int64_t lo = 0, hi = n_parts - 1, pos = -1;
        while (lo <= hi) {
            int64_t mid = (lo + hi) >> 1;
            int64_t v = sorted_part_keys[mid];
            if (v == pk) { pos = mid; break; }
            else if (v < pk) lo = mid + 1;
            else hi = mid - 1;
        }

        if (pos >= 0) {
            double threshold = 0.2 * avg_qty[pos];
            if (qty < threshold) {
                my_val = l_extendedprice[idx];
            }
        }
    }

    block_sum[threadIdx.x] = my_val;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s)
            block_sum[threadIdx.x] += block_sum[threadIdx.x + s];
        __syncthreads();
    }

    if (threadIdx.x == 0)
        atomicAdd(out_ptr, block_sum[0]);
}

double q17_launcher(
    torch::Tensor l_partkey,
    torch::Tensor l_quantity,
    torch::Tensor l_extendedprice,
    torch::Tensor sorted_part_keys
) {
    TORCH_CHECK(l_quantity.scalar_type() == torch::kFloat64, "l_quantity must be float64");
    TORCH_CHECK(l_extendedprice.scalar_type() == torch::kFloat64, "l_extendedprice must be float64");
    TORCH_CHECK(l_partkey.scalar_type() == torch::kInt64, "l_partkey must be int64");
    TORCH_CHECK(sorted_part_keys.scalar_type() == torch::kInt64, "sorted_part_keys must be int64");

    // Ensure contiguous CUDA tensors
    l_partkey = l_partkey.contiguous().cuda();
    l_quantity = l_quantity.contiguous().cuda();
    l_extendedprice = l_extendedprice.contiguous().cuda();
    sorted_part_keys = sorted_part_keys.contiguous().cuda();

    int64_t n_rows = l_partkey.numel();
    int64_t n_parts = sorted_part_keys.numel();

    // Phase 1: compute per-part sum_qty and cnt_qty
    auto opts = torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCUDA);
    auto sum_qty = torch::zeros({n_parts}, opts);
    auto cnt_qty = torch::zeros({n_parts}, opts);

    int blocks1 = (int)((n_rows + BLOCK_SIZE - 1) / BLOCK_SIZE);
    q17_phase1_kernel<<<blocks1, BLOCK_SIZE>>>(
        l_partkey.data_ptr<int64_t>(),
        l_quantity.data_ptr<double>(),
        sorted_part_keys.data_ptr<int64_t>(),
        n_parts,
        sum_qty.data_ptr<double>(),
        cnt_qty.data_ptr<double>(),
        n_rows
    );
    cudaDeviceSynchronize();

    // Compute per-part avg_qty on GPU: avg = sum / max(cnt, 1)
    auto avg_qty = sum_qty / cnt_qty.clamp_min(1.0);

    // Phase 2: filter + aggregate extendedprice
    auto out = torch::zeros({1}, opts);
    int blocks2 = (int)((n_rows + BLOCK_SIZE - 1) / BLOCK_SIZE);
    q17_phase2_kernel<<<blocks2, BLOCK_SIZE>>>(
        l_partkey.data_ptr<int64_t>(),
        l_quantity.data_ptr<double>(),
        l_extendedprice.data_ptr<double>(),
        sorted_part_keys.data_ptr<int64_t>(),
        avg_qty.data_ptr<double>(),
        n_parts,
        out.data_ptr<double>(),
        n_rows
    );
    cudaDeviceSynchronize();

    return out.item<double>() / 7.0;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q17_launcher", &q17_launcher, "TPC-H Q17 avg_yearly (CUDA, two-phase fused)");
}
'''

def _load_cuda():
    """Write CUDA source to disk, compile once via torch.utils.cpp_extension.load."""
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
        verbose=False,
    )

_EXT = _load_cuda()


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

    Description:
        TPC-H Q17. Computes avg_yearly: small-quantity order revenue for parts
        of a given brand and container.

        Pipeline:
        1. cuDF: filter part table by p_brand and p_container (string ops, small dim).
        2. GPU (CUDA): two-phase fused kernel on the full lineitem table.
           - Phase 1: one pass over all lineitem rows — binary-search each row's partkey
             in a sorted array of filtered part keys; accumulate per-part sum_qty and
             cnt_qty via atomicAdd (binary search keeps memory-bound pressure low).
           - Phase 2: second pass — recheck membership + compare l_quantity < 0.2*avg_qty
             (looked up by binary search position) + block-reduce extendedprice, one
             atomicAdd per block.
           Both phases are memory-bound on HBM3; fusing the predicate and projection
           avoids materializing intermediate filtered arrays and extra passes.
        3. Division by 7.0 in the C++ launcher before returning.

    Params:
        tables: dict mapping table names to cudf.DataFrames.
        brand_val (str): p_brand filter literal (default 'Brand#23').
        container_val (str): p_container filter literal (default 'MED BOX').
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    # cuDF: filter part table (string comparison, small table)
    part_mask = (df_part["p_brand"] == brand_val) & (df_part["p_container"] == container_val)
    df_part_f = df_part[part_mask]

    # Build sorted part keys tensor
    part_keys_series = df_part_f["p_partkey"].sort_values().reset_index(drop=True)
    sorted_part_keys_t = torch.as_tensor(
        part_keys_series.to_cupy(), dtype=torch.int64
    )

    if sorted_part_keys_t.numel() == 0:
        return 0.0

    # Transfer lineitem columns to GPU tensors (already on GPU via CuPy zero-copy)
    l_partkey_t = torch.as_tensor(df_lineitem["l_partkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    l_extendedprice_t = torch.as_tensor(
        df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64
    )

    # Two-phase fused CUDA kernel: phase1 (avg_qty) + phase2 (conditional sum) + /7
    result = _EXT.q17_launcher(
        l_partkey_t,
        l_quantity_t,
        l_extendedprice_t,
        sorted_part_keys_t,
    )
    return float(result)
