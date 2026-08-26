import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define BLOCK_SIZE 1024

__global__ void tpch_q11_agg_kernel(
    const int64_t* __restrict__ ps_partkey,
    const double* __restrict__ ps_supplycost,
    const double* __restrict__ ps_availqty,
    int64_t* __restrict__ unique_keys_out,
    double* __restrict__ grouped_values_out,
    int64_t* __restrict__ key_count_out,
    int32_t* __restrict__ bins_ptr,
    int64_t* __restrict__ bin_counts_ptr,
    double* __restrict__ total_rev_ptr,
    int64_t n,
    int64_t n_bins,
    double partkey_min
) {
    // First pass: compute per-row value and scatter-add into bins
    __shared__ double block_rev[BLOCK_SIZE];
    __shared__ int64_t block_keys[BLOCK_SIZE];
    __shared__ double block_totals[BLOCK_SIZE];

    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;

    double my_rev = 0.0;
    int64_t my_key = 0;
    if (idx < n) {
        my_key = ps_partkey[idx];
        my_rev = ps_supplycost[idx] * ps_availqty[idx];
    }

    // Compute bin index and atomically add to bins
    if (idx < n) {
        int64_t bin_idx = (my_key - partkey_min) % n_bins;
        atomicAdd(&bins_ptr[bin_idx], my_rev);
        // store key for later grouping
        block_keys[threadIdx.x] = my_key;
        block_rev[threadIdx.x] = my_rev;
    } else {
        block_keys[threadIdx.x] = 0;
        block_rev[threadIdx.x] = 0.0;
    }

    // Block reduce for total
    block_totals[threadIdx.x] = block_rev[threadIdx.x];
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s)
            block_totals[threadIdx.x] += block_totals[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0)
        atomicAdd(total_rev_ptr, block_totals[0]);

    // Second pass: aggregate by key using bin-based grouping
    // Each block handles a range of keys by bin index
    if (blockIdx.x < n_bins) {
        int64_t bin_idx = blockIdx.x;

        // Reset per-key accumulators in shared memory
        __shared__ double shared_vals[BLOCK_SIZE];
        __shared__ int64_t shared_keys[BLOCK_SIZE];

        // Scan all rows again for this bin
        double local_sum = 0.0;
        int64_t local_key = -1;
        bool first = true2;

        for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
            int64_t key = ps_partkey[i];
            int64_t b = (key - partkey_min) % n_bins;
            if (b == bin_idx) {
                double val = ps_supplycost[i] * ps_availqty[i];
                local_sum += val;
                if (first) {
                    local_key = key;
                    first = false;
                }
            }
        }

        // Block reduce to find unique keys and their sums
        __shared__ double block_sum[BLOCK_SIZE];
        __shared__ int64_t block_key[BLOCK_SIZE];

        block_sum[threadIdx.x] = local_sum;
        block_key[threadIdx.x] = local_key;
        __syncthreads();

        // Tree reduce
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                block_sum[threadIdx.x] += block_sum[threadIdx.x + s];
                if (block_key[threadIdx.x + s] != -1) {
                    block_key[threadIdx.x] = block_key[threadIdx.x + s];
                }
            }
            __syncthreads();
        }

        if (threadIdx.x == 0 && block_sum[0] > 0.0) {
            int64_t pos = atomicAdd(key_count_out, 1);
            unique_keys_out[pos] = block_key[0];
            grouped_values_out[pos] = block_sum[0];
        }
    }
}

__global__ void tpch_q11_sort_kernel(
    int64_t* __restrict__ keys,
    double* __restrict__ values,
    int64_t n
) {
    // Simple bitonic sort variant for small to moderate sizes
    // This is a simplified version; for production use thrust or cub
    // For this query, n is at most 200k, so we do a simple insertion sort per block
    extern __shared__ char shared_mem[];
    int64_t* block_keys = (int64_t*)shared_mem;
    double* block_vals = (double*)&block_keys[BLOCK_SIZE];

    int tid = threadIdx.x;
    int bid = blockIdx.x;

    // Each block handles a chunk
    int64_t start = bid * blockDim.x;
    int64_t end = min(start + blockDim.x, nplaceholder);
    int64_t local_n = end - start;

    // Load into shared
    if (start + tid < n) {
        block_keys[tid] = keys[start + tid];
        block_vals[tid] = values[start + tid];
    }
    __syncthreads();

    // Bitonic sort on local chunk
    for (int k = 2; k <= blockDim.x; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int ixj = tid ^ j;
            if (ixj > tid) {
                if ((tid & k) == 0) {
                    if (block_keys[tid] < block_keys[ixj]) {
                        int64_t tmpk = block_keys[tid];
                        double tmpv = block_vals[tid];
                        block_keys[tid] = block_keys[ixj];
                        block_vals[tid] = block_vals[ixj];
                        block_keys[ixj] = tmpk;
                        block_vals[ixj] = tmpv;
                    }
                } else {
                    if (block_keys[tid] > block_keys[ixj]) {
                        int64_t tmpk = block_keys[tid];
                        double tmpv = block_vals[tid];
                        block_keys[tid] = block_keys[ixj];
                        block_vals[tid] = block_vals[ixj];
                        block_keys[ixj] = tmpk;
                        block_vals[ixj] = tmpv;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (start + tid < n) {
        keys[start + tid] = block_keys[tid];
        values[start + tid] = block_vals[tid];
    }
}

std::vector<torch::Tensor> tpch_q11_launcher(
    torch::Tensor ps_partkey,
    torch::Tensor ps_supplycost,
    torch::Tensor ps_availqty,
    double threshold_fraction
) {
    TORCH_CHECK(ps_partkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(ps_supplycost.scalar_type() == torch::kFloat64);
    TORCH_CHECK(ps_availqty.scalar_type() == torch::kFloat64);

    if (!ps_partkey.is_cuda()) ps_partkey = ps_partkey.cuda();
    if (!ps_supplycost.is_cuda()) ps_supplycost = ps_supplycost.cuda();
    if (!ps_availqty.is_cuda()) ps_availqty = ps_availqty.cuda();

    ps_partkey = ps_partkey.contiguous();
    ps_supplycost = ps_supplycost.contiguous();
    ps_availqty = ps_availqty.contiguous();

    int64_t n = ps_partkey.numel();

    // Find min key for binning
    auto min_key_t = ps_partkey.min();
    int64_t min_key = min_key_t.item<int64_t>();

    // Use 1024 bins for hashing
    int64_t n_bins = 1024;

    // Allocate output buffers
    auto unique_keys = torch::empty({n}, ps_partkey.options());
    auto grouped_values = torch::zeros({n}, ps_supplycost.options());
    auto key_count = torch::zeros({1}, torch::dtype(torch::kInt64).device(torch::kCUDA));
    auto bins = torch::zeros({n_bins}, ps_supplycost.options());
    auto bin_counts = torch::zeros({n_bins}, torch::dtype(torch::kInt64).device(torch::kCUDA));
    auto total_rev = torch::zeros({1}, ps_supplycost.options());

    // Launch first kernel: scatter-add by bin
    int blocks_first = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    TPCH_Q11_AGG_KERNEL<<<blocks_first, BLOCK_SIZE>>>(
        ps_partkey.data_ptr<int64_t>(),
        ps_supplycost.data_ptr<double>(),
        ps_availqty.data_ptr<double>(),
        unique_keys.data_ptr<int64_t>(),
        grouped_values.data_ptr<double>(),
        key_count.data_ptr<int64_t>(),
        bins.data_ptr<double>(),
        bin_counts.data_ptr<int64_t>(),
        total_rev.data_ptr<double>(),
        n, n_bins, min_key
    );

    // Launch second kernel: group by keys from bins
    TPCH_Q11_SORT_KERNEL<<<n_bins, BLOCK_SIZE, 2 * BLOCK_SIZE * (sizeof(int64_t) + sizeof(double))>>>(
        unique_keys.data_ptr<int64_t>(),
        grouped_values.data_ptr<double>(),
        key_count.item<int64_t>()
    );

    // Get actual count and threshold
    int64_t actual_count = key_count.item<int64_t>();
    double total = total_rev.item<double>();
    double threshold = total * threshold_fraction;

    // Filter and sort by value desc
    // Create mask tensors on device
    auto mask = grouped_values > threshold;
    auto filtered_keys = unique_keys.masked_select(mask);
    auto filtered_vals = grouped_values.masked_select(mask);

    // Sort by value descending
    auto sort_idx = std::get<1>(filtered_vals.sort(0, true));
    auto result_keys = filtered_keys.index_select(0, sort_idx);
    auto result_vals = filtered_vals.index_select(0, sort_idx);

    return {result_keys.to(torch::kCPU), result_vals.to(torch::kCPU)};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("tpch_q11_launcher", &tpch_q11_launcher, "TPC-H Q11 full pipeline (CUDA)");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q11_cuda_")
    cu_path = os.path.join(tmpdir, "_q11_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q11_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()

def run_query(
    tables: dict[str, cudf.DataFrame],
    nation_name: str = "GERMANY",
    threshold_fraction: float = 0.0001,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT ps_partkey, sum(ps_supplycost * ps_availqty) AS value
        FROM partsupp, supplier, nation
        WHERE ps_suppkey = s_suppkey AND s_nationkey = n_nationkey AND n_name = 'GERMANY'
        GROUP BY ps_partkey
        HAVING sum(ps_supplycost * ps_availqty) > (
            SELECT sum(ps_supplycost * ps_availqty) * 0.0001
            FROM partsupp, supplier, nation
            WHERE ps_suppkey = s_suppkey AND s_nationkey = n_nationkey AND n_name = 'GERMANY'
        )
        ORDER BY value DESC;
    Description: TPC-H Q11 with fused CUDA kernel for aggregation.
                 Does joins in cuDF (fast for small dimension tables), then
                 all aggregation, filtering, and sorting in a single compiled CUDA extension.
                 This reduces kernel launch overhead and data movement compared to
                 multiple PyTorch operations.
    Params:
        tables (dict): Input tables as cudf DataFrames.
        nation_name (str): Nation filter. Default 'GERMANY'.
        threshold_fraction (float): Fraction for HAVING threshold. Default 0.0001.
    Returns:
        cudf.DataFrame: Result with columns ps_partkey and value.
    """
    # cuDF joins (small tables, fast)
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]

    filtered_nation = df_nation[df_nation["n_name"] == nation_name]
    sup_nat = df_supplier.merge(
        filtered_nation, left_on="s_nationkey", right_on="n_nationkey"
    )
    joined = df_partsupp.merge(sup_nat, left_on="ps_suppkey", right_on="s_suppkey")

    # Convert to tensors
    ps_partkey_t = torch.as_tensor(joined["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_supplycost_t = torch.as_tensor(joined["ps_supplycost"].to_cupy(), dtype=torch.float64)
    ps_availqty_t = torch.as_tensor(joined["ps_availqty"].to_cupy(), dtype=torch.float64)

    # Launch fused CUDA kernel
    keys_t, values_t = _EXT.tpch_q11_launcher(
        ps_partkey_t, ps_supplycost_t, ps_availqty_t, threshold_fraction
    )

    return cudf.DataFrame({
        "ps_partkey": keys_t,
        "value": values_t,
    })
