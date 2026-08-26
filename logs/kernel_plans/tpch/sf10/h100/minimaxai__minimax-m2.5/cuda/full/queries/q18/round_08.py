import os
import tempfile
from typing import Dict, Tuple

import cudf
import torch
from torch.utils.cpp_extension import load


# -------------------------------------------------------------------------
# CUDA source: fused sort + block-reduce + filter for per-order sums.
# Uses block shared-memory reduction for efficiency.
# -------------------------------------------------------------------------
_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <thrust/sort.h>
#include <thrust/device_vector.h>
#include <thrust/device_ptr.h>
#include <thrust/copy.h>
#include <thrust/unique.h>

#define BLOCK_SIZE 1024

// Kernel: compute group sums after sorting, using block reduction
// Then filter groups where sum > threshold in a second pass
__global__ void compute_group_sums_filter(
    const int64_t* __restrict__ sorted_keys,
    const double*   __restrict__ sorted_vals,
    const double threshold,
    int64_t n,
    int64_t* __restrict__ out_keys,
    double*   __restrict__ out_sums,
    unsigned long long* __restrict__ out_count)
{
    __shared__ int64_t s_keys[BLOCK_SIZE];
    __shared__ double  s_vals[BLOCK_SIZE];
    
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Load data
    if (idx < n) {
        s_keys[threadIdx.x] = sorted_keys[idx];
        s_vals[threadIdx.x] = sorted_vals[idx];
    } else {
        s_keys[threadIdx.x] = 0;
        s_vals[threadIdx.x] = 0.0;
    }
    __syncthreads();
    
    // Each block handles a contiguous segment
    // First thread checks if this is start of a new group
    bool is_group_start = (threadIdx.x == 0) || (idx > 0 && sorted_keys[idx] != sorted_keys[idx-1]);
    
    // Simple sequential scan within block to compute sums
    if (threadIdx.x < blockDim.x && idx < n) {
        double my_sum = s_vals[threadIdx.x];
        int64_t my_key = s_keys[threadIdx.x];
        
        // Look forward to find group end within block
        for (int t = threadIdx.x + 1; t < BLOCK_SIZE && (idx + t - threadIdx.x) < n; t++) {
            if (s_keys[t] != my_key) break;
            my_sum += s_vals[t];
        }
        
        // First thread of group writes result
        if (is_group_start && my_sum > threshold) {
            unsigned long long pos = atomicAdd(out_count, 1ULL);
            out_keys[pos] = my_key;
            out_sums[pos] = my_sum;
        }
    }
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> q18_launcher(
    torch::Tensor orderkeys,
    torch::Tensor quantities,
    double threshold)
{
    TORCH_CHECK(orderkeys.is_cuda(), "orderkeys must be CUDA tensor");
    TORCH_CHECK(quantities.is_cuda(), "quantities must be CUDA tensor");
    TORCH_CHECK(orderkeys.scalar_type() == torch::kInt64);
    TORCH_CHECK(quantities.scalar_type() == torch::kFloat64);

    orderkeys = orderkeys.contiguous();
    quantities = quantities.contiguous();

    int64_t n = orderkeys.size(0);

    // Sort by key using Thrust
    thrust::device_ptr<int64_t> keys_ptr =
        thrust::device_pointer_cast(orderkeys.data_ptr<int64_t>());
    thrust::device_ptr<double> vals_ptr =
        thrust::device_pointer_cast(quantities.data_ptr<double>());
    thrust::sort_by_key(keys_ptr, keys_ptr + n, vals_ptr);

    // Allocate output buffers (max possible = n)
    torch::Tensor out_keys = torch::empty({n}, orderkeys.options());
    torch::Tensor out_sums = torch::empty({n}, quantities.options());
    torch::Tensor out_count_t = torch::zeros({1}, torch::kInt64);
    unsigned long long* out_count_ptr = 
        (unsigned long long*)out_count_t.data_ptr<int64_t>();

    int64_t grid = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    compute_group_sums_filter<<<grid, BLOCK_SIZE>>>(
        orderkeys.data_ptr<int64_t>(),
        quantities.data_ptr<double>(),
        threshold,
        n,
        out_keys.data_ptr<int64_t>(),
        out_sums.data_ptr<double>(),
        out_count_ptr);
    cudaDeviceSynchronize();

    unsigned long long big_count = *out_count_ptr;

    // Trim to actual count
    out_keys = out_keys.slice(0, 0, big_count);
    out_sums = out_sums.slice(0, 0, big_count);

    // For unique_keys, use thrust::unique on a copy
    thrust::device_vector<int64_t> sorted_keys_copy(n);
    thrust::copy(keys_ptr, keys_ptr + n, sorted_keys_copy.begin());
    
    // Use thrust::unique to get unique count
    auto new_end = thrust::unique(sorted_keys_copy.begin(), sorted_keys_copy.end());
    size_t unique_count = thrust::distance(sorted_keys_copy.begin(), new_end);

    torch::Tensor unique_out = torch::empty({static_cast<long>(unique_count)},
                                            orderkeys.options());
    thrust::copy(sorted_keys_copy.begin(), new_end, unique_out.data_ptr<int64_t>());

    return std::make_tuple(out_keys, out_sums, unique_out);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q18_launcher", &q18_launcher,
          "Sort + block reduce + filter for per-order sums (CUDA)");
}
'''


def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q18_cuda_")
    cu_path = os.path.join(tmpdir, "_q18_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q18_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )


_EXT = _load_cuda()


def _query_core(
    l_orderkey: torch.Tensor,
    l_quantity: torch.Tensor,
    qty_threshold: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    GPU-accelerated aggregation using sort + block reduction + filter.
    Returns big_keys, big_sums, unique_keys.
    """
    l_orderkey = l_orderkey.contiguous()
    l_quantity = l_quantity.contiguous()

    big_keys, big_sums, unique_keys = _EXT.q18_launcher(
        l_orderkey, l_quantity, float(qty_threshold)
    )
    return big_keys, big_sums, unique_keys


def run_query(
    tables: Dict[str, cudf.DataFrame],
    qty_threshold: float = 300.0,
    limit: int = 100,
) -> cudf.DataFrame:
    """
    SQL: TPC-H Q18 - top 100 customers with largest-quantity orders.
    
    Description: GPU-accelerated aggregation using CUDA sort + block reduction.
    The hot path (group-by sum + filter on lineitem) runs entirely on GPU.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    # Convert to CUDA tensors
    l_orderkey_t = torch.as_tensor(
        df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64, device="cuda"
    )
    l_quantity_t = torch.as_tensor(
        df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64, device="cuda"
    )

    big_keys_t, big_sums_t, _ = _query_core(
        l_orderkey_t, l_quantity_t, float(qty_threshold)
    )

    df_big = cudf.DataFrame({
        "o_orderkey": cudf.Series(big_keys_t),
        "sum_qty": cudf.Series(big_sums_t),
    })

    orders_filtered = df_orders.merge(
        df_big, left_on="o_orderkey", right_on="o_orderkey", how="inner"
    )
    joined = orders_filtered.merge(
        df_customer[["c_custkey", "c_name"]],
        left_on="o_custkey", right_on="c_custkey", how="inner"
    )

    ordered = joined.sort_values(
        by=["o_totalprice", "o_orderdate"], ascending=[False, True]
    ).head(limit)

    result = cudf.DataFrame({
        "c_name": ordered["c_name"].reset_index(drop=True),
        "c_custkey": ordered["c_custkey"].reset_index(drop=True),
        "o_orderkey": ordered["o_orderkey"].reset_index(drop=True),
        "o_orderdate": ordered["o_orderdate"].reset_index(drop=True),
        "o_totalprice": ordered["o_totalprice"].reset_index(drop=True),
        "sum(l_quantity)": ordered["sum_qty"].reset_index(drop=True),
    })
    return result
