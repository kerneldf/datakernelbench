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

__global__ void q18_count_orders_kernel(
    const int64_t* __restrict__ orderkey_ptr,
    const double* __restrict__ quantity_ptr,
    double* __restrict__ out_sums_ptr,
    int64_t n_elements
) {
    __shared__ double block_qty[BLOCK_SIZE];
    __shared__ int64_t block_key[BLOCK_SIZE];
    
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n_elements) {
        block_key[threadIdx.x] = orderkey_ptr[idx];
        block_qty[threadIdx.x] = quantity_ptr[idx];
    } else {
        block_key[threadIdx.x] = -1;
        block_qty[threadIdx.x] = 0.0;
    }
    __syncthreads();
    
    // Sort block by key (bitonic sort for the block)
    for (int len = 2; len <= blockDim.x; len <<= 1) {
        for (int stride = len >> 1; stride > 0; stride >>= 1) {
            int idx_lo = threadIdx.x;
            int idx_hi = idx_lo ^ stride;
            if (idx_hi > idx_lo) {
                bool ascending = ((idx_lo & len) == 0);
                int64_t key_lo = block_key[idx_lo];
                int64_t key_hi = block_key[idx_hi];
                double qty_lo = block_qty[idx_lo];
                double qty_hi = block_qty[idx_hi];
                
                bool swap = ascending ? (key_lo > key_hi && key_hi != -1) : (key_lo < key_hi && key_lo != -1);
                if (swap) {
                    block_key[idx_lo] = key_hi;
                    block_key[idx_hi] = key_lo;
                    block_qty[idx_lo] = qty_hi;
                    block_qty[idx_hi] = qty_lo;
                }
            }
            __syncthreads();
        }
    }
    
    // Now reduce within groups in the sorted block
    if (threadIdx.x > 0 && block_key[threadIdx.x] == block_key[threadIdx.x - 1]) {
        // This thread's element is part of a group - accumulate in previous thread's slot
        // We'll do this accumulatively from right to left
    }
    
    // Simple approach: each thread checks if it's the start of a group and atomically adds
    if (idx < n_elements) {
        bool is_group_start = (idx == 0) || (orderkey_ptr[idx] != orderkey_ptr[idx - 1]);
        if (is_group_start) {
            // Scan forward to sum this group
            double group_sum = quantity_ptr[idx];
            int64_t group_key = orderkey_ptr[idx];
            int64_t j = idx + 1;
            while (j < n_elements && orderkey_ptr[j] == group_key) {
                group_sum += quantity_ptr[j];
                j++;
            }
            // Atomic add to the output for this group key
            // Use a simple hash to store in output - here we use atomicAdd for the sum
            atomicAdd(&out_sums_ptr[idx], group_sum);
        }
    }
}

// Actual kernel: sort keys once, then scan for sums, filter by threshold
__global__ void q18_filter_orders_kernel(
    const int64_t* __restrict__ orderkey_ptr,
    const double* __restrict__ quantity_ptr,
    double* __restrict__ out_result_keys,
    double* __restrict__ out_result_sums,
    int64_t* __restrict__ out_count_ptr,
    double qty_threshold,
    int64_t n_elements
) {
    extern __shared__ char smem[];
    int64_t* smem_keys = reinterpret_cast<int64_t*>(smem);
    double* smem_vals = reinterpret_cast<double*>(smem + blockDim.x * sizeof(int64_t));
    
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t tid = threadIdx.x;
    
    smem_keys[tid] = (idx < n_elements) ? orderkey_ptr[idx] : INT64_MAX;
    smem_vals[tid] = (idx < n_elements) ? quantity_ptr[idx] : 0.0;
    __syncthreads();
    
    // Bitonic sort block by key
    for (int len = 2; len <= blockDim.x; len <<= 1) {
        for (int stride = len >> 1; stride > 0; stride >>= 1) {
            int lo = tid ^ stride;
            if (lo > tid) {
                bool ascending = ((tid & len) == 0);
                int64_t k1 = smem_keys[tid];
                int64_t k2 = smem_keys[lo];
                double v1 = smem_vals[tid];
                double v2 = smem_vals[lo];
                
                bool swap = ascending ? (k1 > k2) : (k1 < k2);
                if (swap && k2 != INT64_MAX) {
                    smem_keys[tid] = k2;
                    smem_vals[tid] = v2;
                    smem_keys[lo] = k1;
                    smem_vals[lo] = v1;
                }
            }
            __syncthreads();
        }
    }
    
    // Now find group boundaries and compute local sums
    double local_sum = (idx < n_elements) ? quantity_ptr[idx] : 0.0;
    // Wait for all to be ready
    __syncthreads();
    
    // Scan for groups in the sorted block and write qualifying results
    if (tid == 0) {
        int64_t n = blockDim.x;
        int64_t i = 0;
        while (i < n && smem_keys[i] != INT64_MAX) {
            int64_t key = smem_keys[i];
            double sum = 0.0;
            while (i < n && smem_keys[i] == key) {
                sum += smem_vals[i];
                i++;
            }
            if (sum > qty_threshold) {
                int64_t write_idx = atomicAdd(out_count_ptr, 1);
                out_result_keys[write_idx] = key;
                out_result_sums[write_idx] = sum;
            }
        }
    }
}

// Simpler approach: use atomic operation per unique key
__global__ void q18_first_pass(
    const int64_t* __restrict__ orderkey_ptr,
    const double* __restrict__ quantity_ptr,
    int64_t* __restrict__ unique_keys,
    double* __restrict__ sum_quantities,
    int32_t* __restrict__ key_count,
    double qty_threshold,
    int64_t n_elements
) {
    extern __shared__ char smem[];
    int64_t* smem_keys = reinterpret_cast<int64_t*>(smem);
    double* smem_vals = reinterpret_cast<double*>(smem + blockDim.x * sizeof(int64_t));
    
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t tid = threadIdx.x;
    
    // Load data
    int64_t key = (idx < n_elements) ? orderkey_ptr[idx] : -1;
    double qty = (idx < n_elements) ? quantity_ptr[idx] : 0.0;
    
    smem_keys[tid] = key;
    smem_vals[tid] = qty;
    __syncthreads();
    
    // For each thread that is the first occurrence of its key in this block, atomic add to global
    if (tid == 0 || smem_keys[tid] != smem_keys[tid - 1]) {
        if (key != -1) {
            // Radix-sort the keys to find their index
            // Simple: atomic CAS to assign each key a position
            int32_t pos = atomicAdd(key_count, 1);
            unique_keys[pos] = key;
            sum_quantities[pos] = qty;
        }
    }
}

// Two-pass approach: first pass counts unique keys and aggregates, second filters
__global__ void q18_pass1(
    const int64_t* __restrict__ orderkey_ptr,
    const double* __restrict__ quantity_ptr,
    int64_t* __restrict__ out_keys,
    double* __restrict__ out_sums,
    int64_t* __restrict__ out_unique_count,
    int64_t n_elements
) {
    __shared__ int64_t smem_keys[BLOCK_SIZE];
    __shared__ double smem_qty[BLOCK_SIZE];
    
    int64_t tid = threadIdx.x;
    int64_t idx = blockIdx.x * blockDim.x + tid;
    
    int64_t key = (idx < n_elements) ? orderkey_ptr[idx] : INT64_MAX;
    double qty = (idx < n_elements) ? quantity_ptr[idx] : 0.0;
    smem_keys[tid] = key;
    smem_qty[tid] = qty;
    __syncthreads();
    
    // Insertion-sort the shared memory by key (small block size)
    for (int i = 1; i < blockDim.x; i++) {
        int64_t tmp_key = smem_keys[i];
        double tmp_qty = smem_qty[i];
        int j = i - 1;
        while (j >= 0 && smem_keys[j] > tmp_key) {
            smem_keys[j + 1] = smem_keys[j];
            smem_qty[j + 1] = smem_qty[j];
            j--;
        }
        smem_keys[j + 1] = tmp_key;
        smem_qty[j + 1] = tmp_qty;
    }
    __syncthreads();
    
    // Merge consecutive same keys
    if (tid < blockDim.x && smem_keys[tid] != INT64_MAX) {
        if (tid == 0 || smem_keys[tid] != smem_keys[tid - 1]) {
            double group_sum = smem_qty[tid];
            int j = tid + 1;
            while (j < blockDim.x && smem_keys[j] == smem_keys[tid]) {
                group_sum += smem_qty[j];
                j++;
            }
            int64_t write_pos = atomicAdd(out_unique_count, 1);
            out_keys[write_pos] = smem_keys[tid];
            out_sums[write_pos] = group_sum;
        }
    }
}

// Alternative: simpler approach - use existing sort then scatter-add
__global__ void q18_sorted_sum_kernel(
    const int64_t* __restrict__ sorted_keys,
    const double* __restrict__ sorted_quantities,
    int64_t* __restrict__ out_keys,
    double* __restrict__ out_sums,
    int64_t* __restrict__ out_count,
    double qty_threshold,
    int64_t n_elements
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n_elements) {
        bool is_start = (idx == 0) || (sorted_keys[idx] != sorted_keys[idx - 1]);
        if (is_start) {
            // Sum this group
            double sum = sorted_quantities[idx];
            int64_t j = idx + 1;
            while (j < n_elements && sorted_keys[j] == sorted_keys[idx]) {
                sum += sorted_quantities[j];
                j++;
            }
            if (sum > qty_threshold) {
                int64_t pos = atomicAdd(out_count, 1);
                out_keys[pos] = sorted_keys[idx];
                out_sums[pos] = sum;
            }
        }
    }
}

std::vector<torch::Tensor> q18_launcher(
    torch::Tensor orderkey,
    torch::Tensor quantity,
    double qty_threshold
) {
    TORCH_CHECK(orderkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(quantity.scalar_type() == torch::kFloat64);
    
    auto orderkey_c = orderkey.contiguous().cuda();
    auto quantity_c = quantity.contiguous().cuda();
    int64_t n = orderkey_c.numel();
    
    // Sort by orderkey to group same keys together
    auto sorted_indices = std::get<1>(torch::sort(orderkey_c, 0, false));
    auto sorted_keys = torch::empty_like(orderkey_c);
    auto sorted_qty = torch::empty_like(quantity_c);
    
    sorted_keys.copy_(orderkey_c.index_select(0, sorted_indices));
    sorted_qty.copy_(quantity_c.index_select(0, sorted_indices));
    
    // Allocate output with max possible size
    auto out_keys = torch::empty({n}, orderkey_c.options());
    auto out_sums = torch::empty({n}, quantity_c.options());
    auto out_count = torch::zeros({1}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA));
    
    dim3 block(1024);
    dim3 grid((n + 1023) / 1024);
    
    q18_sorted_sum_kernel<<<grid, block>>>(
        sorted_keys.data_ptr<int64_t>(),
        sorted_qty.data_ptr<double>(),
        out_keys.data_ptr<int64_t>(),
        out_sums.data_ptr<double>(),
        out_count.data_ptr<int64_t>(),
        qty_threshold,
        n
    );
    
    // Copy count back to CPU to trim output
    int64_t h_count = out_count.cpu().item<int64_t>();
    
    if (h_count > 0) {
        auto result_keys = out_keys.slice(0, 0, h_count);
        auto result_sums = out_sums.slice(0, 0, h_count);
        return {result_keys.clone(), result_sums.clone()};
    } else {
        return {torch::empty({0}, orderkey_c.options()), torch::empty({0}, quantity_c.options())};
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q18_launcher", &q18_launcher, "TPC-H Q18 CUDA launcher");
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Computes per-order sum of l_quantity, then filters those orders whose
    summed quantity exceeds the threshold. Returns the unique big order keys,
    along with (for the eventual join) sorted unique orderkeys + sums.
    """
    big_keys, big_sums = _EXT.q18_launcher(l_orderkey, l_quantity, qty_threshold)
    
    # Also compute all unique sorted keys for the full reference style return
    sorted_keys, _ = torch.sort(torch.unique(l_orderkey))
    
    return big_keys, big_sums, sorted_keys

def run_query(tables: dict[str, cudf.DataFrame], qty_threshold: float = 300.0, limit: int = 100) -> cudf.DataFrame:
    """
    SQL:
      SELECT c_name, c_custkey, o_orderkey, o_orderdate, o_totalprice, sum(l_quantity)
      FROM customer, orders, lineitem
      WHERE o_orderkey IN (
          SELECT l_orderkey FROM lineitem GROUP BY l_orderkey HAVING sum(l_quantity) > 300)
        AND c_custkey = o_custkey
        AND o_orderkey = l_orderkey
      GROUP BY c_name, c_custkey, o_orderkey, o_orderdate, o_totalprice
      ORDER BY o_totalprice DESC, o_orderdate
      LIMIT 100;
    Description: TPC-H Q18 — finds the top 100 customers with the largest-quantity orders.
    Params:
      qty_threshold (float): HAVING sum(l_quantity) > threshold.
      limit (int): number of rows to return.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    # --- Compute big orderkeys (HAVING sum(l_quantity) > threshold) in the core ---
    l_orderkey_t = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)

    big_keys_t, big_sums_t, _ = _query_core(l_orderkey_t, l_quantity_t, float(qty_threshold))

    # Build a cuDF DataFrame of qualifying orderkeys + their total quantity
    df_big = cudf.DataFrame({
        "o_orderkey": cudf.Series(big_keys_t),
        "sum_qty": cudf.Series(big_sums_t),
    })

    # Semi-join orders with big orderkeys, then join with customer
    orders_filtered = df_orders.merge(df_big, left_on="o_orderkey", right_on="o_orderkey", how="inner")
    joined = orders_filtered.merge(
        df_customer[["c_custkey", "c_name"]],
        left_on="o_custkey", right_on="c_custkey", how="inner"
    )

    # Order by o_totalprice DESC, o_orderdate ASC
    joined = joined.sort_values(
        by=["o_totalprice", "o_orderdate"], ascending=[False, True]
    ).head(limit)

    result = cudf.DataFrame({
        "c_name": joined["c_name"].reset_index(drop=True),
        "c_custkey": joined["c_custkey"].reset_index(drop=True),
        "o_orderkey": joined["o_orderkey"].reset_index(drop=True),
        "o_orderdate": joined["o_orderdate"].reset_index(drop=True),
        "o_totalprice": joined["o_totalprice"].reset_index(drop=True),
        "sum(l_quantity)": joined["sum_qty"].reset_index(drop=True),
    })
    return result
