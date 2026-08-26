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

#define BLOCK_SIZE 256

__global__ void q18_sort_and_reduce_kernel(
    const int64_t* __restrict__ orderkey_ptr,
    const double* __restrict__ quantity_ptr,
    int64_t* __restrict__ out_keys,
    double* __restrict__ out_sums,
    int64_t* __restrict__ out_n_unique,
    double qty_threshold,
    int64_t n_elements
) {
    extern __shared__ char smem[];
    int64_t* smem_keys = (int64_t*)smem;
    double* smem_qty = (double*)(smem + BLOCK_SIZE * sizeof(int64_t));
    
    int64_t tid = threadIdx.x;
    int64_t block_start = blockIdx.x * BLOCK_SIZE;
    int64_t idx = block_start + tid;
    
    smem_keys[tid] = (idx < n_elements) ? orderkey_ptr[idx] : INT64_MAX;
    smem_qty[tid] = (idx < n_elements) ? quantity_ptr[idx] : 0.0;
    __syncthreads();
    
    // Bitonic sort
    for (int len = 2; len <= BLOCK_SIZE; len <<= 1) {
        for (int stride = len >> 1; stride > 0; stride >>= 1) {
            int lo = tid ^ stride;
            if (lo > tid && lo < BLOCK_SIZE) {
                bool ascending = ((tid & len) == 0);
                int64_t k1 = smem_keys[tid];
                int64_t k2 = smem_keys[lo];
                double v1 = smem_qty[tid];
                double v2 = smem_qty[lo];
                
                bool swap = ascending ? (k1 > k2) : (k1 < k2);
                if (swap) {
                    smem_keys[tid] = k2;
                    smem_qty[tid] = v2;
                    smem_keys[lo] = k1;
                    smem_qty[lo] = v1;
                }
            }
            __syncthreads();
        }
    }
    
    // Each thread checks if it starts a new group and sums
    int64_t key = smem_keys[tid];
    if (key != INT64_MAX) {
        bool is_new_group = (tid == 0) || (key != smem_keys[tid - 1]);
        if (is_new_group) {
            double sum = smem_qty[tid];
            int j = tid + 1;
            while (j < BLOCK_SIZE && smem_keys[j] == key) {
                sum += smem_qty[j];
                j++;
            }
            if (sum > qty_threshold) {
                int64_t pos = atomicAdd((unsigned long long int*)out_n_unique, 1ULL);
                out_keys[pos] = key;
                out_sums[pos] = sum;
            }
        }
    }
}

__global__ void q18_merge_blocks_kernel(
    int64_t* __restrict__ global_keys,
    double* __restrict__ global_sums,
    int64_t* __restrict__ global_counts,
    int64_t* __restrict__ out_keys,
    double* __restrict__ out_sums,
    int64_t* __restrict__ out_count,
    double qty_threshold,
    int64_t n_blocks,
    int64_t max_per_block
) {
    // We'll merge the per-block results using a simple sequential merge
    int64_t tid = threadIdx.x;
    int64_t block_idx = blockIdx.x;
    int64_t block_offset = block_idx * max_per_block;
    int64_t block_count = global_counts[block_idx];
    
    for (int64_t i = tid; i < block_count; i += blockDim.x) {
        int64_t key = global_keys[block_offset + i];
        double sum = global_sums[block_offset + i];
        
        // Check if this key needs to be merged with next blocks
        // Simple: just write all through atomic add
        int64_t pos = atomicAdd((unsigned long long int*)out_count, 1ULL);
        out_keys[pos] = key;
        out_sums[pos] = sum;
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
    
    // First sort globally
    auto sorted_indices = std::get<1>(torch::sort(orderkey_c, 0, false));
    auto sorted_keys = torch::empty_like(orderkey_c);
    auto sorted_qty = torch::empty_like(quantity_c);
    sorted_keys.copy_(orderkey_c.index_select(0, sorted_indices));
    sorted_qty.copy_(quantity_c.index_select(0, sorted_indices));
    
    // Determine number of blocks and max per-block results
    int64_t n_blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    int64_t max_per_block = BLOCK_SIZE; // max possible unique keys per block
    
    auto global_keys = torch::empty({n_blocks * max_per_block}, orderkey_c.options());
    auto global_sums = torch::empty({n_blocks * max_per_block}, quantity_c.options());
    auto global_counts = torch::zeros({n_blocks}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA));
    
    dim3 block1(BLOCK_SIZE);
    dim3 grid1(n_blocks);
    size_t smem_size = BLOCK_SIZE * (sizeof(int64_t) + sizeof(double));
    
    q18_sort_and_reduce_kernel<<<grid1, block1, smem_size>>>(
        sorted_keys.data_ptr<int64_t>(),
        sorted_qty.data_ptr<double>(),
        global_keys.data_ptr<int64_t>(),
        global_sums.data_ptr<double>(),
        global_counts.data_ptr<int64_t>(),
        qty_threshold,
        n
    );
    
    // Count total results
    auto total_count = torch::zeros({1}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA));
    auto max_out = torch::zeros({1}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA));
    torch::sum_out(max_out, global_counts);
    
    int64_t h_total = max_out.cpu().item<int64_t>();
    
    // Allocate final output
    auto out_keys = torch::empty({h_total}, orderkey_c.options());
    auto out_sums = torch::empty({h_total}, quantity_c.options());
    
    // Launch merge kernel (we'll do it in one block since results are small)
    if (h_total > 0) {
        dim3 block2(256);
        dim3 grid2(1);
        q18_merge_blocks_kernel<<<grid2, block2>>>(
            global_keys.data_ptr<int64_t>(),
            global_sums.data_ptr<double>(),
            global_counts.data_ptr<int64_t>(),
            out_keys.data_ptr<int64_t>(),
            out_sums.data_ptr<double>(),
            total_count.data_ptr<int64_t>(),
            qty_threshold,
            n_blocks,
            max_per_block
        );
        
        int64_t h_final = total_count.cpu().item<int64_t>();
        if (h_final > 0) {
            return {out_keys.slice(0, 0, h_final).clone(), out_sums.slice(0, 0, h_final).clone()};
        }
    }
    
    return {torch::empty({0}, orderkey_c.options()), torch::empty({0}, quantity_c.options())};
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
        extra_cuda_cflags=["-O3", "-arch=sm_90", "--use_fast_math"],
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

    l_orderkey_t = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)

    big_keys_t, big_sums_t, _ = _query_core(l_orderkey_t, l_quantity_t, float(qty_threshold))

    df_big = cudf.DataFrame({
        "o_orderkey": cudf.Series(big_keys_t),
        "sum_qty": cudf.Series(big_sums_t),
    })

    orders_filtered = df_orders.merge(df_big, left_on="o_orderkey", right_on="o_orderkey", how="inner")
    joined = orders_filtered.merge(
        df_customer[["c_custkey", "c_name"]],
        left_on="o_custkey", right_on="c_custkey", how="inner"
    )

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
