import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cstdint>

#define BLOCK_SIZE 256
#define HASH_TABLE_SIZE 1024

__global__ void q18_hash_agg_kernel(
    const int64_t* __restrict__ orderkey_ptr,
    const double* __restrict__ quantity_ptr,
    int64_t n_elements,
    int64_t* __restrict__ hash_keys,
    double* __restrict__ hash_sums,
    int64_t* __restrict__ hash_count
) {
    __shared__ int64_t s_keys[HASH_TABLE_SIZE];
    __shared__ double s_sums[HASH_TABLE_SIZE];
    
    int tid = threadIdx.x;
    if (tid < HASH_TABLE_SIZE) {
        s_keys[tid] = -1;
        s_sums[tid] = 0.0;
    }
    __syncthreads();
    
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + tid;
    if (idx >= n_elements) return;
    
    int64_t key = orderkey_ptr[idx];
    double qty = quantity_ptr[idx];
    
    int slot = (int)(((uint64_t)key * 2654435761U) % HASH_TABLE_SIZE);
    for (int i = 0; i < HASH_TABLE_SIZE; i++) {
        int probe = (slot + i) % HASH_TABLE_SIZE;
        int64_t existing = s_keys[probe];
        if (existing == -1) {
            if (atomicCAS((unsigned long long*)&s_keys[probe], (unsigned long long)-1, (unsigned long long)key) == (unsigned long long)-1) {
                atomicAdd(&s_sums[probe], qty);
                break;
            }
        } else if (existing == key) {
            atomicAdd(&s_sums[probe], qty);
            break;
        }
    }
    
    __syncthreads();
    
    if (tid < HASH_TABLE_SIZE && s_keys[tid] != -1) {
        int pos = (int)atomicAdd((unsigned long long*)hash_count, (unsigned long long)1);
        hash_keys[pos] = s_keys[tid];
        hash_sums[pos] = s_sums[tid];
    }
}

void launch_q18(
    torch::Tensor orderkey,
    torch::Tensor quantity,
    double threshold,
    torch::Tensor keys_out,
    torch::Tensor sums_out,
    torch::Tensor count_out
) {
    TORCH_CHECK(orderkey.is_cuda() && quantity.is_cuda());
    TORCH_CHECK(orderkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(quantity.scalar_type() == torch::kFloat64);
    
    int64_t n = orderkey.numel();
    
    int blocks = min((int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE), 4096);
    int64_t max_entries = (int64_t)blocks * HASH_TABLE_SIZE;
    
    auto partial_keys = torch::zeros({max_entries}, orderkey.options());
    auto partial_sums = torch::zeros({max_entries}, quantity.options());
    auto partial_count = torch::zeros({1}, orderkey.options().dtype(torch::kInt64));
    
    q18_hash_agg_kernel<<<blocks, BLOCK_SIZE>>>(
        orderkey.data_ptr<int64_t>(),
        quantity.data_ptr<double>(),
        n,
        partial_keys.data_ptr<int64_t>(),
        partial_sums.data_ptr<double>(),
        partial_count.data_ptr<int64_t>()
    );
    
    cudaDeviceSynchronize();
    
    // Copy results to host for CPU-side dedup and filtering
    int64_t num_partials;
    cudaMemcpy(&num_partials, partial_count.data_ptr<int64_t>(), sizeof(int64_t), cudaMemcpyDeviceToHost);
    
    keys_out.resize_({num_partials});
    sums_out.resize_({num_partials});
    count_out.resize_({1});
    
    if (num_partials > 0) {
        cudaMemcpy(keys_out.data_ptr<int64_t>(), partial_keys.data_ptr<int64_t>(), 
                   num_partials * sizeof(int64_t), cudaMemcpyDeviceToDevice);
        cudaMemcpy(sums_out.data_ptr<double>(), partial_sums.data_ptr<double>(),
                   num_partials * sizeof(double), cudaMemcpyDeviceToDevice);
    }
    
    int64_t val = num_partials;
    cudaMemcpy(count_out.data_ptr<int64_t>(), &val, sizeof(int64_t), cudaMemcpyHostToDevice);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_q18", &launch_q18, "TPC-H Q18 hash aggregation (CUDA)");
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
        name="q18_cuda_ext_v5",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90", "--expt-relaxed-constexpr"],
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
    GPU hash aggregation on lineitem, CPU dedup and threshold filtering.
    Returns (big_keys, big_sums, all_unique_keys).
    """
    keys_partial = torch.empty(0, dtype=torch.int64, device=l_orderkey.device)
    sums_partial = torch.empty(0, dtype=torch.float64, device=l_quantity.device)
    count_partial = torch.empty(1, dtype=torch.int64, device=l_orderkey.device)
    
    _EXT.launch_q18(
        l_orderkey.contiguous(),
        l_quantity.contiguous(),
        float(qty_threshold),
        keys_partial,
        sums_partial,
        count_partial
    )
    
    num_partial = count_partial.item()
    
    if num_partial == 0:
        return (
            torch.empty(0, dtype=torch.int64, device=l_orderkey.device),
            torch.empty(0, dtype=torch.float64, device=l_quantity.device),
            torch.empty(0, dtype=torch.int64, device=l_orderkey.device)
        )
    
    # Move to CPU for dedup and filtering
    keys_cpu = keys_partial[:num_partial].cpu()
    sums_cpu = sums_partial[:num_partial].cpu()
    
    # Sort by key
    sorted_idx = torch.argsort(keys_cpu)
    keys_sorted = keys_cpu[sorted_idx]
    sums_sorted = sums_cpu[sorted_idx]
    
    # Merge duplicate keys and filter by threshold
    big_keys_list = []
    big_sums_list = []
    
    current_key = keys_sorted[0].item()
    current_sum = sums_sorted[0].item()
    
    for i in range(1, keys_sorted.size(0)):
        k = keys_sorted[i].item()
        s = sums_sorted[i].item()
        if k == current_key:
            current_sum += s
        else:
            if current_sum > qty_threshold:
                big_keys_list.append(current_key)
                big_sums_list.append(current_sum)
            current_key = k
            current_sum = s
    
    if current_sum > qty_threshold:
        big_keys_list.append(current_key)
        big_sums_list.append(current_sum)
    
    big_keys = torch.tensor(big_keys_list, dtype=torch.int64, device=l_orderkey.device)
    big_sums = torch.tensor(big_sums_list, dtype=torch.float64, device=l_quantity.device)
    
    return big_keys, big_sums, big_keys.clone()

def run_query(
    tables: dict[str, cudf.DataFrame],
    qty_threshold: float = 300.0,
    limit: int = 100
) -> cudf.DataFrame:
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
    
    Pipeline:
    - CUDA: hash-based group-by aggregation on GPU
    - CPU: deduplicate hash results and filter by threshold
    - cuDF: joins, sorting, string handling
    
    Params:
      qty_threshold (float): HAVING sum(l_quantity) > threshold.
      limit (int): number of rows to return.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]
    
    # Move lineitem to GPU tensors
    l_orderkey_t = torch.as_tensor(
        df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64
    ).cuda()
    l_quantity_t = torch.as_tensor(
        df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64
    ).cuda()
    
    # Run hash aggregation + filtering
    big_keys_t, big_sums_t, _ = _query_core(
        l_orderkey_t, l_quantity_t, float(qty_threshold)
    )
    
    # Build cuDF DataFrame for joins
    df_big = cudf.DataFrame({
        "o_orderkey": cudf.Series(big_keys_t.cpu()),
        "sum_qty": cudf.Series(big_sums_t.cpu()),
    })
    
    # Semi-join orders with big order keys
    orders_filtered = df_orders.merge(
        df_big, left_on="o_orderkey", right_on="o_orderkey", how="inner"
    )
    
    # Join with customer
    joined = orders_filtered.merge(
        df_customer[["c_custkey", "c_name"]],
        left_on="o_custkey", right_on="c_custkey", how="inner"
    )
    
    # Sort and limit
    joined = joined.sort_values(
        by=["o_totalprice", "o_orderdate"], ascending=[False, True]
    ).head(limit)
    
    # Build final result
    result = cudf.DataFrame({
        "c_name": joined["c_name"].reset_index(drop=True),
        "c_custkey": joined["c_custkey"].reset_index(drop=True),
        "o_orderkey": joined["o_orderkey"].reset_index(drop=True),
        "o_orderdate": joined["o_orderdate"].reset_index(drop=True),
        "o_totalprice": joined["o_totalprice"].reset_index(drop=True),
        "sum(l_quantity)": joined["sum_qty"].reset_index(drop=True),
    })
    return result
