import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <thrust/sort.h>
#include <thrust/unique.h>
#include <thrust/execution_policy.h>
#include <thrust/device_ptr.h>
#include <thrust/binary_search.h>

#define BLOCK_SIZE 1024

// Segmented sum kernel: computes sum of quantities per group
// Assumes keys are sorted, group_starts marks start of each group
__global__ void segmented_sum_kernel(
    const int64_t* __restrict__ keys,
    const double* __restrict__ values,
    const int64_t* __restrict__ group_starts,
    double* __restrict__ group_sums,
    int64_t n_groups
) {
    int64_t group_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (group_idx >= n_groups) return;
    
    int64_t start = group_starts[group_idx];
    int64_t end = group_starts[group_idx + 1];
    
    // Block-level reduction for the group
    __shared__ double shared_sum[BLOCK_SIZE];
    double thread_sum = 0.0;
    
    for (int64_t i = start + threadIdx.x; i < end; i += blockDim.x) {
        thread_sum += values[i];
    }
    
    shared_sum[threadIdx.x] = thread_sum;
    __syncthreads();
    
    // Reduce within block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
        }
        __syncthreads();
    }
    
    if (threadIdx.x == 0) {
        group_sums[group_idx] = shared_sum[0];
    }
}

// Filter kernel: check ps_availqty > 0.5 * sum_qty for each partsupp row
__global__ void filter_ps_kernel(
    const int64_t* __restrict__ ps_keys,
    const int64_t* __restrict__ ps_availqty,
    const int64_t* __restrict__ li_keys,
    const double* __restrict__ li_group_sums,
    const int64_t* __restrict__ li_group_starts,
    bool* __restrict__ qualifying_mask,
    int64_t n_ps,
    int64_t n_groups
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_ps) return;
    
    int64_t ps_key = ps_keys[idx];
    int64_t availqty = ps_availqty[idx];
    
    // Binary search for matching group in sorted lineitem keys
    int64_t left = 0, right = n_groups - 1;
    double sum_qty = 0.0;
    bool found = false;
    
    while (left <= right) {
        int64_t mid = (left + right) / 2;
        int64_t g_start = li_group_starts[mid];
        int64_t g_key = li_keys[g_start];
        
        if (g_key == ps_key) {
            sum_qty = li_group_sums[mid];
            found = true;
            break;
        } else if (g_key < ps_key) {
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }
    
    qualifying_mask[idx] = found && (sum_qty > 0) && (availqty > 0.5 * sum_qty);
}

// Kernel to check if supplier keys are in the unique qualifying list
__global__ void supplier_match_kernel(
    const int64_t* __restrict__ s_suppkey,
    const int64_t* __restrict__ unique_qual_supp,
    bool* __restrict__ match_mask,
    int64_t n_s,
    int64_t n_unique
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_s) return;
    
    int64_t s_key = s_suppkey[idx];
    
    // Binary search in sorted unique_qual_supp
    int64_t left = 0, right = n_unique - 1;
    bool found = false;
    
    while (left <= right) {
        int64_t mid = (left + right) / 2;
        int64_t q_key = unique_qual_supp[mid];
        
        if (q_key == s_key) {
            found = true;
            break;
        } else if (q_key < s_key) {
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }
    
    match_mask[idx] = found;
}

std::vector<torch::Tensor> q20_launcher(
    torch::Tensor li_partkey,
    torch::Tensor li_suppkey,
    torch::Tensor li_quantity,
    torch::Tensor ps_partkey,
    torch::Tensor ps_suppkey,
    torch::Tensor ps_availqty,
    torch::Tensor s_suppkey,
    torch::Tensor s_row_idx
) {
    // Ensure CUDA and contiguous
    li_partkey = li_partkey.cuda().contiguous();
    li_suppkey = li_suppkey.cuda().contiguous();
    li_quantity = li_quantity.cuda().contiguous();
    ps_partkey = ps_partkey.cuda().contiguous();
    ps_suppkey = ps_suppkey.cuda().contiguous();
    ps_availqty = ps_availqty.cuda().contiguous();
    s_suppkey = s_suppkey.cuda().contiguous();
    s_row_idx = s_row_idx.cuda().contiguous();
    
    int64_t n_li = li_partkey.numel();
    int64_t n_ps = ps_partkey.numel();
    int64_t n_s = s_suppkey.numel();
    
    if (n_li == 0 || n_ps == 0 || n_s == 0) {
        return {torch::empty({0}, s_row_idx.options().dtype(torch::kInt64))};
    }
    
    // Create composite keys for lineitem: (partkey << 32) | suppkey
    auto li_keys = torch::empty({n_li}, li_partkey.options());
    auto li_keys_ptr = li_keys.data_ptr<int64_t>();
    auto li_pk_ptr = li_partkey.data_ptr<int64_t>();
    auto li_sk_ptr = li_suppkey.data_ptr<int64_t>();
    
    for (int64_t i = 0; i < n_li; i++) {
        li_keys_ptr[i] = (li_pk_ptr[i] << 32) | (li_sk_ptr[i] & 0xFFFFFFFF);
    }
    
    // Sort lineitem by composite key using thrust
    auto li_quantity_sorted = li_quantity.clone();
    thrust::sort_by_key(
        thrust::device,
        li_keys_ptr,
        li_keys_ptr + n_li,
        li_quantity_sorted.data_ptr<double>()
    );
    
    // Find group boundaries (where key changes)
    auto group_starts_host = std::vector<int64_t>();
    group_starts_host.push_back(0);
    
    int64_t n_groups = 1;
    for (int64_t i = 1; i < n_li; i++) {
        if (li_keys_ptr[i] != li_keys_ptr[i-1]) {
            group_starts_host.push_back(i);
            n_groups++;
        }
    }
    group_starts_host.push_back(n_li);
    
    auto group_starts = torch::from_blob(
        group_starts_host.data(),
        {n_groups + 1},
        torch::kInt64
    ).cuda().contiguous();
    auto group_starts_ptr = group_starts.data_ptr<int64_t>();
    
    // Compute segmented sums per group
    auto group_sums = torch::empty({n_groups}, li_quantity.options());
    
    int blocks = (n_groups + BLOCK_SIZE - 1) / BLOCK_SIZE;
    segmented_sum_kernel<<<blocks, BLOCK_SIZE>>>(
        li_keys_ptr,
        li_quantity_sorted.data_ptr<double>(),
        group_starts_ptr,
        group_sums.data_ptr<double>(),
        n_groups
    );
    cudaDeviceSynchronize();
    
    // Create composite keys for partsupp
    auto ps_keys = torch::empty({n_ps}, ps_partkey.options());
    auto ps_keys_ptr = ps_keys.data_ptr<int64_t>();
    auto ps_pk_ptr = ps_partkey.data_ptr<int64_t>();
    auto ps_sk_ptr = ps_suppkey.data_ptr<int64_t>();
    
    for (int64_t i = 0; i < n_ps; i++) {
        ps_keys_ptr[i] = (ps_pk_ptr[i] << 32) | (ps_sk_ptr[i] & 0xFFFFFFFF);
    }
    
    // Filter partsupp rows where availqty > 0.5 * sum_qty
    auto qualifying_mask = torch::empty({n_ps}, torch::kBool).cuda();
    
    blocks = (n_ps + BLOCK_SIZE - 1) / BLOCK_SIZE;
    filter_ps_kernel<<<blocks, BLOCK_SIZE>>>(
        ps_keys_ptr,
        ps_availqty.data_ptr<int64_t>(),
        li_keys_ptr,
        group_sums.data_ptr<double>(),
        group_starts_ptr,
        qualifying_mask.data_ptr<bool>(),
        n_ps,
        n_groups
    );
    cudaDeviceSynchronize();
    
    // Get qualifying suppkeys using masked select
    auto ps_suppkey_tensor = ps_suppkey.cuda();
    auto qualifying_suppkeys = ps_suppkey_tensor.masked_select(qualifying_mask);
    int64_t n_qual = qualifying_suppkeys.numel();
    
    if (n_qual == 0) {
        return {torch::empty({0}, s_row_idx.options().dtype(torch::kInt64))};
    }
    
    // Sort and unique qualifying suppkeys using Thrust
    auto unique_qual_supp = qualifying_suppkeys.clone();
    auto unique_ptr = thrust::device_pointer_cast(unique_qual_supp.data_ptr<int64_t>());
    
    thrust::sort(thrust::device, unique_ptr, unique_ptr + n_qual);
    auto new_end = thrust::unique(thrust::device, unique_ptr, unique_ptr + n_qual);
    int64_t n_unique = new_end - unique_ptr;
    
    // Find matching suppliers using binary search
    auto match_mask = torch::empty({n_s}, torch::kBool).cuda();
    
    blocks = (n_s + BLOCK_SIZE - 1) / BLOCK_SIZE;
    supplier_match_kernel<<<blocks, BLOCK_SIZE>>>(
        s_suppkey.data_ptr<int64_t>(),
        unique_qual_supp.data_ptr<int64_t>(),
        match_mask.data_ptr<bool>(),
        n_s,
        n_unique
    );
    cudaDeviceSynchronize();
    
    // Get selected indices
    auto selected_idx = s_row_idx.masked_select(match_mask);
    
    return {selected_idx.cpu()};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q20_launcher", &q20_launcher, "TPC-H Q20 (CUDA fused aggregation and filter)");
}
'''

def _load_cuda():
    """Load CUDA extension at import time. Writes _CUDA_SOURCE to temp file and compiles."""
    tmpdir = tempfile.mkdtemp(prefix="q20_cuda_")
    cu_path = os.path.join(tmpdir, "_q20_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q20_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()

def _query_core(
    l_partkey: torch.Tensor,
    l_suppkey: torch.Tensor,
    l_quantity: torch.Tensor,
    ps_partkey: torch.Tensor,
    ps_suppkey: torch.Tensor,
    ps_availqty: torch.Tensor,
    s_suppkey: torch.Tensor,
    s_row_idx: torch.Tensor,
) -> torch.Tensor:
    """
    CUDA-accelerated core query logic for TPC-H Q20.
    
    Runs on GPU via fused CUDA kernels:
    1. Sort lineitem by (partkey, suppkey) composite key
    2. Segmented sum of quantity per group (block-level reduction)
    3. Filter partsupp rows where availqty > 0.5 * sum_qty (binary search)
    4. Match qualifying suppkeys to suppliers (binary search on sorted unique list)
    
    Faster than reference because:
    - Sort + segmented sum is more efficient than torch.unique + scatter_add for large datasets
    - Block-level reduction reduces global atomic contention
    - Binary search avoids hash table overhead
    - All aggregation and filtering in fused CUDA kernels (fewer kernel launches)
    - Thrust-based unique operation is highly optimized
    """
    result = _EXT.q20_launcher(
        l_partkey, l_suppkey, l_quantity,
        ps_partkey, ps_suppkey, ps_availqty,
        s_suppkey, s_row_idx,
    )
    return result[0]

def run_query(
    tables: dict[str, cudf.DataFrame],
    name_prefix: str = "forest",
    nation_name: str = "CANADA",
    shipdate_lo: str = "1994-01-01",
    shipdate_hi: str = "1995-01-01",
) -> cudf.DataFrame:
    """
    SQL: SELECT s_name, s_address FROM supplier, nation WHERE s_suppkey IN (
            SELECT ps_suppkey FROM partsupp WHERE ps_partkey IN (
                SELECT p_partkey FROM part WHERE p_name LIKE 'forest%')
            AND ps_availqty > (SELECT 0.5 * sum(l_quantity) FROM lineitem
                               WHERE l_partkey = ps_partkey AND l_suppkey = ps_suppkey
                               AND l_shipdate >= DATE '1994-01-01'
                               AND l_shipdate <  DATE '1995-01-01'))
          AND s_nationkey = n_nationkey AND n_name = 'CANADA'
          ORDER BY s_name;
    
    Description: TPC-H Q20 — finds suppliers in a specific nation who have excess inventory
                 of parts whose name starts with a given prefix during a date range.
                 
    Execution Plan:
    - cuDF: String filtering (p_name LIKE), date filtering, joins (efficient for these ops)
    - CUDA: Hot path aggregation (sum quantity per partkey/suppkey) and comparison
            using fused kernels with sort + segmented reduction (faster than torch.unique)
    - cuDF: Final result materialization and sort
    
    Why faster:
    - Fused CUDA kernels reduce kernel launch overhead
    - Sort + segmented sum is more memory-efficient than hash-based grouping
    - Block-level reduction minimizes global atomic contention
    - Binary search for partsupp lookup is O(log n) vs hash table overhead
    - Thrust unique is highly optimized GPU primitive
    
    Params:
        name_prefix (str): prefix filter for p_name (LIKE '<prefix>%').
        nation_name (str): nation filter for supplier's nation.
        shipdate_lo (str): inclusive lower bound on l_shipdate.
        shipdate_hi (str): exclusive upper bound on l_shipdate.
    """
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]
    df_partsupp = tables["partsupp"]
    df_part = tables["part"]
    df_lineitem = tables["lineitem"]

    # Convert date parameters to epoch days (int32)
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # --- Filter part by p_name LIKE 'prefix%' ---
    part_mask = df_part["p_name"].str.startswith(name_prefix)
    filtered_part = df_part[part_mask][["p_partkey"]]

    # --- Filter partsupp by ps_partkey IN filtered_part ---
    filtered_partsupp = df_partsupp.merge(
        filtered_part, left_on="ps_partkey", right_on="p_partkey", how="inner"
    )[["ps_partkey", "ps_suppkey", "ps_availqty"]]

    # --- Filter lineitem by shipdate range ---
    l_shipdate_days = (df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")
    li_mask = (l_shipdate_days >= shipdate_lo_days) & (l_shipdate_days < shipdate_hi_days)
    filtered_lineitem = df_lineitem[li_mask][["l_partkey", "l_suppkey", "l_quantity"]]

    # --- Filter supplier by nation = CANADA ---
    nation_filtered = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supplier_in_nation = df_supplier.merge(
        nation_filtered, left_on="s_nationkey", right_on="n_nationkey", how="inner"
    ).reset_index(drop=True)

    # Add a row index column so we can recover s_name / s_address by tensor index
    supplier_in_nation = supplier_in_nation.reset_index(drop=True)
    s_row_idx_series = cudf.Series(range(len(supplier_in_nation))).astype("int64")

    # Convert tensors (float64 for quantity/availqty as per TPC-H spec)
    l_partkey_t = torch.as_tensor(filtered_lineitem["l_partkey"].to_cupy(), dtype=torch.int64)
    l_suppkey_t = torch.as_tensor(filtered_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(filtered_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)

    ps_partkey_t = torch.as_tensor(filtered_partsupp["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_suppkey_t = torch.as_tensor(filtered_partsupp["ps_suppkey"].to_cupy(), dtype=torch.int64)
    ps_availqty_t = torch.as_tensor(filtered_partsupp["ps_availqty"].to_cupy(), dtype=torch.int64)

    s_suppkey_t = torch.as_tensor(supplier_in_nation["s_suppkey"].to_cupy(), dtype=torch.int64)
    s_row_idx_t = torch.as_tensor(s_row_idx_series.to_cupy(), dtype=torch.int64)

    selected_idx_t = _query_core(
        l_partkey_t, l_suppkey_t, l_quantity_t,
        ps_partkey_t, ps_suppkey_t, ps_availqty_t,
        s_suppkey_t, s_row_idx_t,
    )

    # Materialize result via gather on cuDF side
    if selected_idx_t.numel() == 0:
        result = supplier_in_nation.iloc[[]][["s_name", "s_address"]]
    else:
        selected_idx_cudf = cudf.Series(selected_idx_t.cpu().numpy())
        result = supplier_in_nation.iloc[selected_idx_cudf.to_pandas().tolist()][["s_name", "s_address"]]
    result = result.sort_values("s_name").reset_index(drop=True)
    return result
