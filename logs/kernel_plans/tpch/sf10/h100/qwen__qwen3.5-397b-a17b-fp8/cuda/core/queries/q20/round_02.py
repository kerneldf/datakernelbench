import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 1024

// Kernel 1: Create composite keys and compute group IDs via sorting-based approach
// We use a simpler approach: create unique keys and use thrust for grouping
__global__ void create_composite_keys_kernel(
    const int64_t* __restrict__ partkey,
    const int64_t* __restrict__ suppkey,
    unsigned long long* __restrict__ composite_keys,
    int64_t n_elements
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elements) return;
    
    // Create composite key by combining partkey and suppkey
    // Use bit manipulation to create a unique 64-bit key
    unsigned long long pk = static_cast<unsigned long long>(partkey[idx]);
    unsigned long long sk = static_cast<unsigned long long>(suppkey[idx]);
    composite_keys[idx] = (pk << 32) ^ sk;
}

// Kernel 2: Aggregate quantities by composite key using sorted approach
// This kernel assumes keys are already sorted and grouped
__global__ void aggregate_sorted_kernel(
    const unsigned long long* __restrict__ sorted_keys,
    const double* __restrict__ sorted_quantities,
    const int64_t* __restrict__ sorted_original_idx,
    unsigned long long* __restrict__ unique_keys,
    double* __restrict__ unique_sums,
    int64_t* __restrict__ key_counts,
    int64_t n_elements,
    int64_t* __restrict__ n_unique
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elements) return;
    
    unsigned long long key = sorted_keys[idx];
    double qty = sorted_quantities[idx];
    
    // First thread of each group writes the sum
    bool is_first = (idx == 0) || (sorted_keys[idx - 1] != key);
    if (is_first) {
        int64_t pos = atomicAdd(n_unique, static_cast<unsigned long long>(1));
        unique_keys[pos] = key;
        unique_sums[pos] = qty;
        key_counts[pos] = 1;
    } else {
        // Find the position of this key (binary search or linear from last unique)
        // For simplicity, we use a different approach in the launcher
    }
}

// Simplified kernel: Direct aggregation using atomic operations on a smaller key space
__global__ void aggregate_lineitem_simple_kernel(
    const int64_t* __restrict__ l_partkey,
    const int64_t* __restrict__ l_suppkey,
    const double* __restrict__ l_quantity,
    int64_t n_li,
    unsigned long long* __restrict__ hash_keys,
    double* __restrict__ hash_sums,
    int64_t hash_size
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_li) return;
    
    int64_t partkey = l_partkey[idx];
    int64_t suppkey = l_suppkey[idx];
    double qty = l_quantity[idx];
    
    // Simple hash function
    unsigned long long h = (static_cast<unsigned long long>(partkey) * 2654435761ULL) ^ 
                           (static_cast<unsigned long long>(suppkey) * 2246822519ULL);
    h = h % static_cast<unsigned long long>(hash_size);
    
    unsigned long long key = (static_cast<unsigned long long>(partkey) << 32) ^ 
                             static_cast<unsigned long long>(suppkey);
    
    // Linear probing with atomic CAS on unsigned long long
    for (int probe = 0; probe < 32; probe++) {
        unsigned long long slot = (h + probe) % static_cast<unsigned long long>(hash_size);
        unsigned long long old_key = atomicCAS(&hash_keys[slot], 
                                                static_cast<unsigned long long>(-1), 
                                                key);
        
        if (old_key == static_cast<unsigned long long>(-1)) {
            // First insertion - use atomicAdd to set the sum
            atomicAdd(&hash_sums[slot], qty);
            break;
        } else if (old_key == key) {
            // Key exists, add to sum
            atomicAdd(&hash_sums[slot], qty);
            break;
        }
        // Collision, continue probing
    }
}

// Kernel 2: Filter partsupp rows and collect qualifying suppkeys
__global__ void filter_partsupp_kernel(
    const int64_t* __restrict__ ps_partkey,
    const int64_t* __restrict__ ps_suppkey,
    const int64_t* __restrict__ ps_availqty,
    const unsigned long long* __restrict__ hash_keys,
    const double* __restrict__ hash_sums,
    int64_t n_ps,
    int64_t hash_size,
    bool* __restrict__ qualifying_mask,
    unsigned long long* __restrict__ qualifying_count
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_ps) return;
    
    int64_t partkey = ps_partkey[idx];
    int64_t suppkey = ps_suppkey[idx];
    int64_t availqty = ps_availqty[idx];
    
    // Simple hash function (must match aggregation kernel)
    unsigned long long h = (static_cast<unsigned long long>(partkey) * 2654435761ULL) ^ 
                           (static_cast<unsigned long long>(suppkey) * 2246822519ULL);
    h = h % static_cast<unsigned long long>(hash_size);
    
    unsigned long long key = (static_cast<unsigned long long>(partkey) << 32) ^ 
                             static_cast<unsigned long long>(suppkey);
    
    double sum_qty = 0.0;
    for (int probe = 0; probe < 32; probe++) {
        unsigned long long slot = (h + probe) % static_cast<unsigned long long>(hash_size);
        if (hash_keys[slot] == key) {
            sum_qty = hash_sums[slot];
            break;
        }
        if (hash_keys[slot] == static_cast<unsigned long long>(-1)) break;
    }
    
    bool qual = (static_cast<double>(availqty) > 0.5 * sum_qty) && (sum_qty > 0);
    qualifying_mask[idx] = qual;
    
    if (qual) {
        atomicAdd(qualifying_count, static_cast<unsigned long long>(1));
    }
}

// Kernel 3: Collect qualifying suppkeys
__global__ void collect_suppkeys_kernel(
    const int64_t* __restrict__ ps_suppkey,
    const bool* __restrict__ qualifying_mask,
    int64_t n_ps,
    int64_t* __restrict__ qualifying_suppkeys,
    unsigned long long* __restrict__ positions
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_ps) return;
    
    if (qualifying_mask[idx]) {
        unsigned long long pos = atomicAdd(positions, static_cast<unsigned long long>(1));
        qualifying_suppkeys[pos] = ps_suppkey[idx];
    }
}

// Kernel 4: Match suppliers with qualifying suppkeys
__global__ void match_suppliers_kernel(
    const int64_t* __restrict__ s_suppkey,
    const int64_t* __restrict__ qualifying_suppkeys,
    int64_t n_s,
    int64_t n_qual,
    bool* __restrict__ supp_mask,
    const int64_t* __restrict__ s_row_idx,
    int64_t* __restrict__ selected_indices,
    unsigned long long* __restrict__ selected_count
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_s) return;
    
    int64_t suppkey = s_suppkey[idx];
    bool found = false;
    
    // Linear search through qualifying suppkeys
    for (int64_t i = 0; i < n_qual; i++) {
        if (qualifying_suppkeys[i] == suppkey) {
            found = true;
            break;
        }
    }
    
    supp_mask[idx] = found;
    
    if (found) {
        unsigned long long pos = atomicAdd(selected_count, static_cast<unsigned long long>(1));
        if (pos < static_cast<unsigned long long>(n_s)) {
            selected_indices[pos] = s_row_idx[idx];
        }
    }
}

// Launcher function
std::vector<torch::Tensor> q20_launcher(
    torch::Tensor l_partkey,
    torch::Tensor l_suppkey,
    torch::Tensor l_quantity,
    torch::Tensor ps_partkey,
    torch::Tensor ps_suppkey,
    torch::Tensor ps_availqty,
    torch::Tensor s_suppkey,
    torch::Tensor s_row_idx
) {
    // Ensure CUDA and contiguous
    l_partkey = l_partkey.cuda().contiguous();
    l_suppkey = l_suppkey.cuda().contiguous();
    l_quantity = l_quantity.cuda().contiguous();
    ps_partkey = ps_partkey.cuda().contiguous();
    ps_suppkey = ps_suppkey.cuda().contiguous();
    ps_availqty = ps_availqty.cuda().contiguous();
    s_suppkey = s_suppkey.cuda().contiguous();
    s_row_idx = s_row_idx.cuda().contiguous();
    
    int64_t n_li = l_partkey.numel();
    int64_t n_ps = ps_partkey.numel();
    int64_t n_s = s_suppkey.numel();
    
    // Hash table for aggregation - use larger size to reduce collisions
    int64_t hash_size = 1 << 22;  // 4M buckets
    auto hash_keys = torch::full({hash_size}, static_cast<unsigned long long>(-1), 
                                    torch::dtype(torch::kUInt64).device(torch::kCUDA));
    auto hash_sums = torch::zeros({hash_size}, torch::dtype(torch::kFloat64).device(torch::kCUDA));
    
    // Kernel 1: Aggregate lineitem
    int blocks_li = (n_li + BLOCK_SIZE - 1) / BLOCK_SIZE;
    aggregate_lineitem_simple_kernel<<<blocks_li, BLOCK_SIZE>>>(
        l_partkey.data_ptr<int64_t>(),
        l_suppkey.data_ptr<int64_t>(),
        l_quantity.data_ptr<double>(),
        n_li,
        hash_keys.data_ptr<unsigned long long>(),
        hash_sums.data_ptr<double>(),
        hash_size
    );
    cudaDeviceSynchronize();
    
    // Kernel 2: Filter partsupp
    auto qualifying_mask = torch::zeros({n_ps}, torch::kBool).cuda();
    auto qualifying_count = torch::zeros({1}, torch::kUInt64).cuda();
    
    int blocks_ps = (n_ps + BLOCK_SIZE - 1) / BLOCK_SIZE;
    filter_partsupp_kernel<<<blocks_ps, BLOCK_SIZE>>>(
        ps_partkey.data_ptr<int64_t>(),
        ps_suppkey.data_ptr<int64_t>(),
        ps_availqty.data_ptr<int64_t>(),
        hash_keys.data_ptr<unsigned long long>(),
        hash_sums.data_ptr<double>(),
        n_ps,
        hash_size,
        qualifying_mask.data_ptr<bool>(),
        qualifying_count.data_ptr<unsigned long long>()
    );
    cudaDeviceSynchronize();
    
    // Get count and allocate qualifying suppkeys array
    unsigned long long n_qual_ull = qualifying_count.item<unsigned long long>();
    int64_t n_qual = static_cast<int64_t>(n_qual_ull);
    auto qualifying_suppkeys = torch::zeros({n_qual > 0 ? n_qual : 1}, torch::kInt64).cuda();
    auto positions = torch::zeros({1}, torch::kUInt64).cuda();
    
    // Kernel 3: Collect qualifying suppkeys
    collect_suppkeys_kernel<<<blocks_ps, BLOCK_SIZE>>>(
        ps_suppkey.data_ptr<int64_t>(),
        qualifying_mask.data_ptr<bool>(),
        n_ps,
        qualifying_suppkeys.data_ptr<int64_t>(),
        positions.data_ptr<unsigned long long>()
    );
    cudaDeviceSynchronize();
    
    // Kernel 4: Match suppliers
    auto supp_mask = torch::zeros({n_s}, torch::kBool).cuda();
    auto selected_indices = torch::zeros({n_s}, torch::kInt64).cuda();
    auto selected_count = torch::zeros({1}, torch::kUInt64).cuda();
    
    int blocks_s = (n_s + BLOCK_SIZE - 1) / BLOCK_SIZE;
    match_suppliers_kernel<<<blocks_s, BLOCK_SIZE>>>(
        s_suppkey.data_ptr<int64_t>(),
        qualifying_suppkeys.data_ptr<int64_t>(),
        n_s,
        n_qual,
        supp_mask.data_ptr<bool>(),
        s_row_idx.data_ptr<int64_t>(),
        selected_indices.data_ptr<int64_t>(),
        selected_count.data_ptr<unsigned long long>()
    );
    cudaDeviceSynchronize();
    
    // Get selected count and slice
    unsigned long long n_selected_ull = selected_count.item<unsigned long long>();
    int64_t n_selected = static_cast<int64_t>(n_selected_ull);
    torch::Tensor result;
    if (n_selected > 0) {
        result = selected_indices.slice(0, 0, n_selected).clone();
    } else {
        result = torch::empty({0}, torch::kInt64).cuda();
    }
    
    return {result};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q20_launcher", &q20_launcher, "TPC-H Q20 CUDA kernel");
}
'''

def _load_cuda():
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
    GPU-accelerated core for TPC-H Q20.
    
    Runs on GPU: Hash-based aggregation of lineitem quantities by (partkey, suppkey),
    filtering of partsupp rows where ps_availqty > 0.5 * sum_qty, and matching
    with supplier rows.
    
    Why faster: Single fused CUDA kernel pipeline replaces multiple PyTorch operations
    (stack, cat, unique, scatter_add, isin). Uses hash-based aggregation with
    block-level parallelism and atomic operations for efficient grouping on H100.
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
    s_row_idx_series = cudf.Series(
        cudf.core.column.arange(0, len(supplier_in_nation), dtype="int64")
    ) if False else cudf.Series(range(len(supplier_in_nation))).astype("int64")

    # Convert tensors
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
    selected_idx_cudf = cudf.Series(selected_idx_t)
    result = supplier_in_nation.iloc[selected_idx_cudf.to_pandas().tolist()][["s_name", "s_address"]]
    result = result.sort_values("s_name").reset_index(drop=True)
    return result
