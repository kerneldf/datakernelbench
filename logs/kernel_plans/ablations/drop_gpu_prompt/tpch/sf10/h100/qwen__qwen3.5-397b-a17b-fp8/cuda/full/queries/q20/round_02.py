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
#define MAX_KEYS 1000000

// Kernel to aggregate lineitem quantities by (partkey, suppkey) pair
// Uses a simple hash-based approach with atomic operations
__global__ void aggregate_lineitem_kernel(
    const int64_t* li_partkey,
    const int64_t* li_suppkey,
    const double* li_quantity,
    int64_t n_li,
    int64_t* unique_keys,
    double* key_sums,
    int64_t* key_counts,
    int64_t max_unique_keys
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_li) return;
    
    int64_t pk = li_partkey[idx];
    int64_t sk = li_suppkey[idx];
    double qty = li_quantity[idx];
    
    // Create a combined key (simple hash)
    int64_t combined_key = (pk << 32) ^ sk;
    
    // Use a simple probing approach - each thread tries to claim a slot
    int64_t slot = combined_key % max_unique_keys;
    int64_t probe = 0;
    
    while (probe < max_unique_keys) {
        int64_t current_slot = (slot + probe) % max_unique_keys;
        
        // Try to claim this slot
        int64_t old_key = atomicCAS((long long int*)&unique_keys[current_slot], -1, combined_key);
        
        if (old_key == -1) {
            // We claimed this slot
            key_sums[current_slot] = qty;
            key_counts[current_slot] = 1;
            break;
        } else if (old_key == combined_key) {
            // Key already exists, add to sum
            atomicAdd(&key_sums[current_slot], qty);
            atomicAdd((long long int*)&key_counts[current_slot], 1LL);
            break;
        }
        probe++;
    }
}

// Kernel to filter partsupp rows based on aggregated lineitem sums
__global__ void filter_partsupp_kernel(
    const int64_t* ps_partkey,
    const int64_t* ps_suppkey,
    const double* ps_availqty,
    int64_t n_ps,
    const int64_t* li_unique_keys,
    const double* li_key_sums,
    int64_t max_unique_keys,
    bool* ps_qualifies
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_ps) return;
    
    int64_t pk = ps_partkey[idx];
    int64_t sk = ps_suppkey[idx];
    double avail = ps_availqty[idx];
    
    int64_t combined_key = (pk << 32) ^ sk;
    int64_t slot = combined_key % max_unique_keys;
    int64_t probe = 0;
    
    bool found = false;
    double sum_qty = 0.0;
    
    while (probe < max_unique_keys) {
        int64_t current_slot = (slot + probe) % max_unique_keys;
        int64_t stored_key = li_unique_keys[current_slot];
        
        if (stored_key == -1) {
            // Empty slot, key not found
            break;
        } else if (stored_key == combined_key) {
            found = true;
            sum_qty = li_key_sums[current_slot];
            break;
        }
        probe++;
    }
    
    // Condition: ps_availqty > 0.5 * sum_qty AND sum_qty > 0
    ps_qualifies[idx] = found && (sum_qty > 0) && (avail > 0.5 * sum_qty);
}

// Kernel to filter supplier rows based on qualifying partsupp suppkeys
__global__ void filter_supplier_kernel(
    const int64_t* s_suppkey,
    int64_t n_s,
    const int64_t* qual_ps_suppkeys,
    int64_t n_qual_ps,
    bool* s_qualifies
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_s) return;
    
    int64_t sk = s_suppkey[idx];
    bool found = false;
    
    // Linear search through qualifying ps_suppkeys (should be small after filtering)
    for (int64_t i = 0; i < n_qual_ps && !found; i++) {
        if (qual_ps_suppkeys[i] == sk) {
            found = true;
        }
    }
    
    s_qualifies[idx] = found;
}

// Kernel to collect qualifying supplier indices
__global__ void collect_indices_kernel(
    const bool* s_qualifies,
    int64_t n_s,
    int64_t* output_indices,
    int64_t* output_count
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_s) return;
    
    if (s_qualifies[idx]) {
        int64_t pos = atomicAdd((long long int*)output_count, 1LL);
        output_indices[pos] = idx;
    }
}

torch::Tensor q20_launcher(
    torch::Tensor li_partkey,
    torch::Tensor li_suppkey,
    torch::Tensor li_quantity,
    torch::Tensor ps_partkey,
    torch::Tensor ps_suppkey,
    torch::Tensor ps_availqty,
    torch::Tensor s_suppkey
) {
    // Ensure tensors are contiguous and on CUDA
    auto ensure_cuda = [](torch::Tensor& t) {
        if (!t.is_cuda()) t = t.cuda();
        t = t.contiguous();
    };
    ensure_cuda(li_partkey);
    ensure_cuda(li_suppkey);
    ensure_cuda(li_quantity);
    ensure_cuda(ps_partkey);
    ensure_cuda(ps_suppkey);
    ensure_cuda(ps_availqty);
    ensure_cuda(s_suppkey);

    int64_t n_li = li_partkey.numel();
    int64_t n_ps = ps_partkey.numel();
    int64_t n_s = s_suppkey.numel();

    // Handle empty inputs
    if (n_li == 0 || n_ps == 0 || n_s == 0) {
        return torch::empty({0}, li_partkey.options().dtype(torch::kInt64));
    }

    // Pointers
    const int64_t* li_pk_ptr = li_partkey.data_ptr<int64_t>();
    const int64_t* li_sk_ptr = li_suppkey.data_ptr<int64_t>();
    const double* li_qty_ptr = li_quantity.data_ptr<double>();
    
    const int64_t* ps_pk_ptr = ps_partkey.data_ptr<int64_t>();
    const int64_t* ps_sk_ptr = ps_suppkey.data_ptr<int64_t>();
    const double* ps_avail_ptr = ps_availqty.data_ptr<double>();
    
    const int64_t* s_sk_ptr = s_suppkey.data_ptr<int64_t>();

    // Allocate device memory for aggregation
    // Use a hash table size that's a power of 2 and larger than expected unique keys
    int64_t hash_table_size = 2097152; // 2^21, should be enough for most cases
    
    torch::Tensor li_unique_keys = torch::full({hash_table_size}, -1LL, li_partkey.options().dtype(torch::kInt64));
    torch::Tensor li_key_sums = torch::zeros({hash_table_size}, li_quantity.options());
    torch::Tensor li_key_counts = torch::zeros({hash_table_size}, li_partkey.options().dtype(torch::kInt64));
    
    int64_t* li_keys_ptr = li_unique_keys.data_ptr<int64_t>();
    double* li_sums_ptr = li_key_sums.data_ptr<double>();
    int64_t* li_counts_ptr = li_key_counts.data_ptr<int64_t>();

    // Launch aggregation kernel
    int blocks_agg = (n_li + BLOCK_SIZE - 1) / BLOCK_SIZE;
    aggregate_lineitem_kernel<<<blocks_agg, BLOCK_SIZE>>>(
        li_pk_ptr, li_sk_ptr, li_qty_ptr, n_li,
        li_keys_ptr, li_sums_ptr, li_counts_ptr, hash_table_size
    );
    cudaDeviceSynchronize();

    // Filter partsupp
    torch::Tensor ps_qualifies = torch::empty({n_ps}, li_partkey.options().dtype(torch::kBool));
    bool* ps_qual_ptr = ps_qualifies.data_ptr<bool>();
    
    int blocks_ps = (n_ps + BLOCK_SIZE - 1) / BLOCK_SIZE;
    filter_partsupp_kernel<<<blocks_ps, BLOCK_SIZE>>>(
        ps_pk_ptr, ps_sk_ptr, ps_avail_ptr, n_ps,
        li_keys_ptr, li_sums_ptr, hash_table_size,
        ps_qual_ptr
    );
    cudaDeviceSynchronize();

    // Collect qualifying ps_suppkeys
    // First count them
    torch::Tensor ps_qual_count_tensor = torch::zeros({1}, li_partkey.options().dtype(torch::kInt64));
    int64_t* ps_qual_count_ptr = ps_qual_count_tensor.data_ptr<int64_t>();
    
    // Use thrust to count and collect
    // For simplicity, do it on host for now (qualifying rows should be much smaller)
    torch::Tensor ps_qualifies_cpu = ps_qualifies.to(torch::kCPU);
    torch::Tensor ps_suppkey_cpu = ps_suppkey.to(torch::kCPU);
    
    bool* ps_qual_cpu = ps_qualifies_cpu.data_ptr<bool>();
    int64_t* ps_sk_cpu = ps_suppkey_cpu.data_ptr<int64_t>();
    
    std::vector<int64_t> qual_ps_sk_vec;
    for (int64_t i = 0; i < n_ps; i++) {
        if (ps_qual_cpu[i]) {
            qual_ps_sk_vec.push_back(ps_sk_cpu[i]);
        }
    }
    
    // Sort and unique
    std::sort(qual_ps_sk_vec.begin(), qual_ps_sk_vec.end());
    qual_ps_sk_vec.erase(std::unique(qual_ps_sk_vec.begin(), qual_ps_sk_vec.end()), qual_ps_sk_vec.end());
    
    int64_t n_qual_ps = qual_ps_sk_vec.size();
    
    if (n_qual_ps == 0) {
        return torch::empty({0}, li_partkey.options().dtype(torch::kInt64));
    }
    
    // Copy to device
    torch::Tensor qual_ps_sk_tensor = torch::from_blob(
        qual_ps_sk_vec.data(), 
        {n_qual_ps}, 
        torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA)
    ).clone();
    const int64_t* qual_ps_sk_ptr = qual_ps_sk_tensor.data_ptr<int64_t>();

    // Filter supplier
    torch::Tensor s_qualifies = torch::empty({n_s}, li_partkey.options().dtype(torch::kBool));
    bool* s_qual_ptr = s_qualifies.data_ptr<bool>();
    
    int blocks_s = (n_s + BLOCK_SIZE - 1) / BLOCK_SIZE;
    filter_supplier_kernel<<<blocks_s, BLOCK_SIZE>>>(
        s_sk_ptr, n_s, qual_ps_sk_ptr, n_qual_ps, s_qual_ptr
    );
    cudaDeviceSynchronize();

    // Collect qualifying supplier indices
    torch::Tensor output_indices = torch::empty({n_s}, li_partkey.options().dtype(torch::kInt64));
    torch::Tensor output_count_tensor = torch::zeros({1}, li_partkey.options().dtype(torch::kInt64));
    int64_t* out_idx_ptr = output_indices.data_ptr<int64_t>();
    int64_t* out_count_ptr = output_count_tensor.data_ptr<int64_t>();
    
    collect_indices_kernel<<<blocks_s, BLOCK_SIZE>>>(
        s_qual_ptr, n_s, out_idx_ptr, out_count_ptr
    );
    cudaDeviceSynchronize();
    
    int64_t n_result = output_count_tensor.item<int64_t>();
    
    // Slice to actual size
    torch::Tensor result = output_indices.slice(0, 0, n_result).clone();
    
    return result;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q20_launcher", &q20_launcher, "TPC-H Q20 Core Logic (CUDA)");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q20_cuda_")
    cu_path = os.path.join(tmpdir, "_q20_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    
    # H100 is sm_90. Using -O3 and std=c++17.
    return load(
        name="q20_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=["-O3", "-arch=sm_90", "-std=c++17"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )

# Compile at import time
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
    Executes the core aggregation and filtering logic on GPU using CUDA.
    
    Replaces the reference PyTorch unique+scatter approach with fused CUDA kernels:
    1. Hash-based aggregation of lineitem quantities by (partkey, suppkey)
    2. Filter partsupp rows against aggregated sums
    3. Filter supplier rows against qualifying partsupp suppkeys
    
    This reduces memory passes and avoids large temporary tensors.
    """
    # Call CUDA launcher
    # The launcher returns indices into the supplier tensor that qualify
    selected_indices = _EXT.q20_launcher(
        l_partkey, l_suppkey, l_quantity,
        ps_partkey, ps_suppkey, ps_availqty,
        s_suppkey
    )
    
    # Map these indices to the original row indices (s_row_idx)
    # selected_indices contains positions in the s_suppkey tensor (0..N_s-1)
    # We need to return the actual row indices for cuDF iloc
    if selected_indices.numel() == 0:
        return torch.empty((0,), dtype=torch.int64, device='cuda')
        
    return s_row_idx[selected_indices]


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
          
    Description: TPC-H Q20 optimized with CUDA.
    - cuDF handles string filtering (part name, nation name) and joins (partsupp-part, supplier-nation).
    - CUDA handles the heavy aggregation (lineitem sum by part/supp) and multi-step filtering.
    - This avoids multiple PyTorch kernel launches and large temporary tensors for unique/scatter.
    
    Params:
        tables (dict[str, cudf.DataFrame]): Input tables.
        name_prefix (str): Prefix for part name filter.
        nation_name (str): Nation name for supplier filter.
        shipdate_lo (str): Start date (inclusive).
        shipdate_hi (str): End date (exclusive).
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
    # Inner join ensures we only keep partsupp rows for relevant parts
    filtered_partsupp = df_partsupp.merge(
        filtered_part, left_on="ps_partkey", right_on="p_partkey", how="inner"
    )[["ps_partkey", "ps_suppkey", "ps_availqty"]]

    # --- Filter lineitem by shipdate range ---
    # Convert to epoch days for efficient integer comparison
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

    # Convert tensors (ensure float64 for quantities to match reference precision)
    l_partkey_t = torch.as_tensor(filtered_lineitem["l_partkey"].to_cupy(), dtype=torch.int64)
    l_suppkey_t = torch.as_tensor(filtered_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(filtered_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)

    ps_partkey_t = torch.as_tensor(filtered_partsupp["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_suppkey_t = torch.as_tensor(filtered_partsupp["ps_suppkey"].to_cupy(), dtype=torch.int64)
    ps_availqty_t = torch.as_tensor(filtered_partsupp["ps_availqty"].to_cupy(), dtype=torch.float64)

    s_suppkey_t = torch.as_tensor(supplier_in_nation["s_suppkey"].to_cupy(), dtype=torch.int64)
    s_row_idx_t = torch.as_tensor(s_row_idx_series.to_cupy(), dtype=torch.int64)

    # Run CUDA kernel
    selected_idx_t = _query_core(
        l_partkey_t, l_suppkey_t, l_quantity_t,
        ps_partkey_t, ps_suppkey_t, ps_availqty_t,
        s_suppkey_t, s_row_idx_t,
    )

    # Materialize result via gather on cuDF side
    if selected_idx_t.numel() == 0:
        result = supplier_in_nation.iloc[0:0][["s_name", "s_address"]]
    else:
        selected_idx_cudf = cudf.Series(selected_idx_t.to_dlpack())
        # Use iloc with the indices
        result = supplier_in_nation.iloc[selected_idx_cudf.to_pandas().tolist()][["s_name", "s_address"]]
    
    # Sort by s_name as per SQL
    result = result.sort_values("s_name").reset_index(drop=True)
    return result
