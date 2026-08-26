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

// Simple kernel: aggregate quantities by composite key using sorted approach
// Assumes input is already sorted by key
__global__ void aggregate_sorted_kernel(
    const int64_t* __restrict__ keys,
    const double* __restrict__ quantities,
    int64_t n_elements,
    int64_t* __restrict__ unique_keys,
    double* __restrict__ unique_sums,
    unsigned long long* __restrict__ n_unique
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elements) return;
    
    int64_t key = keys[idx];
    double qty = quantities[idx];
    
    bool is_first = (idx == 0) || (keys[idx - 1] != key);
    if (is_first) {
        // Find sum for this group
        double sum = qty;
        int64_t j = idx + 1;
        while (j < n_elements && keys[j] == key) {
            sum += quantities[j];
            j++;
        }
        
        unsigned long long pos = atomicAdd(n_unique, 1ULL);
        unique_keys[pos] = key;
        unique_sums[pos] = sum;
    }
}

// Kernel: Filter partsupp and collect qualifying suppkeys
__global__ void filter_and_collect_kernel(
    const int64_t* __restrict__ ps_keys,
    const int64_t* __restrict__ ps_suppkeys,
    const int64_t* __restrict__ ps_availqty,
    const int64_t* __restrict__ agg_keys,
    const double* __restrict__ agg_sums,
    int64_t n_ps,
    int64_t n_agg,
    int64_t* __restrict__ qualifying_suppkeys,
    unsigned long long* __restrict__ qualifying_count
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_ps) return;
    
    int64_t key = ps_keys[idx];
    int64_t suppkey = ps_suppkeys[idx];
    int64_t availqty = ps_availqty[idx];
    
    // Binary search for key in aggregated results
    int64_t left = 0, right = n_agg - 1;
    double sum_qty = 0.0;
    bool found = false;
    
    while (left <= right) {
        int64_t mid = left + (right - left) / 2;
        if (agg_keys[mid] == key) {
            sum_qty = agg_sums[mid];
            found = true;
            break;
        } else if (agg_keys[mid] < key) {
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }
    
    if (found && sum_qty > 0 && static_cast<double>(availqty) > 0.5 * sum_qty) {
        unsigned long long pos = atomicAdd(qualifying_count, 1ULL);
        qualifying_suppkeys[pos] = suppkey;
    }
}

// Kernel: Match suppliers
__global__ void match_suppliers_kernel(
    const int64_t* __restrict__ s_suppkey,
    const int64_t* __restrict__ qualifying_suppkeys,
    int64_t n_s,
    int64_t n_qual,
    const int64_t* __restrict__ s_row_idx,
    int64_t* __restrict__ selected_indices,
    unsigned long long* __restrict__ selected_count
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_s) return;
    
    int64_t suppkey = s_suppkey[idx];
    bool found = false;
    
    // Binary search through sorted qualifying suppkeys
    int64_t left = 0, right = n_qual - 1;
    while (left <= right) {
        int64_t mid = left + (right - left) / 2;
        if (qualifying_suppkeys[mid] == suppkey) {
            found = true;
            break;
        } else if (qualifying_suppkeys[mid] < suppkey) {
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }
    
    if (found) {
        unsigned long long pos = atomicAdd(selected_count, 1ULL);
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
    
    // Create composite keys for lineitem: (partkey << 32) | suppkey
    auto li_keys = torch::empty({n_li}, torch::dtype(torch::kInt64).device(torch::kCUDA));
    auto ps_keys = torch::empty({n_ps}, torch::dtype(torch::kInt64).device(torch::kCUDA));
    
    // Compute keys on GPU
    auto li_keys_ptr = li_keys.data_ptr<int64_t>();
    auto ps_keys_ptr = ps_keys.data_ptr<int64_t>();
    auto l_partkey_ptr = l_partkey.data_ptr<int64_t>();
    auto l_suppkey_ptr = l_suppkey.data_ptr<int64_t>();
    auto ps_partkey_ptr = ps_partkey.data_ptr<int64_t>();
    auto ps_suppkey_ptr = ps_suppkey.data_ptr<int64_t>();
    
    for (int64_t i = 0; i < n_li; i++) {
        li_keys_ptr[i] = (l_partkey_ptr[i] << 32) | (l_suppkey_ptr[i] & 0xFFFFFFFF);
    }
    for (int64_t i = 0; i < n_ps; i++) {
        ps_keys_ptr[i] = (ps_partkey_ptr[i] << 32) | (ps_suppkey_ptr[i] & 0xFFFFFFFF);
    }
    
    // Sort lineitem by keys for grouped aggregation
    auto li_sort_result = torch::sort(li_keys);
    auto li_sorted_indices = std::get<1>(li_sort_result);
    auto li_keys_sorted = li_keys.index_select(0, li_sorted_indices);
    auto l_quantity_sorted = l_quantity.index_select(0, li_sorted_indices);
    
    // Sort partsupp by keys for binary search
    auto ps_sort_result = torch::sort(ps_keys);
    auto ps_sorted_indices = std::get<1>(ps_sort_result);
    auto ps_keys_sorted = ps_keys.index_select(0, ps_sorted_indices);
    auto ps_suppkey_sorted = ps_suppkey.index_select(0, ps_sorted_indices);
    auto ps_availqty_sorted = ps_availqty.index_select(0, ps_sorted_indices);
    
    // Aggregate sorted lineitem
    auto agg_keys = torch::empty({n_li}, torch::dtype(torch::kInt64).device(torch::kCUDA));
    auto agg_sums = torch::empty({n_li}, torch::dtype(torch::kFloat64).device(torch::kCUDA));
    auto n_unique_tensor = torch::zeros({1}, torch::dtype(torch::kInt64).device(torch::kCUDA));
    
    int blocks_agg = (n_li + BLOCK_SIZE - 1) / BLOCK_SIZE;
    aggregate_sorted_kernel<<<blocks_agg, BLOCK_SIZE>>>(
        li_keys_sorted.data_ptr<int64_t>(),
        l_quantity_sorted.data_ptr<double>(),
        n_li,
        agg_keys.data_ptr<int64_t>(),
        agg_sums.data_ptr<double>(),
        reinterpret_cast<unsigned long long*>(n_unique_tensor.data_ptr<int64_t>())
    );
    cudaDeviceSynchronize();
    
    auto n_unique_cpu = n_unique_tensor.cpu();
    int64_t n_agg = n_unique_cpu.data_ptr<int64_t>()[0];
    
    agg_keys = agg_keys.slice(0, 0, n_agg).contiguous();
    agg_sums = agg_sums.slice(0, 0, n_agg).contiguous();
    
    // Filter and collect qualifying suppkeys
    auto qualifying_suppkeys = torch::empty({n_ps}, torch::dtype(torch::kInt64).device(torch::kCUDA));
    auto qualifying_count_tensor = torch::zeros({1}, torch::dtype(torch::kInt64).device(torch::kCUDA));
    
    int blocks_ps = (n_ps + BLOCK_SIZE - 1) / BLOCK_SIZE;
    filter_and_collect_kernel<<<blocks_ps, BLOCK_SIZE>>>(
        ps_keys_sorted.data_ptr<int64_t>(),
        ps_suppkey_sorted.data_ptr<int64_t>(),
        ps_availqty_sorted.data_ptr<int64_t>(),
        agg_keys.data_ptr<int64_t>(),
        agg_sums.data_ptr<double>(),
        n_ps,
        n_agg,
        qualifying_suppkeys.data_ptr<int64_t>(),
        reinterpret_cast<unsigned long long*>(qualifying_count_tensor.data_ptr<int64_t>())
    );
    cudaDeviceSynchronize();
    
    auto qual_count_cpu = qualifying_count_tensor.cpu();
    int64_t n_qual = qual_count_cpu.data_ptr<int64_t>()[0];
    
    if (n_qual > 0) {
        qualifying_suppkeys = qualifying_suppkeys.slice(0, 0, n_qual).contiguous();
        // Sort qualifying suppkeys for binary search
        auto qual_sort_result = torch::sort(qualifying_suppkeys);
        qualifying_suppkeys = std::get<0>(qual_sort_result);
    } else {
        qualifying_suppkeys = torch::empty({0}, torch::kInt64).cuda();
    }
    
    // Match suppliers
    auto selected_indices = torch::empty({n_s}, torch::kInt64).cuda();
    auto selected_count_tensor = torch::zeros({1}, torch::dtype(torch::kInt64).device(torch::kCUDA));
    
    int blocks_s = (n_s + BLOCK_SIZE - 1) / BLOCK_SIZE;
    match_suppliers_kernel<<<blocks_s, BLOCK_SIZE>>>(
        s_suppkey.data_ptr<int64_t>(),
        qualifying_suppkeys.data_ptr<int64_t>(),
        n_s,
        n_qual,
        s_row_idx.data_ptr<int64_t>(),
        selected_indices.data_ptr<int64_t>(),
        reinterpret_cast<unsigned long long*>(selected_count_tensor.data_ptr<int64_t>())
    );
    cudaDeviceSynchronize();
    
    auto sel_count_cpu = selected_count_tensor.cpu();
    int64_t n_selected = sel_count_cpu.data_ptr<int64_t>()[0];
    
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
    
    Runs on GPU: Creates composite keys, sorts for grouping, aggregates quantities,
    filters partsupp rows, and matches with suppliers using binary search.
    
    Why faster: Uses sorted aggregation and binary search instead of hash tables,
    reducing atomic contention and improving cache locality on H100.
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
