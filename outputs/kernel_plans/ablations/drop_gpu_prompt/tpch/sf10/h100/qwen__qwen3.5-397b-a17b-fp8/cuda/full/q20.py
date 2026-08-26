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
#include <thrust/device_ptr.h>
#include <thrust/sort.h>
#include <thrust/reduce.h>
#include <thrust/unique.h>
#include <thrust/copy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/tuple.h>
#include <thrust/binary_search.h>
#include <thrust/execution_policy.h>

#define BLOCK_SIZE 1024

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
    
    // Binary search through sorted qualifying ps_suppkeys
    int64_t lo = 0, hi = n_qual_ps;
    while (lo < hi) {
        int64_t mid = lo + (hi - lo) / 2;
        if (qual_ps_suppkeys[mid] < sk) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if (lo < n_qual_ps && qual_ps_suppkeys[lo] == sk) {
        found = true;
    }
    
    s_qualifies[idx] = found;
}

// Kernel to collect qualifying supplier indices
__global__ void collect_indices_kernel(
    const bool* s_qualifies,
    int64_t n_s,
    int64_t* output_indices,
    unsigned long long int* output_count
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_s) return;
    
    if (s_qualifies[idx]) {
        unsigned long long int pos = atomicAdd(output_count, 1ULL);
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

    // 1. Aggregate lineitem by (partkey, suppkey) using Thrust
    // Create device vectors
    thrust::device_ptr<const int64_t> li_pk_dp(li_pk_ptr);
    thrust::device_ptr<const int64_t> li_sk_dp(li_sk_ptr);
    thrust::device_ptr<const double> li_qty_dp(li_qty_ptr);
    
    // Create zip iterator for keys
    auto li_keys_begin = thrust::make_zip_iterator(thrust::make_tuple(li_pk_dp, li_sk_dp));
    auto li_keys_end = li_keys_begin + n_li;
    
    // Copy to mutable device vectors for sorting
    thrust::device_vector<thrust::tuple<int64_t, int64_t>> d_li_keys(n_li);
    thrust::device_vector<double> d_li_qty(n_li);
    
    thrust::copy(li_keys_begin, li_keys_end, d_li_keys.begin());
    thrust::copy(li_qty_dp, li_qty_dp + n_li, d_li_qty.begin());
    
    // Sort by keys
    thrust::sort_by_key(d_li_keys.begin(), d_li_keys.end(), d_li_qty.begin());
    
    // Reduce by key to get sums
    thrust::device_vector<thrust::tuple<int64_t, int64_t>> d_unique_li_keys(n_li);
    thrust::device_vector<double> d_li_sums(n_li);
    
    auto new_end = thrust::reduce_by_key(
        d_li_keys.begin(), d_li_keys.end(),
        d_li_qty.begin(),
        d_unique_li_keys.begin(),
        d_li_sums.begin()
    );
    
    int64_t n_li_unique = new_end.first - d_unique_li_keys.begin();
    
    if (n_li_unique == 0) {
        return torch::empty({0}, li_partkey.options().dtype(torch::kInt64));
    }

    // 2. Filter partsupp rows
    // For each ps row, check if (ps_partkey, ps_suppkey) exists in aggregated LI
    // and if ps_availqty > 0.5 * sum_qty
    thrust::device_vector<int64_t> d_qual_ps_sk(n_ps);
    
    const thrust::tuple<int64_t, int64_t>* unique_keys_ptr = thrust::raw_pointer_cast(d_unique_li_keys.data());
    const double* sums_ptr = thrust::raw_pointer_cast(d_li_sums.data());
    
    auto qual_end = thrust::copy_if(
        thrust::make_counting_iterator<int64_t>(0),
        thrust::make_counting_iterator<int64_t>(n_ps),
        d_qual_ps_sk.begin(),
        [=] __device__ (int64_t idx) -> bool {
            thrust::tuple<int64_t, int64_t> key(ps_pk_ptr[idx], ps_sk_ptr[idx]);
            double avail = ps_avail_ptr[idx];
            
            // Binary search in sorted unique LI keys
            int64_t lo = 0, hi = n_li_unique;
            while (lo < hi) {
                int64_t mid = lo + (hi - lo) / 2;
                if (unique_keys_ptr[mid] < key) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            
            if (lo < n_li_unique && unique_keys_ptr[lo] == key) {
                double sum_qty = sums_ptr[lo];
                return (sum_qty > 0) && (avail > 0.5 * sum_qty);
            }
            return false;
        }
    );
    
    int64_t n_qual_ps = qual_end - d_qual_ps_sk.begin();
    
    if (n_qual_ps == 0) {
        return torch::empty({0}, li_partkey.options().dtype(torch::kInt64));
    }
    
    // Resize and unique qualifying ps_suppkeys
    d_qual_ps_sk.resize(n_qual_ps);
    thrust::sort(d_qual_ps_sk.begin(), d_qual_ps_sk.end());
    auto unique_end = thrust::unique(d_qual_ps_sk.begin(), d_qual_ps_sk.end());
    n_qual_ps = unique_end - d_qual_ps_sk.begin();
    d_qual_ps_sk.resize(n_qual_ps);
    
    const int64_t* qual_ps_sk_ptr = thrust::raw_pointer_cast(d_qual_ps_sk.data());

    // 3. Filter supplier rows
    thrust::device_vector<bool> d_s_qualifies(n_s);
    
    int blocks_s = (n_s + BLOCK_SIZE - 1) / BLOCK_SIZE;
    filter_supplier_kernel<<<blocks_s, BLOCK_SIZE>>>(
        s_sk_ptr, n_s, qual_ps_sk_ptr, n_qual_ps,
        thrust::raw_pointer_cast(d_s_qualifies.data())
    );
    cudaDeviceSynchronize();

    // 4. Collect qualifying supplier indices
    thrust::device_vector<int64_t> d_result_indices(n_s);
    thrust::device_vector<unsigned long long int> d_count(1, 0);
    
    int64_t* out_idx_ptr = thrust::raw_pointer_cast(d_result_indices.data());
    unsigned long long int* out_count_ptr = thrust::raw_pointer_cast(d_count.data());
    
    collect_indices_kernel<<<blocks_s, BLOCK_SIZE>>>(
        thrust::raw_pointer_cast(d_s_qualifies.data()), n_s,
        out_idx_ptr, out_count_ptr
    );
    cudaDeviceSynchronize();
    
    int64_t n_result = (int64_t)d_count[0];
    
    if (n_result == 0) {
        return torch::empty({0}, li_partkey.options().dtype(torch::kInt64));
    }
    
    // Copy result to torch tensor
    torch::Tensor result = torch::empty({n_result}, li_partkey.options().dtype(torch::kInt64));
    thrust::copy(d_result_indices.begin(), d_result_indices.begin() + n_result, result.data_ptr<int64_t>());
    
    return result;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q20_launcher", &q20_launcher, "TPC-H Q20 Core Logic (CUDA + Thrust)");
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
    Executes the core aggregation and filtering logic on GPU using CUDA + Thrust.
    
    Replaces the reference PyTorch unique+scatter approach with a fused Thrust pipeline:
    1. Sort and reduce lineitem by (partkey, suppkey) to get sums using thrust::reduce_by_key
    2. Filter partsupp rows by binary searching aggregated lineitem keys
    3. Collect and unique qualifying ps_suppkeys
    4. Filter supplier rows by binary searching qualifying ps_suppkeys
    
    This reduces memory passes and leverages optimized GPU primitives for sorting/searching.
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
          
    Description: TPC-H Q20 optimized with CUDA + Thrust.
    - cuDF handles string filtering (part name, nation name) and joins (partsupp-part, supplier-nation).
    - CUDA (Thrust) handles the heavy aggregation (lineitem sum by part/supp) and multi-step filtering.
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
