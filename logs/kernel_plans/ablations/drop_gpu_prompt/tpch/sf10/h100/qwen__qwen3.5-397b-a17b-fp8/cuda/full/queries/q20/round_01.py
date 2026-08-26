import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <thrust/device_ptr.h>
#include <thrust/sort.h>
#include <thrust/reduce.h>
#include <thrust/unique.h>
#include <thrust/copy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/tuple.h>
#include <thrust/binary_search.h>
#include <thrust/execution_policy.h>

// Functor to check if a partsupp row qualifies based on lineitem aggregation
struct PSQualifyFunctor {
    const int64_t* ps_pk;
    const int64_t* ps_sk;
    const double* ps_avail;
    const thrust::tuple<int64_t, int64_t>* li_keys; // Unique aggregated keys
    const double* li_sums;
    int64_t n_li_unique;

    __host__ __device__
    bool operator()(const int64_t idx) const {
        thrust::tuple<int64_t, int64_t> key(ps_pk[idx], ps_sk[idx]);
        
        // Binary search in sorted unique LI keys
        int64_t lo = 0, hi = n_li_unique;
        while (lo < hi) {
            int64_t mid = lo + (hi - lo) / 2;
            if (li_keys[mid] < key) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        
        if (lo < n_li_unique && li_keys[lo] == key) {
            // Found matching lineitem aggregation
            // Condition: ps_availqty > 0.5 * sum_qty
            // Note: Reference also requires sum_qty > 0, which is true if found in LI reduction
            return ps_avail[idx] > 0.5 * li_sums[lo];
        }
        return false;
    }
};

// Functor to check if a supplier row qualifies based on qualifying partsupp suppkeys
struct SuppQualifyFunctor {
    const int64_t* s_sk;
    const int64_t* qual_ps_sk;
    int64_t n_qual_ps;

    __host__ __device__
    bool operator()(const int64_t idx) const {
        int64_t key = s_sk[idx];
        // Binary search in sorted unique qualifying ps_suppkeys
        const int64_t* it = thrust::binary_search(
            thrust::seq, // Use seq for device-side call inside functor to avoid nested policy issues
            qual_ps_sk, 
            qual_ps_sk + n_qual_ps, 
            key
        );
        return it;
    }
};

// We need a custom binary search that returns bool for the functor above 
// because thrust::binary_search with thrust::seq inside device code might be tricky depending on context.
// Implementing raw binary search in the functor is safer.
struct SuppQualifyFunctorRaw {
    const int64_t* s_sk;
    const int64_t* qual_ps_sk;
    int64_t n_qual_ps;

    __host__ __device__
    bool operator()(const int64_t idx) const {
        int64_t key = s_sk[idx];
        int64_t lo = 0, hi = n_qual_ps;
        while (lo < hi) {
            int64_t mid = lo + (hi - lo) / 2;
            if (qual_ps_sk[mid] < key) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if (lo < n_qual_ps && qual_ps_sk[lo] == key) {
            return true;
        }
        return false;
    }
};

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

    // 1. Aggregate Lineitem: Sum quantity by (partkey, suppkey)
    // Use Thrust zip iterator to treat (pk, sk) as a single key
    auto li_keys_begin = thrust::make_zip_iterator(thrust::make_tuple(li_pk_ptr, li_sk_ptr));
    auto li_keys_end = li_keys_begin + n_li;
    
    // Create device vectors for sorted keys and values to perform reduction
    // We need to sort keys and quantities together
    thrust::device_vector<thrust::tuple<int64_t, int64_t>> d_li_keys(n_li);
    thrust::device_vector<double> d_li_qty(n_li);
    
    thrust::copy(li_keys_begin, li_keys_end, d_li_keys.begin());
    thrust::copy(li_qty_ptr, li_qty_ptr + n_li, d_li_qty.begin());

    // Sort by keys
    thrust::sort_by_key(d_li_keys.begin(), d_li_keys.end(), d_li_qty.begin());

    // Reduce by key
    thrust::device_vector<thrust::tuple<int64_t, int64_t>> d_unique_li_keys(n_li);
    thrust::device_vector<double> d_li_sums(n_li);
    
    auto new_end = thrust::reduce_by_key(
        d_li_keys.begin(), d_li_keys.end(),
        d_li_qty.begin(),
        d_unique_li_keys.begin(),
        d_li_sums.begin()
    );
    
    int64_t n_li_unique = new_end.first - d_unique_li_keys.begin();

    // 2. Filter Partsupp
    // Identify ps_suppkey where condition holds
    thrust::device_vector<int64_t> d_qual_ps_sk(n_ps);
    
    PSQualifyFunctor ps_pred{
        ps_pk_ptr, ps_sk_ptr, ps_avail_ptr,
        thrust::raw_pointer_cast(d_unique_li_keys.data()),
        thrust::raw_pointer_cast(d_li_sums.data()),
        n_li_unique
    };
    
    auto qual_end = thrust::copy_if(
        thrust::make_counting_iterator<int64_t>(0),
        thrust::make_counting_iterator<int64_t>(n_ps),
        d_qual_ps_sk.begin(),
        ps_pred
    );
    
    int64_t n_qual_ps = qual_end - d_qual_ps_sk.begin();

    if (n_qual_ps == 0) {
        return torch::empty({0}, li_partkey.options().dtype(torch::kInt64));
    }

    // Resize and Unique qualifying ps_suppkeys
    d_qual_ps_sk.resize(n_qual_ps);
    thrust::sort(d_qual_ps_sk.begin(), d_qual_ps_sk.end());
    auto unique_end = thrust::unique(d_qual_ps_sk.begin(), d_qual_ps_sk.end());
    n_qual_ps = unique_end - d_qual_ps_sk.begin();
    d_qual_ps_sk.resize(n_qual_ps);

    // 3. Filter Supplier
    // Identify supplier indices where s_suppkey is in qualifying ps_suppkeys
    thrust::device_vector<int64_t> d_result_indices(n_s);
    
    SuppQualifyFunctorRaw supp_pred{
        s_sk_ptr,
        thrust::raw_pointer_cast(d_qual_ps_sk.data()),
        n_qual_ps
    };
    
    auto result_end = thrust::copy_if(
        thrust::make_counting_iterator<int64_t>(0),
        thrust::make_counting_iterator<int64_t>(n_s),
        d_result_indices.begin(),
        supp_pred
    );
    
    int64_t n_result = result_end - d_result_indices.begin();

    // Copy result to torch tensor
    torch::Tensor result = torch::empty({n_result}, li_partkey.options().dtype(torch::kInt64));
    if (n_result > 0) {
        thrust::copy(d_result_indices.begin(), d_result_indices.begin() + n_result, result.data_ptr<int64_t>());
    }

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
    Executes the core aggregation and filtering logic on GPU using CUDA/Thrust.
    
    Replaces the reference PyTorch unique+scatter approach with a fused Thrust pipeline:
    1. Sort and Reduce lineitem by (partkey, suppkey) to get sums.
    2. Probe partsupp against aggregated lineitem sums.
    3. Collect qualifying suppkeys and unique them.
    4. Probe supplier against qualifying suppkeys.
    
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
          
    Description: TPC-H Q20 optimized with CUDA.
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
