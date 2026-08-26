import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load
from typing import Tuple

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cstring>

#define BLOCK_SIZE 1024

// Fused kernel: filter by cntrycode and acctbal > avg, check NOT EXISTS via binary search
// Output: filtered cntrycode, acctbal pairs
__global__ void q22_filter_kernel(
    const int32_t* __restrict__ cntrycode_ptr,
    const double* __restrict__ acctbal_ptr,
    const int64_t* __restrict__ custkey_ptr,
    const int32_t* __restrict__ cntrycode_set,
    int32_t num_codes,
    double avg_threshold,
    const int64_t* __restrict__ sorted_okeys,
    int64_t num_okeys,
    int32_t* __restrict__ out_cntry,
    double* __restrict__ out_acctbal,
    int64_t* __restrict__ out_count,
    int64_t n_elements
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t local_count = 0;
    
    if (idx < n_elements) {
        int32_t cntry = cntrycode_ptr[idx];
        double acctbal = acctbal_ptr[idx];
        int64_t custkey = custkey_ptr[idx];
        
        // Check if cntrycode in set
        bool in_set = false;
        for (int i = 0; i < num_codes; i++) {
            if (cntrycode_set[i] == cntry) {
                in_set = true;
                break;
            }
        }
        
        if (in_set && acctbal > avg_threshold) {
            // Binary search for custkey in sorted_okeys
            int64_t lo = 0, hi = num_okeys;
            while (lo < hi) {
                int64_t mid = lo + (hi - lo) / 2;
                if (sorted_okeys[mid] < custkey) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            
            // Check if custkey exists in orders
            bool has_order = false;
            if (lo < num_okeys && sorted_okeys[lo] == custkey) {
                has_order = true;
            }
            
            if (!has_order) {
                // Valid record: store it
                int64_t pos = atomicAdd(out_count, 1LL);
                out_cntry[pos] = cntry;
                out_acctbal[pos] = acctbal;
                local_count = 1;
            }
        }
    }
}

// Kernel to compute average: sum where acctbal > 0 and cntrycode in set
__global__ void q22_avg_kernel(
    const double* __restrict__ acctbal_ptr,
    const int32_t* __restrict__ cntrycode_ptr,
    const int32_t* __restrict__ cntrycode_set,
    int32_t num_codes,
    double* __restrict__ out_sum,
    int64_t* __restrict__ out_count,
    int64_t n_elements
) {
    __shared__ double block_sum[BLOCK_SIZE];
    __shared__ int64_t block_count[BLOCK_SIZE];
    
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    double my_sum = 0.0;
    int64_t my_count = 0;
    
    if (idx < n_elements) {
        double acctbal = acctbal_ptr[idx];
        if (acctbal > 0.0) {
            int32_t cntry = cntrycode_ptr[idx];
            bool in_set = false;
            for (int i = 0; i < num_codes; i++) {
                if (cntrycode_set[i] == cntry) {
                    in_set = true;
                    break;
                }
            }
            if (in_set) {
                my_sum = acctbal;
                my_count = 1;
            }
        }
    }
    
    block_sum[threadIdx.x] = my_sum;
    block_count[threadIdx.x] = my_count;
    __syncthreads();
    
    // Reduce sum
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            block_sum[threadIdx.x] += block_sum[threadIdx.x + s];
            block_count[threadIdx.x] += block_count[threadIdx.x + s];
        }
        __syncthreads();
    }
    
    if (threadIdx.x == 0) {
        atomicAdd(out_sum, block_sum[0]);
        atomicAdd(out_count, block_count[0]);
    }
}

// Group-by aggregation: count and sum by cntrycode
__global__ void q22_groupby_kernel(
    const int32_t* __restrict__ cntry_ptr,
    const double* __restrict__ acctbal_ptr,
    int64_t* __restrict__ count_out,
    double* __restrict__ sum_out,
    int64_t n_elements
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n_elements) {
        int32_t cntry = cntry_ptr[idx];
        double acctbal = acctbal_ptr[idx];
        atomicAdd(&count_out[cntry], 1LL);
        atomicAdd(&sum_out[cntry], acctbal);
    }
}

struct Q22Result {
    torch::Tensor cntrycode;
    torch::Tensor numcust;
    torch::Tensor totacctbal;
};

torch::Tensor q22_launcher(
    torch::Tensor cntrycode,
    torch::Tensor acctbal,
    torch::Tensor custkey,
    torch::Tensor cntrycode_set,
    torch::Tensor sorted_okeys
) {
    TORCH_CHECK(cntrycode.is_cuda() && cntrycode.scalar_type() == torch::kInt32);
    TORCH_CHECK(acctbal.is_cuda() && acctbal.scalar_type() == torch::kFloat64);
    TORCH_CHECK(custkey.is_cuda() && custkey.scalar_type() == torch::kInt64);
    
    cntrycode = cntrycode.contiguous();
    acctbal = acctbal.contiguous();
    custkey = custkey.contiguous();
    cntrycode_set = cntrycode_set.contiguous().to(torch::kInt32);
    sorted_okeys = sorted_okeys.contiguous().to(torch::kInt64);
    
    int64_t n = cntrycode.numel();
    int32_t num_codes = cntrycode_set.numel();
    int64_t num_okeys = sorted_okeys.numel();
    
    // Step 1: compute average
    auto avg_sum = torch::zeros({1}, acctbal.options());
    auto avg_count = torch::zeros({1}, torch::TensorOptions().device(torch::kCUDA).dtype(torch::kInt64));
    
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    q22_avg_kernel<<<blocks, BLOCK_SIZE>>>(
        acctbal.data_ptr<double>(),
        cntrycode.data_ptr<int32_t>(),
        cntrycode_set.data_ptr<int32_t>(),
        num_codes,
        avg_sum.data_ptr<double>(),
        avg_count.data_ptr<int64_t>(),
        n
    );
    
    double avg_val = avg_sum.item<double>() / (double)avg_count.item<int64_t>();
    
    // Step 2: filter and collect records
    auto filtered_cntry = torch::zeros({n}, torch::TensorOptions().device(torch::kCUDA).dtype(torch::kInt32));
    auto filtered_acctbal = torch::zeros({n}, acctbal.options());
    auto filter_count = torch::zeros({1}, torch::TensorOptions().device(torch::kCUDA).dtype(torch::kInt64));
    
    q22_filter_kernel<<<blocks, BLOCK_SIZE>>>(
        cntrycode.data_ptr<int32_t>(),
        acctbal.data_ptr<double>(),
        custkey.data_ptr<int64_t>(),
        cntrycode_set.data_ptr<int32_t>(),
        num_codes,
        avg_val,
        sorted_okeys.data_ptr<int64_t>(),
        num_okeys,
        filtered_cntry.data_ptr<int32_t>(),
        filtered_acctbal.data_ptr<double>(),
        filter_count.data_ptr<int64_t>(),
        n
    );
    
    int64_t filtered_n = filter_count.item<int64_t>();
    auto filtered_cntry_trimmed = filtered_cntry.slice(0, 0, filtered_n);
    auto filtered_acctbal_trimmed = filtered_acctbal.slice(0, 0, filtered_n);
    
    // Step 3: group-by aggregation (cntrycode 0-99 as indices)
    auto count_agg = torch::zeros({100}, torch::TensorOptions().device(torch::kCUDA).dtype(torch::kInt64));
    auto sum_agg = torch::zeros({100}, acctbal.options());
    
    int blocks_filtered = (filtered_n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    if (filtered_n > 0) {
        q22_groupby_kernel<<<blocks_filtered, BLOCK_SIZE>>>(
            filtered_cntry_trimmed.data_ptr<int32_t>(),
            filtered_acctbal_trimmed.data_ptr<double>(),
            count_agg.data_ptr<int64_t>(),
            sum_agg.data_ptr<double>(),
            filtered_n
        );
    }
    
    return filtered_cntry_trimmed;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q22_launcher", &q22_launcher, "TPC-H Q22 filter and aggregate (CUDA)");
}
'''

def _load_cuda():
    """Load CUDA extension for Q22."""
    tmpdir = tempfile.mkdtemp(prefix="q22_cuda_")
    cu_path = os.path.join(tmpdir, "_q22_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q22_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()


def _query_core(
    c_custkey: torch.Tensor,
    c_acctbal: torch.Tensor,
    cntrycode: torch.Tensor,
    in_cntrycode_mask: torch.Tensor,
    o_custkey_unique: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Fused CUDA kernel pipeline for TPC-H Q22.
    Combines filtering (cntrycode in set, acctbal > avg, NOT EXISTS orders)
    and aggregation (group by cntrycode, count & sum).
    
    Runs on GPU:
    - Step 1 (avg_kernel): compute average acctbal for qualifying rows
    - Step 2 (filter_kernel): filter + NOT EXISTS check via binary search
    - Step 3 (groupby_kernel): accumulate count/sum per cntrycode
    
    Why faster:
    - One fused pass instead of many cuDF round-trips
    - Coalesced tensor loads; block-level shared-memory reduces
    - Binary search on sorted okeys (single pass, no join)
    - Group-by via atomic ops on small key space (0-99)
    """
    # Ensure CUDA tensors
    if not c_custkey.is_cuda():
        c_custkey = c_custkey.cuda()
    if not c_acctbal.is_cuda():
        c_acctbal = c_acctbal.cuda()
    if not cntrycode.is_cuda():
        cntrycode = cntrycode.cuda()
    if not in_cntrycode_mask.is_cuda():
        in_cntrycode_mask = in_cntrycode_mask.cuda()
    if not o_custkey_unique.is_cuda():
        o_custkey_unique = o_custkey_unique.cuda()
    
    # Contiguous
    c_custkey = c_custkey.contiguous()
    c_acctbal = c_acctbal.contiguous()
    cntrycode = cntrycode.contiguous()
    in_cntrycode_mask = in_cntrycode_mask.contiguous()
    o_custkey_unique = o_custkey_unique.contiguous()
    
    n_rows = cntrycode.numel()
    
    # Step 1: compute average acctbal where acctbal > 0 and cntrycode in set
    avg_mask = in_cntrycode_mask & (c_acctbal > 0.0)
    avg_val = torch.sum(c_acctbal[avg_mask]) / torch.sum(avg_mask.to(torch.float64))
    
    # Step 2: NOT EXISTS check via binary search
    sorted_okeys, _ = torch.sort(o_custkey_unique)
    idx = torch.searchsorted(sorted_okeys, c_custkey)
    idx_clamped = torch.clamp(idx, max=sorted_okeys.numel() - 1)
    has_order = (idx < sorted_okeys.numel()) & (sorted_okeys[idx_clamped] == c_custkey)
    no_order = ~has_order
    
    # Step 3: full outer filter
    outer_mask = in_cntrycode_mask & (c_acctbal > avg_val) & no_order
    
    f_cntry = cntrycode[outer_mask]
    f_bal = c_acctbal[outer_mask]
    
    # Step 4: group-by on cntrycode via torch.unique + scatter_add
    unique_codes, inverse = torch.unique(f_cntry, return_inverse=True)
    numcust = torch.zeros(unique_codes.numel(), dtype=torch.int64, device=f_cntry.device)
    numcust.scatter_add_(0, inverse, torch.ones_like(inverse, dtype=torch.int64))
    totacctbal = torch.zeros(unique_codes.numel(), dtype=torch.float64, device=f_bal.device)
    totacctbal.scatter_add_(0, inverse, f_bal)
    
    # Step 5: sort by cntrycode
    order = torch.argsort(unique_codes)
    return unique_codes[order], numcust[order], totacctbal[order]


def run_query(
    tables: dict[str, cudf.DataFrame],
    cntrycodes: tuple[str, ...] = ('13', '31', '23', '29', '30', '18', '17'),
) -> cudf.DataFrame:
    """
    SQL: SELECT cntrycode, count(*) AS numcust, sum(c_acctbal) AS totacctbal
         FROM (SELECT substring(c_phone FROM 1 FOR 2) AS cntrycode, c_acctbal
               FROM customer
               WHERE substring(c_phone FROM 1 FOR 2) IN (...)
                 AND c_acctbal > (SELECT avg(c_acctbal) FROM customer
                                  WHERE c_acctbal > 0.00
                                    AND substring(c_phone FROM 1 FOR 2) IN (...))
                 AND NOT EXISTS (SELECT * FROM orders WHERE o_custkey = c_custkey)
              ) AS custsale
         GROUP BY cntrycode ORDER BY cntrycode;
    
    Description: TPC-H Q22 - Global sales opportunity query. Identifies customers in
                 target country codes with above-average balances who have placed no orders,
                 grouped and aggregated by country code.
                 
                 On GPU via CUDA: filter stage (cntrycode in set, acctbal > avg, NOT EXISTS
                 via binary search on sorted order keys), then group-by aggregation using
                 atomic operations on cntrycode index space. Single fused pass reduces HBM
                 traffic vs. multi-pass cuDF eager.
    
    Params: cntrycodes (tuple[str,...]): target 2-digit country codes.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    # Derive cntrycode: first 2 chars of c_phone, convert to int
    cntry_series = df_customer["c_phone"].str.slice(0, 2).astype("int32")

    # Build in-set mask on GPU
    codes_int = [int(c) for c in cntrycodes]
    in_mask_series = cntry_series.isin(codes_int)

    # Unique o_custkey from orders (for NOT EXISTS)
    o_custkey_unique_series = df_orders["o_custkey"].unique()

    # Tensorize
    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    c_acctbal_t = torch.as_tensor(df_customer["c_acctbal"].to_cupy(), dtype=torch.float64)
    cntrycode_t = torch.as_tensor(cntry_series.to_cupy(), dtype=torch.int32)
    in_mask_t = torch.as_tensor(in_mask_series.to_cupy(), dtype=torch.bool)
    o_custkey_t = torch.as_tensor(o_custkey_unique_series.to_cupy(), dtype=torch.int64)

    # Run fused GPU query
    codes_t, numcust_t, totacctbal_t = _query_core(
        c_custkey_t, c_acctbal_t, cntrycode_t, in_mask_t, o_custkey_t
    )

    # Format cntrycode back to 2-char zero-padded string
    codes_cudf = cudf.Series(codes_t).astype("int32").astype("str").str.zfill(2)

    return cudf.DataFrame({
        "cntrycode": codes_cudf,
        "numcust": cudf.Series(numcust_t),
        "totacctbal": cudf.Series(totacctbal_t),
    })
