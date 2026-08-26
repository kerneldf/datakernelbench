import os
import tempfile
import torch
import cudf
from torch.utils.cpp_extension import load
from typing import Tuple

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cstdint>

#define BLOCK_SIZE 1024

// -----------------------------------------------------------------------
// Kernel 1: Compute avg(c_acctbal) for customers where
//   in_cntrycode_mask == true AND c_acctbal > 0
// Returns sum and count in two output arrays (one element each).
// -----------------------------------------------------------------------
__global__ void q22_avg_kernel(
    const double* __restrict__ acctbal_ptr,
    const bool*   __restrict__ in_mask_ptr,
    double* __restrict__ out_sum,
    int64_t* __restrict__ out_count,
    int64_t n
) {
    __shared__ double block_sum[BLOCK_SIZE];
    __shared__ int64_t block_cnt[BLOCK_SIZE];

    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    double my_sum = 0.0;
    int64_t my_cnt = 0;

    if (idx < n) {
        double bal = acctbal_ptr[idx];
        bool keep = in_mask_ptr[idx] && (bal > 0.0);
        if (keep) {
            my_sum = bal;
            my_cnt = 1;
        }
    }

    block_sum[threadIdx.x] = my_sum;
    block_cnt[threadIdx.x] = my_cnt;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            block_sum[threadIdx.x] += block_sum[threadIdx.x + s];
            block_cnt[threadIdx.x] += block_cnt[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(out_sum, block_sum[0]);
        atomicAdd((unsigned long long*)out_count, (unsigned long long)block_cnt[0]);
    }
}

// -----------------------------------------------------------------------
// Kernel 2: Filter mask for outer query:
//   in_cntrycode_mask AND c_acctbal > avg_val AND NOT EXISTS order
//
// NOT EXISTS: binary search on sorted unique o_custkey array.
// Writes compact indices using atomic counter (stream compaction).
// -----------------------------------------------------------------------
__global__ void q22_filter_kernel(
    const int64_t* __restrict__ custkey_ptr,
    const double*  __restrict__ acctbal_ptr,
    const int32_t* __restrict__ cntrycode_ptr,
    const bool*    __restrict__ in_mask_ptr,
    const int64_t* __restrict__ sorted_okeys_ptr,
    int64_t n_okeys,
    double avg_val,
    int64_t n,
    // outputs
    int32_t* __restrict__ out_cntry,
    double*  __restrict__ out_bal,
    int32_t* __restrict__ out_count
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    bool in_mask = in_mask_ptr[idx];
    if (!in_mask) return;

    double bal = acctbal_ptr[idx];
    if (bal <= avg_val) return;

    // Binary search for custkey in sorted_okeys (NOT EXISTS check)
    int64_t ckey = custkey_ptr[idx];
    int64_t lo = 0, hi = n_okeys;
    while (lo < hi) {
        int64_t mid = (lo + hi) >> 1;
        if (sorted_okeys_ptr[mid] < ckey) lo = mid + 1;
        else hi = mid;
    }
    bool has_order = (lo < n_okeys) && (sorted_okeys_ptr[lo] == ckey);
    if (has_order) return;

    // Write to output using atomic slot allocation
    int slot = atomicAdd(out_count, 1);
    out_cntry[slot] = cntrycode_ptr[idx];
    out_bal[slot] = bal;
}

// -----------------------------------------------------------------------
// Kernel 3: Group-by cntrycode (small fixed groups, max 100 codes 0-99)
// Accumulate numcust and totacctbal per code using atomics.
// -----------------------------------------------------------------------
#define MAX_CODES 100

__global__ void q22_groupby_kernel(
    const int32_t* __restrict__ cntry_ptr,
    const double*  __restrict__ bal_ptr,
    int64_t n,
    int64_t* __restrict__ out_numcust,   // [MAX_CODES]
    double*  __restrict__ out_totbal     // [MAX_CODES]
) {
    __shared__ int64_t sh_num[MAX_CODES];
    __shared__ double  sh_bal[MAX_CODES];

    // Initialize shared memory
    for (int i = threadIdx.x; i < MAX_CODES; i += blockDim.x) {
        sh_num[i] = 0;
        sh_bal[i] = 0.0;
    }
    __syncthreads();

    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        int code = cntry_ptr[idx];
        if (code >= 0 && code < MAX_CODES) {
            atomicAdd((unsigned long long*)&sh_num[code], 1ULL);
            atomicAdd(&sh_bal[code], bal_ptr[idx]);
        }
    }
    __syncthreads();

    // Merge shared memory to global
    for (int i = threadIdx.x; i < MAX_CODES; i += blockDim.x) {
        if (sh_num[i] > 0) {
            atomicAdd((unsigned long long*)&out_numcust[i], (unsigned long long)sh_num[i]);
            atomicAdd(&out_totbal[i], sh_bal[i]);
        }
    }
}

// -----------------------------------------------------------------------
// C++ Launcher
// -----------------------------------------------------------------------
std::vector<torch::Tensor> q22_launcher(
    torch::Tensor c_custkey,      // int64
    torch::Tensor c_acctbal,      // float64
    torch::Tensor cntrycode,      // int32
    torch::Tensor in_cntrycode_mask, // bool
    torch::Tensor o_custkey_unique   // int64
) {
    TORCH_CHECK(c_custkey.is_cuda(), "c_custkey must be on CUDA");
    TORCH_CHECK(c_acctbal.scalar_type() == torch::kFloat64, "c_acctbal must be float64");
    TORCH_CHECK(cntrycode.scalar_type() == torch::kInt32, "cntrycode must be int32");
    TORCH_CHECK(c_custkey.scalar_type() == torch::kInt64, "c_custkey must be int64");

    c_custkey = c_custkey.contiguous();
    c_acctbal = c_acctbal.contiguous();
    cntrycode = cntrycode.contiguous();
    in_cntrycode_mask = in_cntrycode_mask.contiguous();
    o_custkey_unique = o_custkey_unique.contiguous();

    int64_t n = c_custkey.numel();
    int64_t n_okeys = o_custkey_unique.numel();

    // Sort o_custkey for binary search
    auto sorted_okeys = std::get<0>(torch::sort(o_custkey_unique));

    // --- Step 1: compute avg ---
    auto avg_out_sum   = torch::zeros({1}, torch::TensorOptions().dtype(torch::kFloat64).device(c_acctbal.device()));
    auto avg_out_count = torch::zeros({1}, torch::TensorOptions().dtype(torch::kInt64).device(c_acctbal.device()));

    int blocks1 = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    q22_avg_kernel<<<blocks1, BLOCK_SIZE>>>(
        c_acctbal.data_ptr<double>(),
        in_cntrycode_mask.data_ptr<bool>(),
        avg_out_sum.data_ptr<double>(),
        avg_out_count.data_ptr<int64_t>(),
        n
    );

    // Copy avg to host to compute the scalar
    double sum_val   = avg_out_sum.item<double>();
    int64_t cnt_val  = avg_out_count.item<int64_t>();
    double avg_val   = (cnt_val > 0) ? (sum_val / (double)cnt_val) : 0.0;

    // --- Step 2: filter with NOT EXISTS + avg threshold ---
    // Allocate output arrays (worst case all n rows pass)
    auto out_cntry  = torch::empty({n}, torch::TensorOptions().dtype(torch::kInt32).device(c_acctbal.device()));
    auto out_bal    = torch::empty({n}, torch::TensorOptions().dtype(torch::kFloat64).device(c_acctbal.device()));
    auto out_count  = torch::zeros({1}, torch::TensorOptions().dtype(torch::kInt32).device(c_acctbal.device()));

    q22_filter_kernel<<<blocks1, BLOCK_SIZE>>>(
        c_custkey.data_ptr<int64_t>(),
        c_acctbal.data_ptr<double>(),
        cntrycode.data_ptr<int32_t>(),
        in_cntrycode_mask.data_ptr<bool>(),
        sorted_okeys.data_ptr<int64_t>(),
        n_okeys,
        avg_val,
        n,
        out_cntry.data_ptr<int32_t>(),
        out_bal.data_ptr<double>(),
        out_count.data_ptr<int32_t>()
    );

    int32_t n_filtered = out_count.item<int32_t>();

    if (n_filtered == 0) {
        // Return empty tensors
        auto empty_codes   = torch::empty({0}, torch::TensorOptions().dtype(torch::kInt32).device(c_acctbal.device()));
        auto empty_numcust = torch::empty({0}, torch::TensorOptions().dtype(torch::kInt64).device(c_acctbal.device()));
        auto empty_bal     = torch::empty({0}, torch::TensorOptions().dtype(torch::kFloat64).device(c_acctbal.device()));
        return {empty_codes, empty_numcust, empty_bal};
    }

    auto f_cntry = out_cntry.slice(0, 0, n_filtered);
    auto f_bal   = out_bal.slice(0, 0, n_filtered);

    // --- Step 3: group-by cntrycode ---
    auto g_numcust = torch::zeros({MAX_CODES}, torch::TensorOptions().dtype(torch::kInt64).device(c_acctbal.device()));
    auto g_totbal  = torch::zeros({MAX_CODES}, torch::TensorOptions().dtype(torch::kFloat64).device(c_acctbal.device()));

    int blocks3 = (int)((n_filtered + BLOCK_SIZE - 1) / BLOCK_SIZE);
    q22_groupby_kernel<<<blocks3, BLOCK_SIZE>>>(
        f_cntry.data_ptr<int32_t>(),
        f_bal.data_ptr<double>(),
        (int64_t)n_filtered,
        g_numcust.data_ptr<int64_t>(),
        g_totbal.data_ptr<double>()
    );

    // Extract non-zero groups on CPU (MAX_CODES=100 is tiny)
    auto h_numcust = g_numcust.cpu();
    auto h_totbal  = g_totbal.cpu();

    // Collect active codes, already implicitly sorted since we iterate 0..99
    std::vector<int32_t> codes_vec;
    std::vector<int64_t> num_vec;
    std::vector<double>  bal_vec;

    auto num_acc = h_numcust.accessor<int64_t, 1>();
    auto bal_acc = h_totbal.accessor<double, 1>();
    for (int i = 0; i < MAX_CODES; i++) {
        if (num_acc[i] > 0) {
            codes_vec.push_back((int32_t)i);
            num_vec.push_back(num_acc[i]);
            bal_vec.push_back(bal_acc[i]);
        }
    }

    int64_t ng = (int64_t)codes_vec.size();
    auto out_codes_t   = torch::from_blob(codes_vec.data(), {ng}, torch::TensorOptions().dtype(torch::kInt32)).clone().to(c_acctbal.device());
    auto out_numcust_t = torch::from_blob(num_vec.data(),   {ng}, torch::TensorOptions().dtype(torch::kInt64)).clone().to(c_acctbal.device());
    auto out_totbal_t  = torch::from_blob(bal_vec.data(),   {ng}, torch::TensorOptions().dtype(torch::kFloat64)).clone().to(c_acctbal.device());

    return {out_codes_t, out_numcust_t, out_totbal_t};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q22_launcher", &q22_launcher,
          "TPC-H Q22 fused CUDA kernel: avg + filter(NOT EXISTS) + group-by");
}
'''


def _load_cuda() -> object:
    """Compile the CUDA extension once at import time."""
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
        verbose=False,
    )


_EXT = _load_cuda()


def _query_core(
    c_custkey: torch.Tensor,
    c_acctbal: torch.Tensor,
    cntrycode: torch.Tensor,           # int32, derived from first 2 chars of c_phone
    in_cntrycode_mask: torch.Tensor,   # bool, whether cntrycode is in the target set
    o_custkey_unique: torch.Tensor,    # int64, unique custkeys from orders
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Fused CUDA hot path for TPC-H Q22.

    Runs entirely on GPU:
      - Kernel 1: one fused pass to compute avg(acctbal) for in-set customers with bal>0
                  (block shared-memory reduction, one atomicAdd per block → memory-bound win)
      - Kernel 2: one fused pass: filter in_mask & bal>avg & NOT EXISTS (binary search in
                  sorted o_custkey) → stream-compact surviving rows via atomic slot counter
      - Kernel 3: group-by cntrycode over compacted rows with shared-memory per-code
                  accumulators, then one atomicAdd per block per code to global buffers

    Why faster than reference:
      - Fewer HBM passes: avg + filter each do one scan instead of many eager tensor ops
      - NOT EXISTS via in-kernel binary search instead of separate searchsorted + fancy indexing
      - Group-by in shared memory (only 100 possible codes) avoids torch.unique + scatter_add
      - Avoids multiple intermediate boolean and float tensors
    """
    results = _EXT.q22_launcher(
        c_custkey.contiguous(),
        c_acctbal.contiguous(),
        cntrycode.contiguous(),
        in_cntrycode_mask.contiguous(),
        o_custkey_unique.contiguous(),
    )
    unique_codes: torch.Tensor = results[0]   # int32, sorted ascending
    numcust: torch.Tensor = results[1]         # int64
    totacctbal: torch.Tensor = results[2]      # float64
    return unique_codes, numcust, totacctbal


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
    Params: cntrycodes (tuple[str,...]): target 2-digit country codes.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    # Derive cntrycode: first 2 chars of c_phone, convert to int (codes are numeric strings)
    cntry_series = df_customer["c_phone"].str.slice(0, 2).astype("int32")

    # Build in-set mask on GPU
    codes_int = [int(c) for c in cntrycodes]
    in_mask_series = cntry_series.isin(codes_int)

    # Unique o_custkey from orders (for NOT EXISTS)
    o_custkey_unique_series = df_orders["o_custkey"].unique()

    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    c_acctbal_t = torch.as_tensor(df_customer["c_acctbal"].to_cupy(), dtype=torch.float64)
    cntrycode_t = torch.as_tensor(cntry_series.to_cupy(), dtype=torch.int32)
    in_mask_t = torch.as_tensor(in_mask_series.to_cupy(), dtype=torch.bool)
    o_custkey_t = torch.as_tensor(o_custkey_unique_series.to_cupy(), dtype=torch.int64)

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
