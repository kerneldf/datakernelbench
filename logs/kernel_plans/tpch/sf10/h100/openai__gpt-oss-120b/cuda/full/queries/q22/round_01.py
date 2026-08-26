import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

# ----------------------------------------------------------------------
# CUDA source code – all device kernels and C++ launchers live here.
# ----------------------------------------------------------------------
_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#ifndef BLOCK_SIZE
#define BLOCK_SIZE 1024
#endif

// ------------------------------------------------------------------
// Kernel 1: compute sum and count of balances where mask && bal>0.
// ------------------------------------------------------------------
__global__ void avg_kernel(
    const double* __restrict__ bal,
    const bool*   __restrict__ mask,
    double*       __restrict__ sum_out,
    unsigned long long* __restrict__ cnt_out,
    int64_t N)
{
    __shared__ double s_sum[BLOCK_SIZE];
    __shared__ unsigned long long s_cnt[BLOCK_SIZE];

    int tid = threadIdx.x;
    int64_t idx = blockIdx.x * blockDim.x + tid;

    double my_sum = 0.0;
    unsigned long long my_cnt = 0ULL;

    if (idx < N) {
        bool keep = mask[idx] && bal[idx] > 0.0;
        if (keep) {
            my_sum = bal[idx];
            my_cnt = 1ULL;
        }
    }
    s_sum[tid] = my_sum;
    s_cnt[tid] = my_cnt;
    __syncthreads();

    // reduction in shared memory
    for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_sum[tid] += s_sum[tid + stride];
            s_cnt[tid] += s_cnt[tid + stride];
        }
        __syncthreads();
    }

    // write block results atomically
    if (tid == 0) {
        atomicAdd(sum_out, s_sum[0]);
        atomicAdd(cnt_out, s_cnt[0]);
    }
}

// ------------------------------------------------------------------
// Kernel 2: group‑by cntrycode after applying all predicates.
// ------------------------------------------------------------------
__global__ void group_kernel(
    const int64_t* __restrict__ custkey,
    const double* __restrict__ bal,
    const int32_t* __restrict__ cntrycode,
    const bool*   __restrict__ in_mask,
    double avg_val,
    const int64_t* __restrict__ sorted_orders,
    int64_t orders_n,
    const int32_t* __restrict__ target_codes,
    int32_t n_codes,
    int64_t* __restrict__ grp_counts,
    double*  __restrict__ grp_sums,
    int64_t N)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    if (!in_mask[idx]) return;

    double bal_v = bal[idx];
    if (bal_v <= avg_val) return;

    // --------------------------------------------------------------
    // Binary search in sorted_orders to test NOT EXISTS.
    // --------------------------------------------------------------
    int64_t key = custkey[idx];
    int64_t lo = 0, hi = orders_n;
    while (lo < hi) {
        int64_t mid = (lo + hi) >> 1;
        int64_t mid_val = sorted_orders[mid];
        if (mid_val < key) lo = mid + 1;
        else hi = mid;
    }
    if (lo < orders_n && sorted_orders[lo] == key) return; // has order → discard

    // --------------------------------------------------------------
    // Find group index (linear scan, 7 elements max).
    // --------------------------------------------------------------
    int32_t code = cntrycode[idx];
    int32_t gidx = -1;
    for (int i = 0; i < n_codes; ++i) {
        if (target_codes[i] == code) {
            gidx = i;
            break;
        }
    }
    if (gidx < 0) return; // not a target code (shouldn't happen)

    atomicAdd(&grp_counts[gidx], 1LL);
    atomicAdd(&grp_sums[gidx], bal_v);
}

// ------------------------------------------------------------------
// Launcher for avg computation – returns the average as double.
// ------------------------------------------------------------------
double compute_avg(torch::Tensor bal, torch::Tensor mask) {
    TORCH_CHECK(bal.is_cuda() && mask.is_cuda(),
                "inputs must be CUDA tensors");
    TORCH_CHECK(bal.scalar_type() == torch::kFloat64,
                "balance column must be float64");
    TORCH_CHECK(mask.scalar_type() == torch::kBool,
                "mask must be bool");

    auto sum = torch::zeros({1}, bal.options()); // double
    auto cnt = torch::zeros({1}, torch::dtype(torch::kUInt64).device(bal.device()));

    int64_t N = bal.numel();
    int blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;

    avg_kernel<<<blocks, BLOCK_SIZE>>>(
        bal.data_ptr<double>(),
        mask.data_ptr<bool>(),
        sum.data_ptr<double>(),
        reinterpret_cast<unsigned long long*>(cnt.data_ptr<uint64_t>()),
        N);
    cudaDeviceSynchronize();

    double sum_h = sum.item<double>();
    uint64_t cnt_h = cnt.item<uint64_t>();
    return cnt_h == 0 ? 0.0 : sum_h / static_cast<double>(cnt_h);
}

// ------------------------------------------------------------------
// Launcher for grouped aggregation.
// Returns a list [counts_tensor, sums_tensor].
// ------------------------------------------------------------------
std::vector<torch::Tensor> group_by_cntry(
    torch::Tensor custkey,
    torch::Tensor bal,
    torch::Tensor cntrycode,
    torch::Tensor in_mask,
    double avg_val,
    torch::Tensor sorted_orders,
    torch::Tensor target_codes)
{
    TORCH_CHECK(custkey.is_cuda() && bal.is_cuda() && cntrycode.is_cuda() &&
                in_mask.is_cuda() && sorted_orders.is_cuda() && target_codes.is_cuda(),
                "all inputs must be CUDA tensors");
    TORCH_CHECK(bal.scalar_type() == torch::kFloat64,
                "balance column must be float64");
    TORCH_CHECK(cntrycode.scalar_type() == torch::kInt32,
                "cntrycode must be int32");
    TORCH_CHECK(custkey.scalar_type() == torch::kInt64,
                "custkey must be int64");
    TORCH_CHECK(in_mask.scalar_type() == torch::kBool,
                "mask must be bool");

    int32_t n_codes = target_codes.numel();
    auto counts = torch::zeros({n_codes},
                               torch::dtype(torch::kInt64).device(bal.device()));
    auto sums   = torch::zeros({n_codes}, bal.options()); // float64

    int64_t N = custkey.numel();
    int blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;

    group_kernel<<<blocks, BLOCK_SIZE>>>(
        custkey.data_ptr<int64_t>(),
        bal.data_ptr<double>(),
        cntrycode.data_ptr<int32_t>(),
        in_mask.data_ptr<bool>(),
        avg_val,
        sorted_orders.data_ptr<int64_t>(),
        sorted_orders.numel(),
        target_codes.data_ptr<int32_t>(),
        n_codes,
        counts.data_ptr<int64_t>(),
        sums.data_ptr<double>(),
        N);
    cudaDeviceSynchronize();

    return {counts, sums};
}

// ------------------------------------------------------------------
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("compute_avg", &compute_avg,
          "Compute average balance for rows where mask && balance>0");
    m.def("group_by_cntry", &group_by_cntry,
          "Group‑by cntrycode after applying avg and NOT‑EXISTS filters");
}
'''

# ----------------------------------------------------------------------
# Helper: compile the above CUDA source once at import time.
# ----------------------------------------------------------------------
def _load_cuda():
    """Compile the CUDA kernels and return the loaded extension module."""
    tmpdir = tempfile.mkdtemp(prefix="q22_cuda_")
    cu_path = os.path.join(tmpdir, "kernels.cu")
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

# Load (or rebuild) the extension.
_EXT = _load_cuda()

# ----------------------------------------------------------------------
# Core GPU‑accelerated query implementation.
# ----------------------------------------------------------------------
def _query_core(
    c_custkey: torch.Tensor,
    c_acctbal: torch.Tensor,
    cntrycode: torch.Tensor,
    in_mask: torch.Tensor,
    o_custkey_unique: torch.Tensor,
    target_codes: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    GPU‑fused implementation of TPC‑H Q22 core logic.

    Steps performed on the GPU:
      1. Compute average account balance for customers with
         `c_acctbal > 0` and `cntrycode` in the target set.
      2. For each customer, apply the three predicates:
         * `cntrycode` in set (already encoded in ``in_mask``)
         * `c_acctbal > avg_balance`
         * NOT EXISTS a matching order (binary‑search in sorted
           ``o_custkey_unique``)
      3. For qualifying rows, atomically accumulate per‑country
         ``count`` and ``sum(balance)``.
    The function returns three 1‑D CUDA tensors:
        (codes, counts, sums) – already ordered by ascending country code.
    """
    # ---- 1. average balance (mask already encodes cntrycode) ----
    avg_bal = _EXT.compute_avg(c_acctbal, in_mask)

    # ---- 2. sort order custkeys (required for binary search) ----
    sorted_orders, _ = torch.sort(o_custkey_unique)

    # ---- 3. grouped aggregation ----
    grp_counts, grp_sums = _EXT.group_by_cntry(
        c_custkey,
        c_acctbal,
        cntrycode,
        in_mask,
        avg_bal,
        sorted_orders,
        target_codes,
    )
    # `grp_counts` is int64, `grp_sums` is float64, both sized = #target_codes.
    # `target_codes` is already sorted increasingly.
    return target_codes, grp_counts, grp_sums

# ----------------------------------------------------------------------
def run_query(
    tables: dict[str, cudf.DataFrame],
    cntrycodes: tuple[str, ...] = ('13', '31', '23', '29', '30', '18', '17')
) -> cudf.DataFrame:
    """
    SQL:
        SELECT cntrycode,
               count(*) AS numcust,
               sum(c_acctbal) AS totacctbal
        FROM (
            SELECT substring(c_phone FROM 1 FOR 2) AS cntrycode,
                   c_acctbal
            FROM customer
            WHERE substring(c_phone FROM 1 FOR 2) IN (...)
              AND c_acctbal > (SELECT avg(c_acctbal)
                               FROM customer
                               WHERE c_acctbal > 0.00
                                 AND substring(c_phone FROM 1 FOR 2) IN (...))
              AND NOT EXISTS (SELECT *
                               FROM orders
                               WHERE o_custkey = c_custkey)
        ) AS custsale
        GROUP BY cntrycode
        ORDER BY cntrycode;
    Description:
        The hot path (filter → NOT‑EXISTS test → group‑by) is fused into a
        single CUDA kernel.  This eliminates multiple cuDF scans and
        intermediate temporary columns, reducing memory bandwidth usage.
        The average balance is computed with a second lightweight kernel.
        Both kernels use block‑level reductions and atomic accumulators,
        achieving near‑optimal HBM throughput on an H100.
    Params:
        tables (dict[str, cudf.DataFrame]): mapping of table name to DataFrame.
        cntrycodes (tuple[str, ...]): target 2‑digit country codes (default set from TPC‑H Q22).
    Returns:
        cudf.DataFrame with columns ['cntrycode', 'numcust', 'totacctbal'].
    """
    # ------------------------------------------------------------------
    # 1. Pull required columns from cuDF tables.
    # ------------------------------------------------------------------
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    # Derive numeric country code from first two characters of phone.
    cntry_series = df_customer["c_phone"].str.slice(0, 2).astype("int32")

    # Convert the target set to integers and build a boolean mask.
    codes_int = [int(c) for c in cntrycodes]
    in_mask_series = cntry_series.isin(codes_int)

    # Transfer columns to CUDA tensors.
    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(),
                                  dtype=torch.int64, device="cuda")
    c_acctbal_t = torch.as_tensor(df_customer["c_acctbal"].to_cupy(),
                                  dtype=torch.float64, device="cuda")
    cntrycode_t = torch.as_tensor(cntry_series.to_cupy(),
                                  dtype=torch.int32, device="cuda")
    in_mask_t = torch.as_tensor(in_mask_series.to_cupy(),
                                dtype=torch.bool, device="cuda")

    # Unique order custkeys (for NOT‑EXISTS test).
    o_custkey_unique_series = df_orders["o_custkey"].unique()
    o_custkey_unique_t = torch.as_tensor(o_custkey_unique_series.to_cupy(),
                                         dtype=torch.int64, device="cuda")

    # ------------------------------------------------------------------
    # 2. Prepare sorted list of target country codes (ascending).
    # ------------------------------------------------------------------
    target_codes_sorted = sorted(codes_int)
    target_codes_t = torch.tensor(target_codes_sorted,
                                  dtype=torch.int32, device="cuda")

    # ------------------------------------------------------------------
    # 3. Execute fused GPU kernels.
    # ------------------------------------------------------------------
    codes_t, numcust_t, totacctbal_t = _query_core(
        c_custkey_t,
        c_acctbal_t,
        cntrycode_t,
        in_mask_t,
        o_custkey_unique_t,
        target_codes_t,
    )

    # ------------------------------------------------------------------
    # 4. Convert results back to cuDF.
    # ------------------------------------------------------------------
    # `codes_t` already contains the sorted numeric country codes.
    codes_cudf = cudf.Series(codes_t.cpu()).astype("int32").astype("str").str.zfill(2)

    df_out = cudf.DataFrame({
        "cntrycode": codes_cudf,
        "numcust":   cudf.Series(numcust_t.cpu()),
        "totacctbal": cudf.Series(totacctbal_t.cpu()),
    })
    return df_out
