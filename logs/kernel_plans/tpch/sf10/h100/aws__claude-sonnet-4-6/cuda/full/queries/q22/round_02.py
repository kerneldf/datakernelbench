import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load
from typing import Tuple

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cstdint>

#define BLOCK_SIZE 1024

// atomicAdd for unsigned long long (used as int64 counter via reinterpret)
// CUDA natively supports atomicAdd for unsigned long long but not signed int64.
// We use unsigned long long for counters and reinterpret.

// -----------------------------------------------------------------------
// Kernel 1: compute avg(c_acctbal) where in_mask & acctbal > 0
//   Outputs: partial sums and partial counts into arrays of size gridDim.x
// -----------------------------------------------------------------------
__global__ void q22_avg_kernel(
    const double* __restrict__ acctbal,
    const bool*   __restrict__ in_mask,
    double* __restrict__ partial_sum,
    unsigned long long* __restrict__ partial_cnt,
    int64_t n
) {
    __shared__ double shm_sum[BLOCK_SIZE];
    __shared__ unsigned long long shm_cnt[BLOCK_SIZE];

    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    double my_sum = 0.0;
    unsigned long long my_cnt = 0ULL;

    if (idx < n) {
        double bal = acctbal[idx];
        bool inc = in_mask[idx] & (bal > 0.0);
        if (inc) {
            my_sum = bal;
            my_cnt = 1ULL;
        }
    }

    shm_sum[threadIdx.x] = my_sum;
    shm_cnt[threadIdx.x] = my_cnt;
    __syncthreads();

    for (int s = BLOCK_SIZE / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shm_sum[threadIdx.x] += shm_sum[threadIdx.x + s];
            shm_cnt[threadIdx.x] += shm_cnt[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        partial_sum[blockIdx.x] = shm_sum[0];
        partial_cnt[blockIdx.x] = shm_cnt[0];
    }
}

// -----------------------------------------------------------------------
// Kernel 2: final filter + per-group (up to 7 possible codes) aggregation
//   Groups: g = cntrycode_index (0..6) based on lookup table passed in
//   Outputs: numcust[7], totacctbal[7]
//   Uses unsigned long long for counters (atomicAdd supported),
//   and double atomicAdd for totacctbal (supported on sm_60+).
// -----------------------------------------------------------------------
__global__ void q22_agg_kernel(
    const int64_t* __restrict__ custkey,
    const double*  __restrict__ acctbal,
    const int32_t* __restrict__ cntrycode,
    const bool*    __restrict__ in_mask,
    const int64_t* __restrict__ sorted_okeys,
    int64_t n_orders,
    double avg_val,
    const int32_t* __restrict__ code_to_group,
    int32_t max_code,
    unsigned long long* __restrict__ out_numcust,
    double*             __restrict__ out_totacctbal,
    int64_t n
) {
    __shared__ unsigned long long shm_numcust[7];
    __shared__ double shm_totacctbal[7];

    if (threadIdx.x < 7) {
        shm_numcust[threadIdx.x] = 0ULL;
        shm_totacctbal[threadIdx.x] = 0.0;
    }
    __syncthreads();

    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        bool im = in_mask[idx];
        double bal = acctbal[idx];

        if (im && bal > avg_val) {
            int64_t ck = custkey[idx];

            // Binary search in sorted_okeys for ck
            int64_t lo = 0, hi = n_orders - 1;
            bool found = false;
            while (lo <= hi) {
                int64_t mid = (lo + hi) >> 1;
                int64_t v = sorted_okeys[mid];
                if (v == ck) { found = true; break; }
                else if (v < ck) lo = mid + 1;
                else hi = mid - 1;
            }

            if (!found) {
                int32_t code = cntrycode[idx];
                int grp = -1;
                if (code >= 0 && code <= max_code)
                    grp = code_to_group[code];
                if (grp >= 0 && grp < 7) {
                    atomicAdd(&shm_numcust[grp], 1ULL);
                    atomicAdd(&shm_totacctbal[grp], bal);
                }
            }
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        for (int g = 0; g < 7; g++) {
            if (shm_numcust[g] > 0ULL)
                atomicAdd(&out_numcust[g], shm_numcust[g]);
            if (shm_totacctbal[g] != 0.0)
                atomicAdd(&out_totacctbal[g], shm_totacctbal[g]);
        }
    }
}

// -----------------------------------------------------------------------
// C++ Launchers
// -----------------------------------------------------------------------

double q22_compute_avg(
    torch::Tensor acctbal,
    torch::Tensor in_mask
) {
    TORCH_CHECK(acctbal.scalar_type() == torch::kFloat64, "acctbal must be float64");
    TORCH_CHECK(in_mask.scalar_type() == torch::kBool, "in_mask must be bool");
    acctbal = acctbal.contiguous();
    in_mask = in_mask.contiguous();

    int64_t n = acctbal.numel();
    int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);

    auto opts_d = acctbal.options();
    // Use uint64 tensor for counts
    auto opts_ull = torch::TensorOptions().dtype(torch::kInt64).device(acctbal.device());

    auto partial_sum = torch::zeros({blocks}, opts_d);
    // Allocate as int64 but interpret as unsigned long long (same size)
    auto partial_cnt = torch::zeros({blocks}, torch::TensorOptions().dtype(torch::kInt64).device(acctbal.device()));

    q22_avg_kernel<<<blocks, BLOCK_SIZE>>>(
        acctbal.data_ptr<double>(),
        in_mask.data_ptr<bool>(),
        partial_sum.data_ptr<double>(),
        reinterpret_cast<unsigned long long*>(partial_cnt.data_ptr<int64_t>()),
        n
    );

    double total_sum = partial_sum.sum().item<double>();
    int64_t total_cnt = partial_cnt.sum().item<int64_t>();

    if (total_cnt == 0) return 0.0;
    return total_sum / (double)total_cnt;
}

std::vector<torch::Tensor> q22_aggregate(
    torch::Tensor custkey,
    torch::Tensor acctbal,
    torch::Tensor cntrycode,
    torch::Tensor in_mask,
    torch::Tensor sorted_okeys,
    double avg_val,
    torch::Tensor code_to_group,
    int32_t max_code,
    int32_t n_groups
) {
    TORCH_CHECK(custkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(acctbal.scalar_type() == torch::kFloat64);
    TORCH_CHECK(cntrycode.scalar_type() == torch::kInt32);
    TORCH_CHECK(in_mask.scalar_type() == torch::kBool);
    TORCH_CHECK(sorted_okeys.scalar_type() == torch::kInt64);
    TORCH_CHECK(code_to_group.scalar_type() == torch::kInt32);

    custkey      = custkey.contiguous();
    acctbal      = acctbal.contiguous();
    cntrycode    = cntrycode.contiguous();
    in_mask      = in_mask.contiguous();
    sorted_okeys = sorted_okeys.contiguous();
    code_to_group = code_to_group.contiguous();

    int64_t n = custkey.numel();
    int64_t n_orders = sorted_okeys.numel();
    int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);

    // Use int64 storage for numcust (reinterpret as unsigned long long in kernel)
    auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(custkey.device());
    auto opts_f64 = torch::TensorOptions().dtype(torch::kFloat64).device(custkey.device());

    auto out_numcust    = torch::zeros({7}, opts_i64);
    auto out_totacctbal = torch::zeros({7}, opts_f64);

    q22_agg_kernel<<<blocks, BLOCK_SIZE>>>(
        custkey.data_ptr<int64_t>(),
        acctbal.data_ptr<double>(),
        cntrycode.data_ptr<int32_t>(),
        in_mask.data_ptr<bool>(),
        sorted_okeys.data_ptr<int64_t>(),
        n_orders,
        avg_val,
        code_to_group.data_ptr<int32_t>(),
        max_code,
        reinterpret_cast<unsigned long long*>(out_numcust.data_ptr<int64_t>()),
        out_totacctbal.data_ptr<double>(),
        n
    );

    return {out_numcust, out_totacctbal};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q22_compute_avg", &q22_compute_avg, "TPC-H Q22: compute avg acctbal (CUDA)");
    m.def("q22_aggregate",   &q22_aggregate,   "TPC-H Q22: final filter+agg (CUDA)");
}
'''


def _load_cuda_ext():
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


_EXT = _load_cuda_ext()


def run_query(
    tables: dict[str, cudf.DataFrame],
    cntrycodes: tuple[str, ...] = ('13', '31', '23', '29', '30', '18', '17'),
) -> cudf.DataFrame:
    """
    SQL:
        SELECT cntrycode, count(*) AS numcust, sum(c_acctbal) AS totacctbal
        FROM (
            SELECT substring(c_phone FROM 1 FOR 2) AS cntrycode, c_acctbal
            FROM customer
            WHERE substring(c_phone FROM 1 FOR 2) IN ('13','31','23','29','30','18','17')
              AND c_acctbal > (
                  SELECT avg(c_acctbal) FROM customer
                  WHERE c_acctbal > 0.00
                    AND substring(c_phone FROM 1 FOR 2) IN ('13','31','23','29','30','18','17'))
              AND NOT EXISTS (SELECT * FROM orders WHERE o_custkey = c_custkey)
        ) AS custsale
        GROUP BY cntrycode
        ORDER BY cntrycode;

    Description:
        TPC-H Q22 - Global sales opportunity query.

        cuDF layer:
          - Extracts cntrycode (first 2 chars of c_phone → int32) and builds in-set mask.
          - Fetches unique o_custkey from orders; sort happens on GPU via torch.sort.

        CUDA hot path (two fused kernels, both memory-bound):
          1. q22_avg_kernel: single pass over customer to compute avg(c_acctbal)
             for in-set customers with acctbal > 0. Block shared-memory reduction
             then one atomicAdd per block — minimizes HBM passes.
          2. q22_agg_kernel: single pass applying full outer filter
             (in_mask & acctbal > avg & NOT EXISTS via binary search in sorted
             o_custkey), accumulating per-group counts/sums in shared memory
             atomics (ull for counts, double for sums), then one global atomicAdd
             per block per group.

        Using unsigned long long for counts avoids the missing int64 atomicAdd
        overload in CUDA. Double atomicAdd is supported on sm_60+.

    Params:
        tables: dict containing 'customer' and 'orders' cuDF DataFrames.
        cntrycodes: tuple of 2-digit country code strings to include.
    """
    df_customer = tables["customer"]
    df_orders   = tables["orders"]

    # cuDF: extract 2-char country code as int32
    cntry_series   = df_customer["c_phone"].str.slice(0, 2).astype("int32")
    codes_int      = sorted([int(c) for c in cntrycodes])
    in_mask_series = cntry_series.isin(codes_int)

    # Unique o_custkey from orders
    o_custkey_unique_series = df_orders["o_custkey"].unique()

    # --- Transfer to GPU tensors ---
    device = torch.device("cuda")
    c_custkey_t  = torch.as_tensor(df_customer["c_custkey"].to_cupy(),  dtype=torch.int64)
    c_acctbal_t  = torch.as_tensor(df_customer["c_acctbal"].to_cupy(),  dtype=torch.float64)
    cntrycode_t  = torch.as_tensor(cntry_series.to_cupy(),              dtype=torch.int32)
    in_mask_t    = torch.as_tensor(in_mask_series.to_cupy(),            dtype=torch.bool)
    o_custkey_t  = torch.as_tensor(o_custkey_unique_series.to_cupy(),   dtype=torch.int64)

    # Sort o_custkey for binary search in kernel
    sorted_okeys, _ = torch.sort(o_custkey_t)

    # Build code_to_group lookup tensor: maps int code → group index (0..6), -1 if absent
    # sorted_codes gives ascending order → output sorted by cntrycode
    max_code = max(codes_int)
    code_to_group_cpu = torch.full((max_code + 1,), -1, dtype=torch.int32)
    for grp_idx, code in enumerate(codes_int):
        code_to_group_cpu[code] = grp_idx
    code_to_group_t = code_to_group_cpu.to(device)

    n_groups = len(codes_int)

    # --- Kernel 1: compute average ---
    avg_val: float = _EXT.q22_compute_avg(c_acctbal_t, in_mask_t)

    # --- Kernel 2: aggregate ---
    results = _EXT.q22_aggregate(
        c_custkey_t,
        c_acctbal_t,
        cntrycode_t,
        in_mask_t,
        sorted_okeys,
        avg_val,
        code_to_group_t,
        int(max_code),
        n_groups,
    )
    out_numcust_t    = results[0]  # int64[7]
    out_totacctbal_t = results[1]  # float64[7]

    # Build output: one row per group in sorted code order
    codes_str_list  = [str(c).zfill(2) for c in codes_int]
    numcust_np      = out_numcust_t.cpu().numpy()
    totacctbal_np   = out_totacctbal_t.cpu().numpy()

    result_df = cudf.DataFrame({
        "cntrycode":  cudf.Series(codes_str_list, dtype="object"),
        "numcust":    cudf.Series(numcust_np,    dtype="int64"),
        "totacctbal": cudf.Series(totacctbal_np, dtype="float64"),
    })

    # Filter rows with zero customers (groups with no qualifying customers)
    result_df = result_df[result_df["numcust"] > 0].reset_index(drop=True)

    return result_df
