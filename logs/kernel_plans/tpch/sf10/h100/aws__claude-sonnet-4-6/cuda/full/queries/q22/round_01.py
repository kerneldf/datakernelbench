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

// -----------------------------------------------------------------------
// Kernel 1: compute avg(c_acctbal) where in_mask & acctbal > 0
//   Outputs: partial sums and partial counts into arrays of size gridDim.x
// -----------------------------------------------------------------------
__global__ void q22_avg_kernel(
    const double* __restrict__ acctbal,
    const bool*   __restrict__ in_mask,
    double* __restrict__ partial_sum,
    int64_t* __restrict__ partial_cnt,
    int64_t n
) {
    __shared__ double shm_sum[BLOCK_SIZE];
    __shared__ int64_t shm_cnt[BLOCK_SIZE];

    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    double my_sum = 0.0;
    int64_t my_cnt = 0;

    if (idx < n) {
        double bal = acctbal[idx];
        bool   inc = in_mask[idx] & (bal > 0.0);
        if (inc) {
            my_sum = bal;
            my_cnt = 1;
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
// Kernel 2: final filter + per-group (7 possible codes) aggregation
//   Groups: g = cntrycode_index (0..6) based on lookup table passed in
//   Outputs: numcust[7], totacctbal[7]
// -----------------------------------------------------------------------
__global__ void q22_agg_kernel(
    const int64_t* __restrict__ custkey,
    const double*  __restrict__ acctbal,
    const int32_t* __restrict__ cntrycode,   // 2-digit code as int
    const bool*    __restrict__ in_mask,
    const int64_t* __restrict__ sorted_okeys,  // sorted unique o_custkey
    int64_t n_orders,
    double avg_val,
    const int32_t* __restrict__ code_to_group, // size = max_code+1, -1 if not in set
    int32_t max_code,
    int64_t* __restrict__ out_numcust,      // size 7
    double*  __restrict__ out_totacctbal,   // size 7
    int64_t n
) {
    __shared__ int64_t shm_numcust[7];
    __shared__ double  shm_totacctbal[7];

    // Init shared memory
    if (threadIdx.x < 7) {
        shm_numcust[threadIdx.x] = 0;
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
                if (grp >= 0) {
                    atomicAdd(&shm_numcust[grp], (int64_t)1);
                    atomicAdd(&shm_totacctbal[grp], bal);
                }
            }
        }
    }
    __syncthreads();

    // Thread 0 flushes shared -> global
    if (threadIdx.x == 0) {
        for (int g = 0; g < 7; g++) {
            if (shm_numcust[g] > 0)
                atomicAdd(&out_numcust[g], shm_numcust[g]);
            if (shm_totacctbal[g] != 0.0)
                atomicAdd(&out_totacctbal[g], shm_totacctbal[g]);
        }
    }
}

// -----------------------------------------------------------------------
// C++ Launchers
// -----------------------------------------------------------------------

// Returns avg as double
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
    auto opts_i = torch::TensorOptions().dtype(torch::kInt64).device(acctbal.device());

    auto partial_sum = torch::zeros({blocks}, opts_d);
    auto partial_cnt = torch::zeros({blocks}, opts_i);

    q22_avg_kernel<<<blocks, BLOCK_SIZE>>>(
        acctbal.data_ptr<double>(),
        in_mask.data_ptr<bool>(),
        partial_sum.data_ptr<double>(),
        partial_cnt.data_ptr<int64_t>(),
        n
    );

    double total_sum = partial_sum.sum().item<double>();
    int64_t total_cnt = partial_cnt.sum().item<int64_t>();

    if (total_cnt == 0) return 0.0;
    return total_sum / (double)total_cnt;
}

// Returns [numcust(7), totacctbal(7)]
std::vector<torch::Tensor> q22_aggregate(
    torch::Tensor custkey,
    torch::Tensor acctbal,
    torch::Tensor cntrycode,
    torch::Tensor in_mask,
    torch::Tensor sorted_okeys,
    double avg_val,
    torch::Tensor code_to_group,
    int32_t max_code
) {
    TORCH_CHECK(custkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(acctbal.scalar_type() == torch::kFloat64);
    TORCH_CHECK(cntrycode.scalar_type() == torch::kInt32);
    TORCH_CHECK(in_mask.scalar_type() == torch::kBool);
    TORCH_CHECK(sorted_okeys.scalar_type() == torch::kInt64);
    TORCH_CHECK(code_to_group.scalar_type() == torch::kInt32);

    custkey     = custkey.contiguous();
    acctbal     = acctbal.contiguous();
    cntrycode   = cntrycode.contiguous();
    in_mask     = in_mask.contiguous();
    sorted_okeys= sorted_okeys.contiguous();
    code_to_group = code_to_group.contiguous();

    int64_t n = custkey.numel();
    int64_t n_orders = sorted_okeys.numel();
    int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);

    auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(custkey.device());
    auto opts_f64 = torch::TensorOptions().dtype(torch::kFloat64).device(custkey.device());

    auto out_numcust   = torch::zeros({7}, opts_i64);
    auto out_totacctbal= torch::zeros({7}, opts_f64);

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
        out_numcust.data_ptr<int64_t>(),
        out_totacctbal.data_ptr<double>(),
        n
    );

    return {out_numcust, out_totacctbal};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q22_compute_avg",  &q22_compute_avg,  "TPC-H Q22: compute avg acctbal");
    m.def("q22_aggregate",    &q22_aggregate,    "TPC-H Q22: final filter+agg");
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
          - Extracts cntrycode (first 2 chars of c_phone → int32) and in-set mask.
          - Fetches unique o_custkey from orders and sorts on GPU via PyTorch.

        CUDA hot path (two fused kernels):
          1. q22_avg_kernel: one pass over customer to compute avg(c_acctbal)
             for customers in the target country-code set with acctbal > 0.
             Block-level shared-memory reduction → single atomicAdd per block
             (memory-bound, minimizes HBM passes).
          2. q22_agg_kernel: one pass to apply the full outer filter
             (in_mask & acctbal > avg & NOT EXISTS), binary-search per row in
             sorted_okeys to check order existence, then accumulate per-group
             counts/sums into shared memory atomics → one atomicAdd per block.

        Both kernels are memory-bound; fusion into single passes avoids multiple
        scans of the large customer table.

    Params:
        tables: dict containing 'customer' and 'orders' cuDF DataFrames.
        cntrycodes: tuple of 2-digit country code strings to include.
    """
    df_customer = tables["customer"]
    df_orders   = tables["orders"]

    # --- cuDF prep ---
    cntry_series = df_customer["c_phone"].str.slice(0, 2).astype("int32")
    codes_int    = sorted([int(c) for c in cntrycodes])
    in_mask_series = cntry_series.isin(codes_int)

    # Sorted unique o_custkey (sort on GPU via torch.sort)
    o_custkey_unique_series = df_orders["o_custkey"].unique()

    # --- Tensors ---
    device = torch.device("cuda")
    c_custkey_t  = torch.as_tensor(df_customer["c_custkey"].to_cupy(),  dtype=torch.int64)
    c_acctbal_t  = torch.as_tensor(df_customer["c_acctbal"].to_cupy(),  dtype=torch.float64)
    cntrycode_t  = torch.as_tensor(cntry_series.to_cupy(),              dtype=torch.int32)
    in_mask_t    = torch.as_tensor(in_mask_series.to_cupy(),            dtype=torch.bool)
    o_custkey_t  = torch.as_tensor(o_custkey_unique_series.to_cupy(),   dtype=torch.int64)

    sorted_okeys, _ = torch.sort(o_custkey_t)

    # Build code_to_group lookup on GPU (maps int code → group index 0..6, -1 if absent)
    # Sorted codes_int so that the output order is by cntrycode ascending
    sorted_codes = sorted(codes_int)
    max_code     = max(sorted_codes)
    code_to_group_cpu = torch.full((max_code + 1,), -1, dtype=torch.int32)
    for grp_idx, code in enumerate(sorted_codes):
        code_to_group_cpu[code] = grp_idx
    code_to_group_t = code_to_group_cpu.to(device)

    # --- Kernel 1: avg ---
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
    )
    out_numcust_t    = results[0]  # int64[7]
    out_totacctbal_t = results[1]  # float64[7]

    # Filter out groups with zero customers (shouldn't happen for valid data, but be safe)
    mask_nonzero = out_numcust_t > 0

    # Build cntrycode strings (zero-padded) for the 7 sorted groups
    codes_series = cudf.Series(sorted_codes, dtype="int32")
    codes_str    = codes_series.astype("str").str.zfill(2)

    numcust_series    = cudf.Series(out_numcust_t.cpu().numpy())
    totacctbal_series = cudf.Series(out_totacctbal_t.cpu().numpy())

    result_df = cudf.DataFrame({
        "cntrycode":  codes_str,
        "numcust":    numcust_series,
        "totacctbal": totacctbal_series,
    })

    # Filter rows where numcust > 0
    result_df = result_df[result_df["numcust"] > 0].reset_index(drop=True)

    return result_df
