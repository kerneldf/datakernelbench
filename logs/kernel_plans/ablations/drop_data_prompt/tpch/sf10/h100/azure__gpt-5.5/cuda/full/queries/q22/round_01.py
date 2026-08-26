import os
import tempfile
from typing import Any

import cudf
import torch
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

#define BLOCK_SIZE 1024
#define MAX_CODES 1024

__device__ __forceinline__ int find_code_idx(
    int32_t value,
    const int32_t* __restrict__ codes,
    int32_t n_codes
) {
    int32_t lo = 0;
    int32_t hi = n_codes;
    while (lo < hi) {
        int32_t mid = lo + ((hi - lo) >> 1);
        int32_t v = codes[mid];
        if (v < value) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if (lo < n_codes && codes[lo] == value) {
        return lo;
    }
    return -1;
}

__device__ __forceinline__ bool has_order_key(
    int64_t key,
    const int64_t* __restrict__ sorted_orders,
    int64_t n_orders
) {
    int64_t lo = 0;
    int64_t hi = n_orders;
    while (lo < hi) {
        int64_t mid = lo + ((hi - lo) >> 1);
        int64_t v = sorted_orders[mid];
        if (v < key) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return (lo < n_orders && sorted_orders[lo] == key);
}

__global__ void q22_avg_kernel(
    const double* __restrict__ c_acctbal,
    const int32_t* __restrict__ cntrycode,
    const int32_t* __restrict__ target_codes,
    int32_t n_codes,
    int64_t n_customer,
    double* __restrict__ sum_out,
    unsigned long long* __restrict__ count_out
) {
    __shared__ double s_sum[BLOCK_SIZE];
    __shared__ unsigned long long s_count[BLOCK_SIZE];

    int tid = threadIdx.x;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;

    double local_sum = 0.0;
    unsigned long long local_count = 0ULL;

    if (idx < n_customer) {
        double bal = c_acctbal[idx];
        int32_t cc = cntrycode[idx];
        bool keep = (bal > 0.0) && (find_code_idx(cc, target_codes, n_codes) >= 0);
        if (keep) {
            local_sum = bal;
            local_count = 1ULL;
        }
    }

    s_sum[tid] = local_sum;
    s_count[tid] = local_count;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_sum[tid] += s_sum[tid + stride];
            s_count[tid] += s_count[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(sum_out, s_sum[0]);
        atomicAdd(count_out, s_count[0]);
    }
}

__global__ void q22_group_kernel(
    const int64_t* __restrict__ c_custkey,
    const double* __restrict__ c_acctbal,
    const int32_t* __restrict__ cntrycode,
    const int64_t* __restrict__ sorted_orders,
    const int32_t* __restrict__ target_codes,
    const double* __restrict__ avg_sum,
    const unsigned long long* __restrict__ avg_count,
    int64_t n_customer,
    int64_t n_orders,
    int32_t n_codes,
    long long* __restrict__ out_counts,
    double* __restrict__ out_sums
) {
    __shared__ unsigned long long s_counts[MAX_CODES];
    __shared__ double s_sums[MAX_CODES];

    int tid = threadIdx.x;

    for (int i = tid; i < n_codes; i += blockDim.x) {
        s_counts[i] = 0ULL;
        s_sums[i] = 0.0;
    }
    __syncthreads();

    unsigned long long cnt = avg_count[0];
    if (cnt == 0ULL) {
        return;
    }

    double avg_val = avg_sum[0] / static_cast<double>(cnt);
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;

    if (idx < n_customer) {
        double bal = c_acctbal[idx];

        if (bal > avg_val) {
            int32_t cc = cntrycode[idx];
            int code_idx = find_code_idx(cc, target_codes, n_codes);

            if (code_idx >= 0) {
                int64_t custkey = c_custkey[idx];
                bool ordered = has_order_key(custkey, sorted_orders, n_orders);

                if (!ordered) {
                    atomicAdd(&s_counts[code_idx], 1ULL);
                    atomicAdd(&s_sums[code_idx], bal);
                }
            }
        }
    }

    __syncthreads();

    for (int i = tid; i < n_codes; i += blockDim.x) {
        unsigned long long c = s_counts[i];
        if (c != 0ULL) {
            atomicAdd(reinterpret_cast<unsigned long long*>(&out_counts[i]), c);
            atomicAdd(&out_sums[i], s_sums[i]);
        }
    }
}

std::vector<torch::Tensor> q22_launcher(
    torch::Tensor c_custkey,
    torch::Tensor c_acctbal,
    torch::Tensor cntrycode,
    torch::Tensor sorted_orders,
    torch::Tensor target_codes
) {
    TORCH_CHECK(c_custkey.scalar_type() == torch::kInt64, "c_custkey must be int64");
    TORCH_CHECK(c_acctbal.scalar_type() == torch::kFloat64, "c_acctbal must be float64");
    TORCH_CHECK(cntrycode.scalar_type() == torch::kInt32, "cntrycode must be int32");
    TORCH_CHECK(sorted_orders.scalar_type() == torch::kInt64, "sorted_orders must be int64");
    TORCH_CHECK(target_codes.scalar_type() == torch::kInt32, "target_codes must be int32");

    if (!c_custkey.is_cuda()) c_custkey = c_custkey.cuda();
    if (!c_acctbal.is_cuda()) c_acctbal = c_acctbal.cuda();
    if (!cntrycode.is_cuda()) cntrycode = cntrycode.cuda();
    if (!sorted_orders.is_cuda()) sorted_orders = sorted_orders.cuda();
    if (!target_codes.is_cuda()) target_codes = target_codes.cuda();

    c_custkey = c_custkey.contiguous();
    c_acctbal = c_acctbal.contiguous();
    cntrycode = cntrycode.contiguous();
    sorted_orders = sorted_orders.contiguous();
    target_codes = target_codes.contiguous();

    int64_t n_customer = c_custkey.numel();
    int64_t n_orders = sorted_orders.numel();
    int64_t n_codes_64 = target_codes.numel();

    TORCH_CHECK(c_acctbal.numel() == n_customer, "customer column length mismatch");
    TORCH_CHECK(cntrycode.numel() == n_customer, "customer country column length mismatch");
    TORCH_CHECK(n_codes_64 <= MAX_CODES, "too many target country codes for fixed CUDA shared-memory aggregate");
    TORCH_CHECK(n_codes_64 <= INT32_MAX, "too many target country codes");

    int32_t n_codes = static_cast<int32_t>(n_codes_64);
    auto long_opts = c_custkey.options().dtype(torch::kInt64);
    auto double_opts = c_acctbal.options().dtype(torch::kFloat64);

    auto out_counts = torch::zeros({n_codes_64}, long_opts);
    auto out_sums = torch::zeros({n_codes_64}, double_opts);

    if (n_customer == 0 || n_codes == 0) {
        return {out_counts, out_sums};
    }

    auto avg_sum = torch::zeros({1}, double_opts);
    auto avg_count = torch::zeros({1}, long_opts);

    int blocks = static_cast<int>((n_customer + BLOCK_SIZE - 1) / BLOCK_SIZE);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    q22_avg_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
        c_acctbal.data_ptr<double>(),
        cntrycode.data_ptr<int32_t>(),
        target_codes.data_ptr<int32_t>(),
        n_codes,
        n_customer,
        avg_sum.data_ptr<double>(),
        reinterpret_cast<unsigned long long*>(avg_count.data_ptr<int64_t>())
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    q22_group_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
        c_custkey.data_ptr<int64_t>(),
        c_acctbal.data_ptr<double>(),
        cntrycode.data_ptr<int32_t>(),
        sorted_orders.data_ptr<int64_t>(),
        target_codes.data_ptr<int32_t>(),
        avg_sum.data_ptr<double>(),
        reinterpret_cast<unsigned long long*>(avg_count.data_ptr<int64_t>()),
        n_customer,
        n_orders,
        n_codes,
        out_counts.data_ptr<long long>(),
        out_sums.data_ptr<double>()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {out_counts, out_sums};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q22_launcher", &q22_launcher, "TPC-H Q22 fused average/filter/anti-exists/group aggregate (CUDA)");
}
'''


def _load_cuda() -> Any:
    """Compile the CUDA extension from the embedded .cu source at import time."""
    tmpdir = tempfile.mkdtemp(prefix="q22_cuda_")
    cu_path = os.path.join(tmpdir, "_q22_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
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
    cntrycode: torch.Tensor,
    sorted_o_custkey_unique: torch.Tensor,
    target_codes: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Run the Q22 numeric hot path on GPU with hand-written CUDA.

    The CUDA extension performs two coalesced customer scans: one block-reduced pass for
    the positive-balance country-code average, then one fused pass for country filter,
    avg comparison, binary-search NOT EXISTS against sorted orders, and fixed small
    group-by aggregation. This avoids PyTorch eager masks, materialized filtered
    temporaries, searchsorted tensors, and scatter_add intermediates.
    """
    result = _EXT.q22_launcher(
        c_custkey,
        c_acctbal,
        cntrycode,
        sorted_o_custkey_unique,
        target_codes,
    )
    return result[0], result[1]


def run_query(
    tables: dict[str, cudf.DataFrame],
    cntrycodes: tuple[str, ...] = ("13", "31", "23", "29", "30", "18", "17"),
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

    Description: TPC-H Q22. cuDF handles string prefix extraction from c_phone and
                 sorted unique order-key preparation. The bulk numeric work runs in
                 hand-written CUDA: average computation, anti-exists binary search,
                 filtering, and per-country aggregation. The hot path is memory-bound,
                 so the CUDA implementation uses fused scans, coalesced loads, shared
                 block reductions, and one global atomic per block/group instead of
                 many eager PyTorch mask/materialization kernels.

    Params:
        tables: dict containing "customer" and "orders" cuDF DataFrames.
        cntrycodes: tuple of numeric two-character country-code strings for the IN list.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    codes_int = sorted({int(code) for code in cntrycodes})
    if len(codes_int) == 0:
        return cudf.DataFrame(
            {
                "cntrycode": cudf.Series([], dtype="str"),
                "numcust": cudf.Series([], dtype="int64"),
                "totacctbal": cudf.Series([], dtype="float64"),
            }
        )

    cntry_series = df_customer["c_phone"].str.slice(0, 2).astype("int32")
    sorted_orders_series = df_orders["o_custkey"].drop_duplicates().sort_values(ignore_index=True)

    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    c_acctbal_t = torch.as_tensor(df_customer["c_acctbal"].to_cupy(), dtype=torch.float64)
    cntrycode_t = torch.as_tensor(cntry_series.to_cupy(), dtype=torch.int32)
    sorted_orders_t = torch.as_tensor(sorted_orders_series.to_cupy(), dtype=torch.int64)
    target_codes_t = torch.tensor(codes_int, dtype=torch.int32, device=c_custkey_t.device)

    counts_t, sums_t = _query_core(
        c_custkey_t,
        c_acctbal_t,
        cntrycode_t,
        sorted_orders_t,
        target_codes_t,
    )

    counts_host = counts_t.detach().cpu().tolist()
    sums_host = sums_t.detach().cpu().tolist()

    out_codes: list[str] = []
    out_counts: list[int] = []
    out_sums: list[float] = []

    for code, count, total in zip(codes_int, counts_host, sums_host):
        if int(count) != 0:
            out_codes.append(f"{code:02d}")
            out_counts.append(int(count))
            out_sums.append(float(total))

    return cudf.DataFrame(
        {
            "cntrycode": cudf.Series(out_codes, dtype="str"),
            "numcust": cudf.Series(out_counts, dtype="int64"),
            "totacctbal": cudf.Series(out_sums, dtype="float64"),
        }
    )
