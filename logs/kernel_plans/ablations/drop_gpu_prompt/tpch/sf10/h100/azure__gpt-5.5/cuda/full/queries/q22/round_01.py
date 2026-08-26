import os
import tempfile
from typing import Any, Tuple

import cudf
import torch
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <cstdint>
#include <limits>
#include <vector>

#define BLOCK_SIZE 256
#define MAX_CODES 64

__device__ __forceinline__ int q22_code_index(
    int32_t code,
    const int32_t* __restrict__ codes,
    int code_len
) {
    #pragma unroll
    for (int i = 0; i < MAX_CODES; ++i) {
        if (i >= code_len) break;
        if (codes[i] == code) return i;
    }
    return -1;
}

__global__ void q22_build_bitmap_kernel(
    const int64_t* __restrict__ o_custkey,
    uint8_t* __restrict__ order_bitmap,
    int64_t bitmap_size,
    int64_t n_orders
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;

    for (int64_t i = idx; i < n_orders; i += stride) {
        int64_t key = o_custkey[i];
        if (key >= 0 && key < bitmap_size) {
            order_bitmap[key] = static_cast<uint8_t>(1);
        }
    }
}

__global__ void q22_avg_kernel(
    const double* __restrict__ c_acctbal,
    const int32_t* __restrict__ cntrycode,
    const int32_t* __restrict__ codes,
    int code_len,
    double* __restrict__ out_sum,
    int64_t* __restrict__ out_count,
    int64_t n_customers
) {
    __shared__ double sh_sum[BLOCK_SIZE];
    __shared__ unsigned int sh_count[BLOCK_SIZE];

    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    double my_sum = 0.0;
    unsigned int my_count = 0;

    if (idx < n_customers) {
        int32_t cc = cntrycode[idx];
        int ci = q22_code_index(cc, codes, code_len);
        if (ci >= 0) {
            double bal = c_acctbal[idx];
            if (bal > 0.0) {
                my_sum = bal;
                my_count = 1U;
            }
        }
    }

    sh_sum[threadIdx.x] = my_sum;
    sh_count[threadIdx.x] = my_count;
    __syncthreads();

    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sh_sum[threadIdx.x] += sh_sum[threadIdx.x + s];
            sh_count[threadIdx.x] += sh_count[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(out_sum, sh_sum[0]);
        atomicAdd(
            reinterpret_cast<unsigned long long*>(out_count),
            static_cast<unsigned long long>(sh_count[0])
        );
    }
}

__global__ void q22_agg_kernel(
    const int64_t* __restrict__ c_custkey,
    const double* __restrict__ c_acctbal,
    const int32_t* __restrict__ cntrycode,
    const uint8_t* __restrict__ order_bitmap,
    int64_t bitmap_size,
    const int32_t* __restrict__ codes,
    int code_len,
    double avg_acctbal,
    int64_t* __restrict__ out_counts,
    double* __restrict__ out_sums,
    int64_t n_customers
) {
    __shared__ unsigned long long sh_counts[MAX_CODES];
    __shared__ double sh_sums[MAX_CODES];

    if (threadIdx.x < code_len) {
        sh_counts[threadIdx.x] = 0ULL;
        sh_sums[threadIdx.x] = 0.0;
    }
    __syncthreads();

    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (idx < n_customers) {
        int32_t cc = cntrycode[idx];
        int ci = q22_code_index(cc, codes, code_len);

        if (ci >= 0) {
            double bal = c_acctbal[idx];

            if (bal > avg_acctbal) {
                int64_t custkey = c_custkey[idx];
                bool has_order = false;

                if (custkey >= 0 && custkey < bitmap_size) {
                    has_order = (order_bitmap[custkey] != static_cast<uint8_t>(0));
                }

                if (!has_order) {
                    atomicAdd(&sh_counts[ci], 1ULL);
                    atomicAdd(&sh_sums[ci], bal);
                }
            }
        }
    }

    __syncthreads();

    if (threadIdx.x < code_len) {
        unsigned long long cnt = sh_counts[threadIdx.x];
        double sum = sh_sums[threadIdx.x];

        if (cnt != 0ULL) {
            atomicAdd(
                reinterpret_cast<unsigned long long*>(&out_counts[threadIdx.x]),
                cnt
            );
            atomicAdd(&out_sums[threadIdx.x], sum);
        }
    }
}

void q22_build_bitmap_launcher(
    torch::Tensor o_custkey,
    torch::Tensor order_bitmap
) {
    TORCH_CHECK(o_custkey.is_cuda(), "o_custkey must be a CUDA tensor");
    TORCH_CHECK(order_bitmap.is_cuda(), "order_bitmap must be a CUDA tensor");
    TORCH_CHECK(o_custkey.scalar_type() == torch::kInt64, "o_custkey must be int64");
    TORCH_CHECK(order_bitmap.scalar_type() == torch::kUInt8, "order_bitmap must be uint8");

    c10::cuda::CUDAGuard device_guard(o_custkey.device());

    o_custkey = o_custkey.contiguous();
    order_bitmap = order_bitmap.contiguous();

    int64_t n_orders = o_custkey.numel();
    int64_t bitmap_size = order_bitmap.numel();
    if (n_orders == 0 || bitmap_size == 0) {
        return;
    }

    int blocks = static_cast<int>((n_orders + BLOCK_SIZE - 1) / BLOCK_SIZE);
    if (blocks > 65535) blocks = 65535;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    q22_build_bitmap_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
        o_custkey.data_ptr<int64_t>(),
        order_bitmap.data_ptr<uint8_t>(),
        bitmap_size,
        n_orders
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

double q22_avg_launcher(
    torch::Tensor c_acctbal,
    torch::Tensor cntrycode,
    torch::Tensor codes
) {
    TORCH_CHECK(c_acctbal.is_cuda(), "c_acctbal must be a CUDA tensor");
    TORCH_CHECK(cntrycode.is_cuda(), "cntrycode must be a CUDA tensor");
    TORCH_CHECK(codes.is_cuda(), "codes must be a CUDA tensor");
    TORCH_CHECK(c_acctbal.scalar_type() == torch::kFloat64, "c_acctbal must be float64");
    TORCH_CHECK(cntrycode.scalar_type() == torch::kInt32, "cntrycode must be int32");
    TORCH_CHECK(codes.scalar_type() == torch::kInt32, "codes must be int32");
    TORCH_CHECK(c_acctbal.numel() == cntrycode.numel(), "customer columns must have equal length");

    c10::cuda::CUDAGuard device_guard(c_acctbal.device());

    c_acctbal = c_acctbal.contiguous();
    cntrycode = cntrycode.contiguous();
    codes = codes.contiguous();

    int64_t n_customers = c_acctbal.numel();
    int code_len = static_cast<int>(codes.numel());
    TORCH_CHECK(code_len <= MAX_CODES, "too many country codes for fixed CUDA aggregation");

    if (n_customers == 0 || code_len == 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }

    auto sum = torch::zeros({1}, c_acctbal.options());
    auto count = torch::zeros(
        {1},
        torch::TensorOptions().dtype(torch::kInt64).device(c_acctbal.device())
    );

    int blocks = static_cast<int>((n_customers + BLOCK_SIZE - 1) / BLOCK_SIZE);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    q22_avg_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
        c_acctbal.data_ptr<double>(),
        cntrycode.data_ptr<int32_t>(),
        codes.data_ptr<int32_t>(),
        code_len,
        sum.data_ptr<double>(),
        count.data_ptr<int64_t>(),
        n_customers
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    double h_sum = sum.item<double>();
    int64_t h_count = count.item<int64_t>();

    if (h_count == 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return h_sum / static_cast<double>(h_count);
}

std::vector<torch::Tensor> q22_agg_launcher(
    torch::Tensor c_custkey,
    torch::Tensor c_acctbal,
    torch::Tensor cntrycode,
    torch::Tensor order_bitmap,
    torch::Tensor codes,
    double avg_acctbal
) {
    TORCH_CHECK(c_custkey.is_cuda(), "c_custkey must be a CUDA tensor");
    TORCH_CHECK(c_acctbal.is_cuda(), "c_acctbal must be a CUDA tensor");
    TORCH_CHECK(cntrycode.is_cuda(), "cntrycode must be a CUDA tensor");
    TORCH_CHECK(order_bitmap.is_cuda(), "order_bitmap must be a CUDA tensor");
    TORCH_CHECK(codes.is_cuda(), "codes must be a CUDA tensor");
    TORCH_CHECK(c_custkey.scalar_type() == torch::kInt64, "c_custkey must be int64");
    TORCH_CHECK(c_acctbal.scalar_type() == torch::kFloat64, "c_acctbal must be float64");
    TORCH_CHECK(cntrycode.scalar_type() == torch::kInt32, "cntrycode must be int32");
    TORCH_CHECK(order_bitmap.scalar_type() == torch::kUInt8, "order_bitmap must be uint8");
    TORCH_CHECK(codes.scalar_type() == torch::kInt32, "codes must be int32");
    TORCH_CHECK(c_custkey.numel() == c_acctbal.numel(), "customer columns must have equal length");
    TORCH_CHECK(c_acctbal.numel() == cntrycode.numel(), "customer columns must have equal length");

    c10::cuda::CUDAGuard device_guard(c_acctbal.device());

    c_custkey = c_custkey.contiguous();
    c_acctbal = c_acctbal.contiguous();
    cntrycode = cntrycode.contiguous();
    order_bitmap = order_bitmap.contiguous();
    codes = codes.contiguous();

    int64_t n_customers = c_acctbal.numel();
    int code_len = static_cast<int>(codes.numel());
    TORCH_CHECK(code_len <= MAX_CODES, "too many country codes for fixed CUDA aggregation");

    auto count_options = torch::TensorOptions().dtype(torch::kInt64).device(c_acctbal.device());
    auto counts = torch::zeros({code_len}, count_options);
    auto sums = torch::zeros({code_len}, c_acctbal.options());

    if (n_customers == 0 || code_len == 0) {
        return {counts, sums};
    }

    int blocks = static_cast<int>((n_customers + BLOCK_SIZE - 1) / BLOCK_SIZE);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    q22_agg_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
        c_custkey.data_ptr<int64_t>(),
        c_acctbal.data_ptr<double>(),
        cntrycode.data_ptr<int32_t>(),
        order_bitmap.data_ptr<uint8_t>(),
        order_bitmap.numel(),
        codes.data_ptr<int32_t>(),
        code_len,
        avg_acctbal,
        counts.data_ptr<int64_t>(),
        sums.data_ptr<double>(),
        n_customers
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {counts, sums};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q22_build_bitmap_launcher", &q22_build_bitmap_launcher, "TPC-H Q22 build order-existence bitmap (CUDA)");
    m.def("q22_avg_launcher", &q22_avg_launcher, "TPC-H Q22 positive-balance average (CUDA)");
    m.def("q22_agg_launcher", &q22_agg_launcher, "TPC-H Q22 customer anti-exists group aggregate (CUDA)");
}
'''


def _load_cuda() -> Any:
    """Compile the CUDA extension from the embedded .cu source and return the loaded module."""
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


def _empty_result() -> cudf.DataFrame:
    """Create an empty Q22 result on the host/cuDF side with the reference column layout."""
    return cudf.DataFrame(
        {
            "cntrycode": cudf.Series([], dtype="str"),
            "numcust": cudf.Series([], dtype="int64"),
            "totacctbal": cudf.Series([], dtype="float64"),
        }
    )


def _query_core(
    c_custkey: torch.Tensor,
    c_acctbal: torch.Tensor,
    cntrycode: torch.Tensor,
    o_custkey: torch.Tensor,
    codes: torch.Tensor,
    bitmap_size: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Run the numeric Q22 hot path on the GPU with hand-written CUDA.

    CUDA builds a compact customer-key existence bitmap from orders, computes the
    positive-balance average for selected country codes, then performs the anti-exists
    filter and fixed-small-group aggregation in fused scans. This avoids the reference
    sort/searchsorted/unique/scatter pipeline and replaces it with coalesced scans,
    O(1) order-existence lookups, and block-local reductions.
    """
    device = c_acctbal.device
    if codes.numel() == 0 or c_acctbal.numel() == 0:
        return (
            codes.to(device=device, dtype=torch.int32),
            torch.empty((0,), dtype=torch.int64, device=device),
            torch.empty((0,), dtype=torch.float64, device=device),
        )

    order_bitmap = torch.zeros((bitmap_size,), dtype=torch.uint8, device=device)

    _EXT.q22_build_bitmap_launcher(o_custkey.contiguous(), order_bitmap)
    avg_acctbal = float(
        _EXT.q22_avg_launcher(
            c_acctbal.contiguous(),
            cntrycode.contiguous(),
            codes.contiguous(),
        )
    )
    counts, sums = _EXT.q22_agg_launcher(
        c_custkey.contiguous(),
        c_acctbal.contiguous(),
        cntrycode.contiguous(),
        order_bitmap,
        codes.contiguous(),
        avg_acctbal,
    )

    keep = counts > 0
    return codes[keep], counts[keep], sums[keep]


def run_query(
    tables: dict[str, cudf.DataFrame],
    cntrycodes: tuple[str, ...] = ("13", "31", "23", "29", "30", "18", "17"),
) -> cudf.DataFrame:
    """
    SQL:
        SELECT cntrycode, count(*) AS numcust, sum(c_acctbal) AS totacctbal
        FROM (
            SELECT substring(c_phone FROM 1 FOR 2) AS cntrycode, c_acctbal
            FROM customer
            WHERE substring(c_phone FROM 1 FOR 2) IN (...)
              AND c_acctbal > (
                    SELECT avg(c_acctbal)
                    FROM customer
                    WHERE c_acctbal > 0.00
                      AND substring(c_phone FROM 1 FOR 2) IN (...))
              AND NOT EXISTS (
                    SELECT *
                    FROM orders
                    WHERE o_custkey = c_custkey)
        ) AS custsale
        GROUP BY cntrycode
        ORDER BY cntrycode;

    Description:
        TPC-H Q22. cuDF handles the string operation needed to derive the first
        two phone digits as an int32 country code. The bulk numeric work runs in
        CUDA: a coalesced scan builds an order-existence bitmap, a second scan
        computes the selected-country positive-balance average, and a fused final
        scan applies country/average/anti-exists predicates and aggregates the
        small fixed set of groups. This is faster than the reference because it
        avoids sorting/searchsorted over orders and avoids materializing large
        boolean masks and filtered tensors.

    Params:
        tables: Mapping containing cuDF DataFrames "customer" and "orders".
        cntrycodes: Target two-character numeric country-code strings.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    codes_int = sorted({int(code) for code in cntrycodes})
    if len(codes_int) == 0:
        return _empty_result()

    cntry_series = df_customer["c_phone"].str.slice(0, 2).astype("int32")

    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    c_acctbal_t = torch.as_tensor(df_customer["c_acctbal"].to_cupy(), dtype=torch.float64)
    cntrycode_t = torch.as_tensor(cntry_series.to_cupy(), dtype=torch.int32)
    o_custkey_t = torch.as_tensor(df_orders["o_custkey"].to_cupy(), dtype=torch.int64)

    device = c_acctbal_t.device
    codes_t = torch.tensor(codes_int, dtype=torch.int32, device=device)

    max_custkey = int(df_customer["c_custkey"].max())
    bitmap_size = max(max_custkey + 1, 1)

    codes_out_t, numcust_t, totacctbal_t = _query_core(
        c_custkey_t,
        c_acctbal_t,
        cntrycode_t,
        o_custkey_t,
        codes_t,
        bitmap_size,
    )

    codes_cudf = cudf.Series(codes_out_t).astype("int32").astype("str").str.zfill(2)

    return cudf.DataFrame(
        {
            "cntrycode": codes_cudf,
            "numcust": cudf.Series(numcust_t),
            "totacctbal": cudf.Series(totacctbal_t),
        }
    )
