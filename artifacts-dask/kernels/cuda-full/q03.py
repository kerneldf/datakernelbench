import os
import tempfile
from typing import Any

import cupy as cp
import cudf
import dask_cudf
import numpy as np
import pandas as pd
import torch
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define PROJECT_BLOCK_SIZE 256
#define TOP_BLOCK_SIZE 256
#define MAX_TOP_K 10

__device__ __forceinline__ bool q3_better(
    double rev_a,
    int32_t date_a,
    int64_t idx_a,
    double rev_b,
    int32_t date_b,
    int64_t idx_b
) {
    return (rev_a > rev_b) ||
           ((rev_a == rev_b) && ((date_a < date_b) ||
           ((date_a == date_b) && (idx_a < idx_b))));
}

__global__ void q3_project_kernel(
    const double* __restrict__ price,
    const double* __restrict__ discount,
    const int64_t* __restrict__ orderdate_seconds,
    int32_t* __restrict__ orderdate_days,
    double* __restrict__ revenue,
    int64_t n
) {
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)blockDim.x * gridDim.x;
    for (int64_t i = tid; i < n; i += stride) {
        double p = price[i];
        double d = discount[i];
        revenue[i] = p * (1.0 - d);
        orderdate_days[i] = (int32_t)(orderdate_seconds[i] / 86400LL);
    }
}

__global__ void q3_top_blocks_kernel(
    const int64_t* __restrict__ key,
    const int32_t* __restrict__ date,
    const int64_t* __restrict__ prio,
    const double* __restrict__ rev,
    int64_t* __restrict__ scratch_key,
    int32_t* __restrict__ scratch_date,
    int64_t* __restrict__ scratch_prio,
    double* __restrict__ scratch_rev,
    int64_t* __restrict__ scratch_idx,
    int64_t n,
    int limit
) {
    double local_rev[MAX_TOP_K];
    int64_t local_key[MAX_TOP_K];
    int32_t local_date[MAX_TOP_K];
    int64_t local_prio[MAX_TOP_K];
    int64_t local_idx[MAX_TOP_K];

    #pragma unroll
    for (int k = 0; k < MAX_TOP_K; ++k) {
        local_rev[k] = -1.0 / 0.0;
        local_key[k] = 0;
        local_date[k] = 2147483647;
        local_prio[k] = 0;
        local_idx[k] = 9223372036854775807LL;
    }

    int64_t tid_global = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)blockDim.x * gridDim.x;

    for (int64_t i = tid_global; i < n; i += stride) {
        double r = rev[i];
        int32_t dt = date[i];
        int64_t ix = i;
        for (int pos = 0; pos < limit; ++pos) {
            if (q3_better(r, dt, ix, local_rev[pos], local_date[pos], local_idx[pos])) {
                for (int s = limit - 1; s > pos; --s) {
                    local_rev[s] = local_rev[s - 1];
                    local_key[s] = local_key[s - 1];
                    local_date[s] = local_date[s - 1];
                    local_prio[s] = local_prio[s - 1];
                    local_idx[s] = local_idx[s - 1];
                }
                local_rev[pos] = r;
                local_key[pos] = key[i];
                local_date[pos] = dt;
                local_prio[pos] = prio[i];
                local_idx[pos] = ix;
                break;
            }
        }
    }

    extern __shared__ unsigned char smem[];
    double* s_rev = reinterpret_cast<double*>(smem);
    int64_t* s_key = reinterpret_cast<int64_t*>(s_rev + TOP_BLOCK_SIZE * MAX_TOP_K);
    int64_t* s_prio = reinterpret_cast<int64_t*>(s_key + TOP_BLOCK_SIZE * MAX_TOP_K);
    int64_t* s_idx = reinterpret_cast<int64_t*>(s_prio + TOP_BLOCK_SIZE * MAX_TOP_K);
    int32_t* s_date = reinterpret_cast<int32_t*>(s_idx + TOP_BLOCK_SIZE * MAX_TOP_K);

    int base = threadIdx.x * MAX_TOP_K;
    #pragma unroll
    for (int k = 0; k < MAX_TOP_K; ++k) {
        s_rev[base + k] = local_rev[k];
        s_key[base + k] = local_key[k];
        s_date[base + k] = local_date[k];
        s_prio[base + k] = local_prio[k];
        s_idx[base + k] = local_idx[k];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        double best_rev[MAX_TOP_K];
        int64_t best_key[MAX_TOP_K];
        int32_t best_date[MAX_TOP_K];
        int64_t best_prio[MAX_TOP_K];
        int64_t best_idx[MAX_TOP_K];

        #pragma unroll
        for (int k = 0; k < MAX_TOP_K; ++k) {
            best_rev[k] = -1.0 / 0.0;
            best_key[k] = 0;
            best_date[k] = 2147483647;
            best_prio[k] = 0;
            best_idx[k] = 9223372036854775807LL;
        }

        for (int t = 0; t < TOP_BLOCK_SIZE * MAX_TOP_K; ++t) {
            double r = s_rev[t];
            int32_t dt = s_date[t];
            int64_t ix = s_idx[t];
            for (int pos = 0; pos < limit; ++pos) {
                if (q3_better(r, dt, ix, best_rev[pos], best_date[pos], best_idx[pos])) {
                    for (int s = limit - 1; s > pos; --s) {
                        best_rev[s] = best_rev[s - 1];
                        best_key[s] = best_key[s - 1];
                        best_date[s] = best_date[s - 1];
                        best_prio[s] = best_prio[s - 1];
                        best_idx[s] = best_idx[s - 1];
                    }
                    best_rev[pos] = r;
                    best_key[pos] = s_key[t];
                    best_date[pos] = dt;
                    best_prio[pos] = s_prio[t];
                    best_idx[pos] = ix;
                    break;
                }
            }
        }

        int64_t out_base = (int64_t)blockIdx.x * limit;
        for (int k = 0; k < limit; ++k) {
            scratch_key[out_base + k] = best_key[k];
            scratch_date[out_base + k] = best_date[k];
            scratch_prio[out_base + k] = best_prio[k];
            scratch_rev[out_base + k] = best_rev[k];
            scratch_idx[out_base + k] = best_idx[k];
        }
    }
}

__global__ void q3_top_final_kernel(
    const int64_t* __restrict__ scratch_key,
    const int32_t* __restrict__ scratch_date,
    const int64_t* __restrict__ scratch_prio,
    const double* __restrict__ scratch_rev,
    const int64_t* __restrict__ scratch_idx,
    int64_t* __restrict__ out_key,
    int32_t* __restrict__ out_date,
    int64_t* __restrict__ out_prio,
    double* __restrict__ out_rev,
    int64_t n_candidates,
    int out_n,
    int limit
) {
    double local_rev[MAX_TOP_K];
    int64_t local_key[MAX_TOP_K];
    int32_t local_date[MAX_TOP_K];
    int64_t local_prio[MAX_TOP_K];
    int64_t local_idx[MAX_TOP_K];

    #pragma unroll
    for (int k = 0; k < MAX_TOP_K; ++k) {
        local_rev[k] = -1.0 / 0.0;
        local_key[k] = 0;
        local_date[k] = 2147483647;
        local_prio[k] = 0;
        local_idx[k] = 9223372036854775807LL;
    }

    for (int64_t i = threadIdx.x; i < n_candidates; i += blockDim.x) {
        double r = scratch_rev[i];
        int32_t dt = scratch_date[i];
        int64_t ix = scratch_idx[i];
        for (int pos = 0; pos < limit; ++pos) {
            if (q3_better(r, dt, ix, local_rev[pos], local_date[pos], local_idx[pos])) {
                for (int s = limit - 1; s > pos; --s) {
                    local_rev[s] = local_rev[s - 1];
                    local_key[s] = local_key[s - 1];
                    local_date[s] = local_date[s - 1];
                    local_prio[s] = local_prio[s - 1];
                    local_idx[s] = local_idx[s - 1];
                }
                local_rev[pos] = r;
                local_key[pos] = scratch_key[i];
                local_date[pos] = dt;
                local_prio[pos] = scratch_prio[i];
                local_idx[pos] = ix;
                break;
            }
        }
    }

    extern __shared__ unsigned char smem[];
    double* s_rev = reinterpret_cast<double*>(smem);
    int64_t* s_key = reinterpret_cast<int64_t*>(s_rev + TOP_BLOCK_SIZE * MAX_TOP_K);
    int64_t* s_prio = reinterpret_cast<int64_t*>(s_key + TOP_BLOCK_SIZE * MAX_TOP_K);
    int64_t* s_idx = reinterpret_cast<int64_t*>(s_prio + TOP_BLOCK_SIZE * MAX_TOP_K);
    int32_t* s_date = reinterpret_cast<int32_t*>(s_idx + TOP_BLOCK_SIZE * MAX_TOP_K);

    int base = threadIdx.x * MAX_TOP_K;
    #pragma unroll
    for (int k = 0; k < MAX_TOP_K; ++k) {
        s_rev[base + k] = local_rev[k];
        s_key[base + k] = local_key[k];
        s_date[base + k] = local_date[k];
        s_prio[base + k] = local_prio[k];
        s_idx[base + k] = local_idx[k];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        double best_rev[MAX_TOP_K];
        int64_t best_key[MAX_TOP_K];
        int32_t best_date[MAX_TOP_K];
        int64_t best_prio[MAX_TOP_K];
        int64_t best_idx[MAX_TOP_K];

        #pragma unroll
        for (int k = 0; k < MAX_TOP_K; ++k) {
            best_rev[k] = -1.0 / 0.0;
            best_key[k] = 0;
            best_date[k] = 2147483647;
            best_prio[k] = 0;
            best_idx[k] = 9223372036854775807LL;
        }

        for (int t = 0; t < TOP_BLOCK_SIZE * MAX_TOP_K; ++t) {
            double r = s_rev[t];
            int32_t dt = s_date[t];
            int64_t ix = s_idx[t];
            for (int pos = 0; pos < limit; ++pos) {
                if (q3_better(r, dt, ix, best_rev[pos], best_date[pos], best_idx[pos])) {
                    for (int s = limit - 1; s > pos; --s) {
                        best_rev[s] = best_rev[s - 1];
                        best_key[s] = best_key[s - 1];
                        best_date[s] = best_date[s - 1];
                        best_prio[s] = best_prio[s - 1];
                        best_idx[s] = best_idx[s - 1];
                    }
                    best_rev[pos] = r;
                    best_key[pos] = s_key[t];
                    best_date[pos] = dt;
                    best_prio[pos] = s_prio[t];
                    best_idx[pos] = ix;
                    break;
                }
            }
        }

        for (int k = 0; k < out_n; ++k) {
            out_key[k] = best_key[k];
            out_date[k] = best_date[k];
            out_prio[k] = best_prio[k];
            out_rev[k] = best_rev[k];
        }
    }
}

std::vector<torch::Tensor> q3_project_launcher(
    torch::Tensor price,
    torch::Tensor discount,
    torch::Tensor orderdate_seconds
) {
    TORCH_CHECK(price.is_cuda(), "price must be CUDA");
    TORCH_CHECK(discount.is_cuda(), "discount must be CUDA");
    TORCH_CHECK(orderdate_seconds.is_cuda(), "orderdate_seconds must be CUDA");
    TORCH_CHECK(price.scalar_type() == torch::kFloat64, "price must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(orderdate_seconds.scalar_type() == torch::kInt64, "orderdate_seconds must be int64");
    TORCH_CHECK(price.numel() == discount.numel(), "price/discount length mismatch");
    TORCH_CHECK(price.numel() == orderdate_seconds.numel(), "price/date length mismatch");

    price = price.contiguous();
    discount = discount.contiguous();
    orderdate_seconds = orderdate_seconds.contiguous();

    int64_t n = price.numel();
    auto revenue = torch::empty({n}, price.options());
    auto days = torch::empty({n}, orderdate_seconds.options().dtype(torch::kInt32));

    if (n > 0) {
        int blocks = (int)((n + PROJECT_BLOCK_SIZE - 1) / PROJECT_BLOCK_SIZE);
        if (blocks > 65535) {
            blocks = 65535;
        }
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        q3_project_kernel<<<blocks, PROJECT_BLOCK_SIZE, 0, stream>>>(
            price.data_ptr<double>(),
            discount.data_ptr<double>(),
            orderdate_seconds.data_ptr<int64_t>(),
            days.data_ptr<int32_t>(),
            revenue.data_ptr<double>(),
            n
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return {days, revenue};
}

std::vector<torch::Tensor> q3_top_launcher(
    torch::Tensor key,
    torch::Tensor date,
    torch::Tensor prio,
    torch::Tensor rev,
    int64_t limit64
) {
    TORCH_CHECK(key.is_cuda(), "key must be CUDA");
    TORCH_CHECK(date.is_cuda(), "date must be CUDA");
    TORCH_CHECK(prio.is_cuda(), "prio must be CUDA");
    TORCH_CHECK(rev.is_cuda(), "rev must be CUDA");
    TORCH_CHECK(key.scalar_type() == torch::kInt64, "key must be int64");
    TORCH_CHECK(date.scalar_type() == torch::kInt32, "date must be int32");
    TORCH_CHECK(prio.scalar_type() == torch::kInt64, "prio must be int64");
    TORCH_CHECK(rev.scalar_type() == torch::kFloat64, "rev must be float64");
    TORCH_CHECK(key.numel() == date.numel(), "key/date length mismatch");
    TORCH_CHECK(key.numel() == prio.numel(), "key/prio length mismatch");
    TORCH_CHECK(key.numel() == rev.numel(), "key/rev length mismatch");
    TORCH_CHECK(limit64 >= 0 && limit64 <= MAX_TOP_K, "CUDA top supports 0 <= limit <= 10");

    key = key.contiguous();
    date = date.contiguous();
    prio = prio.contiguous();
    rev = rev.contiguous();

    int64_t n = key.numel();
    int limit = (int)limit64;
    int64_t out_n64 = n < (int64_t)limit ? n : (int64_t)limit;

    auto out_key = torch::empty({out_n64}, key.options());
    auto out_date = torch::empty({out_n64}, date.options());
    auto out_prio = torch::empty({out_n64}, prio.options());
    auto out_rev = torch::empty({out_n64}, rev.options());

    if (n == 0 || limit == 0) {
        return {out_key, out_date, out_prio, out_rev};
    }

    int blocks = (int)((n + TOP_BLOCK_SIZE - 1) / TOP_BLOCK_SIZE);
    if (blocks < 1) {
        blocks = 1;
    }
    if (blocks > 4096) {
        blocks = 4096;
    }

    auto scratch_key = torch::empty({(int64_t)blocks * limit}, key.options());
    auto scratch_date = torch::empty({(int64_t)blocks * limit}, date.options());
    auto scratch_prio = torch::empty({(int64_t)blocks * limit}, prio.options());
    auto scratch_rev = torch::empty({(int64_t)blocks * limit}, rev.options());
    auto scratch_idx = torch::empty({(int64_t)blocks * limit}, key.options());

    size_t shared_bytes =
        (size_t)TOP_BLOCK_SIZE * MAX_TOP_K * sizeof(double) +
        (size_t)TOP_BLOCK_SIZE * MAX_TOP_K * sizeof(int64_t) +
        (size_t)TOP_BLOCK_SIZE * MAX_TOP_K * sizeof(int64_t) +
        (size_t)TOP_BLOCK_SIZE * MAX_TOP_K * sizeof(int64_t) +
        (size_t)TOP_BLOCK_SIZE * MAX_TOP_K * sizeof(int32_t);

    C10_CUDA_CHECK(cudaFuncSetAttribute(
        q3_top_blocks_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        (int)shared_bytes
    ));
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        q3_top_final_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        (int)shared_bytes
    ));

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    q3_top_blocks_kernel<<<blocks, TOP_BLOCK_SIZE, shared_bytes, stream>>>(
        key.data_ptr<int64_t>(),
        date.data_ptr<int32_t>(),
        prio.data_ptr<int64_t>(),
        rev.data_ptr<double>(),
        scratch_key.data_ptr<int64_t>(),
        scratch_date.data_ptr<int32_t>(),
        scratch_prio.data_ptr<int64_t>(),
        scratch_rev.data_ptr<double>(),
        scratch_idx.data_ptr<int64_t>(),
        n,
        limit
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    q3_top_final_kernel<<<1, TOP_BLOCK_SIZE, shared_bytes, stream>>>(
        scratch_key.data_ptr<int64_t>(),
        scratch_date.data_ptr<int32_t>(),
        scratch_prio.data_ptr<int64_t>(),
        scratch_rev.data_ptr<double>(),
        scratch_idx.data_ptr<int64_t>(),
        out_key.data_ptr<int64_t>(),
        out_date.data_ptr<int32_t>(),
        out_prio.data_ptr<int64_t>(),
        out_rev.data_ptr<double>(),
        (int64_t)blocks * limit,
        (int)out_n64,
        limit
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {out_key, out_date, out_prio, out_rev};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q3_project_launcher", &q3_project_launcher, "TPC-H Q3 revenue/date projection (CUDA)");
    m.def("q3_top_launcher", &q3_top_launcher, "TPC-H Q3 per-partition top-k (CUDA)");
}
'''


_CUDA_BUILD_ROOT = tempfile.mkdtemp(prefix="q3_cuda_")
_EXT: Any | None = None


def _load_cuda() -> Any:
    """Compile the hand-written CUDA extension lazily on each worker process."""
    cu_path = os.path.join(_CUDA_BUILD_ROOT, "_q3_kernels.cu")
    build_dir = os.path.join(_CUDA_BUILD_ROOT, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q3_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


def _get_ext() -> Any:
    """Return the lazily compiled CUDA extension; no query data is cached."""
    global _EXT
    if _EXT is None:
        _EXT = _load_cuda()
    return _EXT


def _tensor_to_cudf_series(tensor: torch.Tensor) -> cudf.Series:
    """Wrap a CUDA tensor as a cudf Series via DLPack without a host copy."""
    arr = cp.from_dlpack(tensor.contiguous())
    return cudf.Series(arr)


def _empty_agg_frame() -> cudf.DataFrame:
    """Create the common empty schema used by partition aggregation and top-k."""
    return cudf.DataFrame(
        {
            "l_orderkey": cudf.Series(dtype="int64"),
            "o_orderdate_day": cudf.Series(dtype="int32"),
            "o_shippriority": cudf.Series(dtype="int64"),
            "revenue": cudf.Series(dtype="float64"),
        }
    )


def _query_core_project(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    o_orderdate_seconds: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    GPU tensor core stage.

    Runs a hand-written CUDA kernel over joined rows to fuse revenue projection
    (`extendedprice * (1 - discount)`) with datetime seconds-to-days conversion.
    This replaces separate Torch/cuDF elementwise passes with one coalesced GPU
    scan and produces tensors consumed by cudf groupby.
    """
    days, revenue = _get_ext().q3_project_launcher(
        l_extendedprice,
        l_discount,
        o_orderdate_seconds,
    )
    return days, revenue


def _query_core_top(
    l_orderkey: torch.Tensor,
    o_orderdate_day: torch.Tensor,
    o_shippriority: torch.Tensor,
    revenue: torch.Tensor,
    limit_n: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    GPU tensor top-k stage.

    Runs a custom CUDA two-pass per-partition top-k for LIMIT 10. It avoids a
    full partition sort by keeping only the best rows under
    revenue DESC, orderdate ASC in registers/shared memory, then reducing block
    candidates to the final local top rows.
    """
    out_key, out_date, out_prio, out_rev = _get_ext().q3_top_launcher(
        l_orderkey,
        o_orderdate_day,
        o_shippriority,
        revenue,
        int(limit_n),
    )
    return out_key, out_date, out_prio, out_rev


def _process_partition_agg(df_part: cudf.DataFrame) -> cudf.DataFrame:
    """
    Partition cuDF -> GPU tensors -> local cudf groupby.

    Dask calls this on each joined cudf partition. Columns are exposed as CUDA
    tensors, the hand-written CUDA projection kernel computes revenue and day
    keys in one pass, then cudf performs the variable-cardinality local GROUP BY
    (the safe strategy for large/unbounded key ranges).
    """
    if df_part.shape[0] == 0:
        return _empty_agg_frame()

    l_orderkey_t = torch.as_tensor(df_part["l_orderkey"].to_cupy(), dtype=torch.int64)
    o_shippriority_t = torch.as_tensor(
        df_part["o_shippriority"].to_cupy(), dtype=torch.int64
    )
    price_t = torch.as_tensor(
        df_part["l_extendedprice"].to_cupy(), dtype=torch.float64
    )
    discount_t = torch.as_tensor(df_part["l_discount"].to_cupy(), dtype=torch.float64)
    orderdate_seconds_t = torch.as_tensor(
        df_part["o_orderdate"].astype("int64").to_cupy(), dtype=torch.int64
    )

    o_orderdate_day_t, revenue_t = _query_core_project(
        price_t,
        discount_t,
        orderdate_seconds_t,
    )

    projected = cudf.DataFrame(
        {
            "l_orderkey": _tensor_to_cudf_series(l_orderkey_t),
            "o_orderdate_day": _tensor_to_cudf_series(o_orderdate_day_t),
            "o_shippriority": _tensor_to_cudf_series(o_shippriority_t),
            "revenue": _tensor_to_cudf_series(revenue_t),
        }
    )

    grouped = (
        projected.groupby(
            ["l_orderkey", "o_orderdate_day", "o_shippriority"],
            sort=False,
        )["revenue"]
        .sum()
        .reset_index()
    )
    return grouped[["l_orderkey", "o_orderdate_day", "o_shippriority", "revenue"]]


def _process_partition_top(df_part: cudf.DataFrame, limit_n: int) -> cudf.DataFrame:
    """
    Per-partition top-k on grouped cudf partitions.

    For the SQL default LIMIT 10, this uses a hand-written CUDA top-k kernel to
    avoid sorting the whole grouped partition. If callers request a larger limit,
    it falls back to cudf sorting to preserve correctness for the public API.
    """
    if df_part.shape[0] == 0 or limit_n <= 0:
        return _empty_agg_frame()

    if limit_n > 10:
        out = df_part.sort_values(
            ["revenue", "o_orderdate_day"],
            ascending=[False, True],
        ).head(limit_n)
        return out[["l_orderkey", "o_orderdate_day", "o_shippriority", "revenue"]].reset_index(
            drop=True
        )

    l_orderkey_t = torch.as_tensor(df_part["l_orderkey"].to_cupy(), dtype=torch.int64)
    o_orderdate_day_t = torch.as_tensor(
        df_part["o_orderdate_day"].to_cupy(), dtype=torch.int32
    )
    o_shippriority_t = torch.as_tensor(
        df_part["o_shippriority"].to_cupy(), dtype=torch.int64
    )
    revenue_t = torch.as_tensor(df_part["revenue"].to_cupy(), dtype=torch.float64)

    out_key_t, out_date_t, out_prio_t, out_rev_t = _query_core_top(
        l_orderkey_t,
        o_orderdate_day_t,
        o_shippriority_t,
        revenue_t,
        int(limit_n),
    )

    return cudf.DataFrame(
        {
            "l_orderkey": _tensor_to_cudf_series(out_key_t),
            "o_orderdate_day": _tensor_to_cudf_series(out_date_t),
            "o_shippriority": _tensor_to_cudf_series(out_prio_t),
            "revenue": _tensor_to_cudf_series(out_rev_t),
        }
    )


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    mktsegment: str = "BUILDING",
    cutoff_date: str = "1995-03-15",
    limit_n: int = 10,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            l_orderkey,
            sum(l_extendedprice * (1 - l_discount)) AS revenue,
            o_orderdate,
            o_shippriority
        FROM
            customer,
            orders,
            lineitem
        WHERE
            c_mktsegment = 'BUILDING'
            AND c_custkey = o_custkey
            AND l_orderkey = o_orderkey
            AND o_orderdate < CAST('1995-03-15' AS date)
            AND l_shipdate > CAST('1995-03-15' AS date)
        GROUP BY
            l_orderkey,
            o_orderdate,
            o_shippriority
        ORDER BY
            revenue DESC,
            o_orderdate
        LIMIT 10;

    Description:
        Implements TPC-H Q3 with lazy dask-cuDF for column pruning, filters, and
        joins. Each joined cudf partition is processed eagerly by
        _process_partition_agg: columns are converted to CUDA tensors, a
        hand-written CUDA kernel fuses revenue computation and order-date day
        projection in one coalesced pass, and cudf performs the local
        variable-key GROUP BY. Dask-cuDF then performs the global groupby sum.
        A second partition stage uses a custom CUDA top-k kernel for LIMIT 10,
        reducing each grouped partition without a full sort; only the small set
        of candidates is materialized for the final cudf ORDER BY/LIMIT.

        This is faster than the reference Torch plan because it removes the
        partition-local torch.unique/scatter aggregation, fuses projection work
        into one CUDA pass, and replaces full per-partition top sorting with an
        O(n) CUDA top-k path for the default LIMIT.

    Params:
        tables (dict[str, dask_cudf.DataFrame]): Lazy TPC-H input tables.
        mktsegment (str): Customer market segment literal.
        cutoff_date (str): Exclusive upper bound for o_orderdate and exclusive
            lower bound for l_shipdate.
        limit_n (int): Number of rows to return.
    """
    if limit_n <= 0:
        return cudf.DataFrame(
            {
                "l_orderkey": cudf.Series(dtype="int64"),
                "revenue": cudf.Series(dtype="float64"),
                "o_orderdate": cudf.Series(dtype="datetime64[s]"),
                "o_shippriority": cudf.Series(dtype="int64"),
            }
        )

    cutoff_day = int(pd.to_datetime(cutoff_date).timestamp() // 86400)
    cutoff_ts = np.datetime64("1970-01-01", "s") + np.timedelta64(
        cutoff_day * 86400,
        "s",
    )

    df_customer = tables["customer"][["c_custkey", "c_mktsegment"]]
    df_customer = df_customer[df_customer["c_mktsegment"] == mktsegment][["c_custkey"]]

    df_orders = tables["orders"][
        ["o_orderkey", "o_custkey", "o_orderdate", "o_shippriority"]
    ]
    df_orders = df_orders[df_orders["o_orderdate"] < cutoff_ts]

    df_lineitem = tables["lineitem"][
        ["l_orderkey", "l_extendedprice", "l_discount", "l_shipdate"]
    ]
    df_lineitem = df_lineitem[df_lineitem["l_shipdate"] > cutoff_ts][
        ["l_orderkey", "l_extendedprice", "l_discount"]
    ]

    df_orders_customer = df_orders.merge(
        df_customer,
        left_on="o_custkey",
        right_on="c_custkey",
    )[["o_orderkey", "o_orderdate", "o_shippriority"]]

    df_joined = df_lineitem.merge(
        df_orders_customer,
        left_on="l_orderkey",
        right_on="o_orderkey",
    )[["l_orderkey", "l_extendedprice", "l_discount", "o_orderdate", "o_shippriority"]]

    meta_agg = _empty_agg_frame()

    partials = df_joined.map_partitions(
        _process_partition_agg,
        meta=meta_agg,
    )

    grouped = (
        partials.groupby(["l_orderkey", "o_orderdate_day", "o_shippriority"])["revenue"]
        .sum()
        .reset_index()
    )

    local_top = grouped.map_partitions(
        _process_partition_top,
        int(limit_n),
        meta=meta_agg,
    )

    candidates = local_top.compute()

    if candidates.shape[0] == 0:
        return cudf.DataFrame(
            {
                "l_orderkey": cudf.Series(dtype="int64"),
                "revenue": cudf.Series(dtype="float64"),
                "o_orderdate": cudf.Series(dtype="datetime64[s]"),
                "o_shippriority": cudf.Series(dtype="int64"),
            }
        )

    candidates = candidates.sort_values(
        ["revenue", "o_orderdate_day"],
        ascending=[False, True],
    ).head(limit_n)

    candidates["o_orderdate"] = (
        candidates["o_orderdate_day"].astype("int64") * 86400
    ).astype("datetime64[s]")

    return candidates[
        ["l_orderkey", "revenue", "o_orderdate", "o_shippriority"]
    ].reset_index(drop=True)
