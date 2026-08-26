import os
import tempfile
from typing import Any

import cudf
import pandas as pd
import torch
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cstdint>

#define BLOCK_SIZE 1024

__global__ void q4_mark_late_orders_kernel(
    const int64_t* __restrict__ l_orderkey,
    const int32_t* __restrict__ l_commitdate_days,
    const int32_t* __restrict__ l_receiptdate_days,
    int32_t* __restrict__ marker,
    int64_t n_lineitem,
    int64_t marker_size
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_lineitem) {
        return;
    }

    int32_t commit_day = l_commitdate_days[idx];
    int32_t receipt_day = l_receiptdate_days[idx];

    if (commit_day < receipt_day) {
        int64_t key = l_orderkey[idx];
        if (key >= 0 && key < marker_size) {
            marker[key] = 1;
        }
    }
}

__global__ void q4_count_orders_kernel(
    const int64_t* __restrict__ o_orderkey,
    const int32_t* __restrict__ o_orderdate_days,
    const int32_t* __restrict__ o_priority_codes,
    const int32_t* __restrict__ marker,
    int64_t n_orders,
    int64_t marker_size,
    int32_t date_lo_days,
    int32_t date_hi_days,
    int64_t num_priorities,
    int64_t* __restrict__ out_counts
) {
    extern __shared__ unsigned long long sh_counts[];

    for (int64_t p = threadIdx.x; p < num_priorities; p += blockDim.x) {
        sh_counts[p] = 0ULL;
    }
    __syncthreads();

    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_orders) {
        int32_t od = o_orderdate_days[idx];

        if (od >= date_lo_days && od < date_hi_days) {
            int64_t key = o_orderkey[idx];

            if (key >= 0 && key < marker_size && marker[key] != 0) {
                int32_t p = o_priority_codes[idx];

                if (p >= 0 && static_cast<int64_t>(p) < num_priorities) {
                    atomicAdd(&sh_counts[p], 1ULL);
                }
            }
        }
    }

    __syncthreads();

    for (int64_t p = threadIdx.x; p < num_priorities; p += blockDim.x) {
        unsigned long long v = sh_counts[p];
        if (v != 0ULL) {
            atomicAdd(reinterpret_cast<unsigned long long*>(&out_counts[p]), v);
        }
    }
}

torch::Tensor q4_launcher(
    torch::Tensor o_orderkey,
    torch::Tensor o_orderdate_days,
    torch::Tensor o_priority_codes,
    torch::Tensor l_orderkey,
    torch::Tensor l_commitdate_days,
    torch::Tensor l_receiptdate_days,
    int32_t date_lo_days,
    int32_t date_hi_days,
    int64_t num_priorities,
    int64_t marker_size
) {
    TORCH_CHECK(o_orderkey.is_cuda(), "o_orderkey must be a CUDA tensor");
    TORCH_CHECK(o_orderdate_days.is_cuda(), "o_orderdate_days must be a CUDA tensor");
    TORCH_CHECK(o_priority_codes.is_cuda(), "o_priority_codes must be a CUDA tensor");
    TORCH_CHECK(l_orderkey.is_cuda(), "l_orderkey must be a CUDA tensor");
    TORCH_CHECK(l_commitdate_days.is_cuda(), "l_commitdate_days must be a CUDA tensor");
    TORCH_CHECK(l_receiptdate_days.is_cuda(), "l_receiptdate_days must be a CUDA tensor");

    TORCH_CHECK(o_orderkey.scalar_type() == torch::kInt64, "o_orderkey must be int64");
    TORCH_CHECK(o_orderdate_days.scalar_type() == torch::kInt32, "o_orderdate_days must be int32");
    TORCH_CHECK(o_priority_codes.scalar_type() == torch::kInt32, "o_priority_codes must be int32");
    TORCH_CHECK(l_orderkey.scalar_type() == torch::kInt64, "l_orderkey must be int64");
    TORCH_CHECK(l_commitdate_days.scalar_type() == torch::kInt32, "l_commitdate_days must be int32");
    TORCH_CHECK(l_receiptdate_days.scalar_type() == torch::kInt32, "l_receiptdate_days must be int32");

    TORCH_CHECK(o_orderkey.dim() == 1, "o_orderkey must be 1-D");
    TORCH_CHECK(o_orderdate_days.dim() == 1, "o_orderdate_days must be 1-D");
    TORCH_CHECK(o_priority_codes.dim() == 1, "o_priority_codes must be 1-D");
    TORCH_CHECK(l_orderkey.dim() == 1, "l_orderkey must be 1-D");
    TORCH_CHECK(l_commitdate_days.dim() == 1, "l_commitdate_days must be 1-D");
    TORCH_CHECK(l_receiptdate_days.dim() == 1, "l_receiptdate_days must be 1-D");

    TORCH_CHECK(o_orderkey.numel() == o_orderdate_days.numel(), "orders tensor length mismatch");
    TORCH_CHECK(o_orderkey.numel() == o_priority_codes.numel(), "orders tensor length mismatch");
    TORCH_CHECK(l_orderkey.numel() == l_commitdate_days.numel(), "lineitem tensor length mismatch");
    TORCH_CHECK(l_orderkey.numel() == l_receiptdate_days.numel(), "lineitem tensor length mismatch");
    TORCH_CHECK(num_priorities >= 0, "num_priorities must be non-negative");
    TORCH_CHECK(marker_size > 0, "marker_size must be positive");

    TORCH_CHECK(o_orderkey.get_device() == o_orderdate_days.get_device(), "orders tensors must be on same device");
    TORCH_CHECK(o_orderkey.get_device() == o_priority_codes.get_device(), "orders tensors must be on same device");
    TORCH_CHECK(o_orderkey.get_device() == l_orderkey.get_device(), "orders and lineitem tensors must be on same device");
    TORCH_CHECK(o_orderkey.get_device() == l_commitdate_days.get_device(), "lineitem tensors must be on same device");
    TORCH_CHECK(o_orderkey.get_device() == l_receiptdate_days.get_device(), "lineitem tensors must be on same device");

    const at::cuda::CUDAGuard device_guard(o_orderkey.device());

    o_orderkey = o_orderkey.contiguous();
    o_orderdate_days = o_orderdate_days.contiguous();
    o_priority_codes = o_priority_codes.contiguous();
    l_orderkey = l_orderkey.contiguous();
    l_commitdate_days = l_commitdate_days.contiguous();
    l_receiptdate_days = l_receiptdate_days.contiguous();

    int64_t n_orders = o_orderkey.numel();
    int64_t n_lineitem = l_orderkey.numel();

    auto marker_options = torch::TensorOptions().dtype(torch::kInt32).device(o_orderkey.device());
    auto count_options = torch::TensorOptions().dtype(torch::kInt64).device(o_orderkey.device());

    torch::Tensor marker = torch::empty({marker_size}, marker_options);
    torch::Tensor out_counts = torch::empty({num_priorities}, count_options);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    C10_CUDA_CHECK(cudaMemsetAsync(
        marker.data_ptr<int32_t>(),
        0,
        static_cast<size_t>(marker_size) * sizeof(int32_t),
        stream
    ));

    if (num_priorities > 0) {
        C10_CUDA_CHECK(cudaMemsetAsync(
            out_counts.data_ptr<int64_t>(),
            0,
            static_cast<size_t>(num_priorities) * sizeof(int64_t),
            stream
        ));
    }

    if (n_lineitem > 0) {
        int blocks_line = static_cast<int>((n_lineitem + BLOCK_SIZE - 1) / BLOCK_SIZE);
        q4_mark_late_orders_kernel<<<blocks_line, BLOCK_SIZE, 0, stream>>>(
            l_orderkey.data_ptr<int64_t>(),
            l_commitdate_days.data_ptr<int32_t>(),
            l_receiptdate_days.data_ptr<int32_t>(),
            marker.data_ptr<int32_t>(),
            n_lineitem,
            marker_size
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    if (n_orders > 0 && num_priorities > 0) {
        int blocks_orders = static_cast<int>((n_orders + BLOCK_SIZE - 1) / BLOCK_SIZE);
        size_t shared_bytes = static_cast<size_t>(num_priorities) * sizeof(unsigned long long);
        q4_count_orders_kernel<<<blocks_orders, BLOCK_SIZE, shared_bytes, stream>>>(
            o_orderkey.data_ptr<int64_t>(),
            o_orderdate_days.data_ptr<int32_t>(),
            o_priority_codes.data_ptr<int32_t>(),
            marker.data_ptr<int32_t>(),
            n_orders,
            marker_size,
            date_lo_days,
            date_hi_days,
            num_priorities,
            out_counts.data_ptr<int64_t>()
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return out_counts;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q4_launcher", &q4_launcher, "TPC-H Q4 late-order priority counts (CUDA)");
}
'''


def _load_cuda() -> Any:
    """Compile the CUDA extension from the embedded .cu source at import time."""
    tmpdir = tempfile.mkdtemp(prefix="q4_cuda_")
    cu_path = os.path.join(tmpdir, "_q4_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)

    return load(
        name="q4_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


_EXT = _load_cuda()


def _series_to_torch_int64(series: cudf.Series) -> torch.Tensor:
    """Convert a cuDF numeric column to a CUDA int64 torch tensor without CPU materialization."""
    return torch.as_tensor(series.to_cupy(), dtype=torch.int64)


def _series_to_torch_int32(series: cudf.Series) -> torch.Tensor:
    """Convert a cuDF numeric column to a CUDA int32 torch tensor without CPU materialization."""
    return torch.as_tensor(series.to_cupy(), dtype=torch.int32)


def _datetime_days_to_torch(series: cudf.Series) -> torch.Tensor:
    """Convert cuDF datetime64[s] to int32 epoch-day CUDA tensor, matching the reference semantics."""
    return torch.as_tensor(((series.astype("int64") // 86400).astype("int32")).to_cupy(), dtype=torch.int32)


def _query_core(
    o_orderkey: torch.Tensor,
    o_orderdate_days: torch.Tensor,
    o_orderpriority_codes: torch.Tensor,
    l_orderkey: torch.Tensor,
    l_commitdate_days: torch.Tensor,
    l_receiptdate_days: torch.Tensor,
    date_lo_days: int,
    date_hi_days: int,
    num_priorities: int,
    marker_size: int,
) -> torch.Tensor:
    """
    Run the hot path on GPU with custom CUDA.

    The first CUDA kernel scans lineitem once and marks orderkeys having at least one
    row with l_commitdate < l_receiptdate.  The second CUDA kernel scans orders once,
    applies the date predicate and marker lookup, then aggregates counts into the
    small priority-code domain using shared-memory block accumulation and global
    atomics only per block/group.  This avoids torch.unique/torch.isin temporary
    materialization and replaces several eager tensor passes with two coalesced scans.
    """
    return _EXT.q4_launcher(
        o_orderkey,
        o_orderdate_days,
        o_orderpriority_codes,
        l_orderkey,
        l_commitdate_days,
        l_receiptdate_days,
        int(date_lo_days),
        int(date_hi_days),
        int(num_priorities),
        int(marker_size),
    )


def run_query(
    tables: dict[str, cudf.DataFrame],
    date_lo: str = "1993-07-01",
    date_hi: str = "1993-10-01",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            o_orderpriority,
            count(*) AS order_count
        FROM
            orders
        WHERE
            o_orderdate >= CAST('1993-07-01' AS date)
            AND o_orderdate < CAST('1993-10-01' AS date)
            AND EXISTS (
                SELECT *
                FROM lineitem
                WHERE l_orderkey = o_orderkey
                  AND l_commitdate < l_receiptdate)
        GROUP BY
            o_orderpriority
        ORDER BY
            o_orderpriority;

    Description:
        TPC-H Q4. cuDF is used for table access, datetime-to-epoch-day conversion,
        and categorical encoding of the small string priority column.  The bulk
        EXISTS and GROUP BY hot path runs in custom CUDA: one fused lineitem scan
        builds an orderkey marker for late lineitems, and one fused orders scan
        filters by date, probes that marker, and counts per priority.  This is
        faster than the reference eager Torch plan because it avoids torch.unique,
        torch.isin, boolean compaction temporaries, and multiple large intermediate
        tensors over the 60M-row lineitem and 15M-row orders tables.

    Params:
        tables (dict[str, cudf.DataFrame]): Input TPC-H tables containing
            "orders" and "lineitem".
        date_lo (str): Inclusive lower bound for o_orderdate.
        date_hi (str): Exclusive upper bound for o_orderdate.
    """
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    date_lo_days = int(pd.to_datetime(date_lo).timestamp() // 86400)
    date_hi_days = int(pd.to_datetime(date_hi).timestamp() // 86400)

    priority_cat = df_orders["o_orderpriority"].astype("category")
    priority_codes = priority_cat.cat.codes
    priority_categories = priority_cat.cat.categories.to_pandas().tolist()
    num_priorities = len(priority_categories)

    o_orderkey_t = _series_to_torch_int64(df_orders["o_orderkey"])
    o_orderdate_days_t = _datetime_days_to_torch(df_orders["o_orderdate"])
    o_priority_codes_t = _series_to_torch_int32(priority_codes)

    l_orderkey_t = _series_to_torch_int64(df_lineitem["l_orderkey"])
    l_commitdate_days_t = _datetime_days_to_torch(df_lineitem["l_commitdate"])
    l_receiptdate_days_t = _datetime_days_to_torch(df_lineitem["l_receiptdate"])

    max_orderkey = int(df_orders["o_orderkey"].max())
    marker_size = max_orderkey + 1

    counts_t = _query_core(
        o_orderkey_t,
        o_orderdate_days_t,
        o_priority_codes_t,
        l_orderkey_t,
        l_commitdate_days_t,
        l_receiptdate_days_t,
        date_lo_days,
        date_hi_days,
        num_priorities,
        marker_size,
    )

    counts_host = [int(x) for x in counts_t.cpu().tolist()]
    rows = [
        (str(priority_categories[i]), counts_host[i])
        for i in range(num_priorities)
        if counts_host[i] != 0
    ]
    rows.sort(key=lambda x: x[0])

    result = cudf.DataFrame(
        {
            "o_orderpriority": cudf.Series([r[0] for r in rows], dtype="object"),
            "order_count": cudf.Series([r[1] for r in rows], dtype="int64"),
        }
    )
    return result.reset_index(drop=True)
