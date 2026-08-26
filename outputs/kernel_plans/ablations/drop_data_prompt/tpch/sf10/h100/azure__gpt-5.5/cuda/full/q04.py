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
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <limits>

#define BLOCK_SIZE 256

__global__ void q4_mark_late_orders_kernel(
    const int64_t* __restrict__ l_orderkey,
    const int32_t* __restrict__ l_commitdate_days,
    const int32_t* __restrict__ l_receiptdate_days,
    uint8_t* __restrict__ late_order_flags,
    int64_t flag_len,
    int64_t n_lineitem
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_lineitem) {
        return;
    }

    int32_t commit_day = l_commitdate_days[idx];
    int32_t receipt_day = l_receiptdate_days[idx];

    if (commit_day < receipt_day) {
        int64_t key = l_orderkey[idx];
        if (key >= 0 && key < flag_len) {
            late_order_flags[key] = static_cast<uint8_t>(1);
        }
    }
}

__global__ void q4_count_orders_kernel(
    const int64_t* __restrict__ o_orderkey,
    const int32_t* __restrict__ o_orderdate_days,
    const int32_t* __restrict__ o_orderpriority_codes,
    const uint8_t* __restrict__ late_order_flags,
    int64_t flag_len,
    int32_t date_lo_days,
    int32_t date_hi_days,
    int64_t n_orders,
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
            if (key >= 0 && key < flag_len && late_order_flags[key] != static_cast<uint8_t>(0)) {
                int32_t prio = o_orderpriority_codes[idx];
                if (prio >= 0 && static_cast<int64_t>(prio) < num_priorities) {
                    atomicAdd(&sh_counts[prio], 1ULL);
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

torch::Tensor q4_bitmap_launcher(
    torch::Tensor o_orderkey,
    torch::Tensor o_orderdate_days,
    torch::Tensor o_orderpriority_codes,
    torch::Tensor l_orderkey,
    torch::Tensor l_commitdate_days,
    torch::Tensor l_receiptdate_days,
    int32_t date_lo_days,
    int32_t date_hi_days,
    int64_t num_priorities
) {
    TORCH_CHECK(o_orderkey.scalar_type() == torch::kInt64, "o_orderkey must be int64");
    TORCH_CHECK(o_orderdate_days.scalar_type() == torch::kInt32, "o_orderdate_days must be int32");
    TORCH_CHECK(o_orderpriority_codes.scalar_type() == torch::kInt32, "o_orderpriority_codes must be int32");
    TORCH_CHECK(l_orderkey.scalar_type() == torch::kInt64, "l_orderkey must be int64");
    TORCH_CHECK(l_commitdate_days.scalar_type() == torch::kInt32, "l_commitdate_days must be int32");
    TORCH_CHECK(l_receiptdate_days.scalar_type() == torch::kInt32, "l_receiptdate_days must be int32");
    TORCH_CHECK(num_priorities >= 0, "num_priorities must be non-negative");

    if (!o_orderkey.is_cuda()) o_orderkey = o_orderkey.to(torch::kCUDA);
    if (!o_orderdate_days.is_cuda()) o_orderdate_days = o_orderdate_days.to(torch::kCUDA);
    if (!o_orderpriority_codes.is_cuda()) o_orderpriority_codes = o_orderpriority_codes.to(torch::kCUDA);
    if (!l_orderkey.is_cuda()) l_orderkey = l_orderkey.to(torch::kCUDA);
    if (!l_commitdate_days.is_cuda()) l_commitdate_days = l_commitdate_days.to(torch::kCUDA);
    if (!l_receiptdate_days.is_cuda()) l_receiptdate_days = l_receiptdate_days.to(torch::kCUDA);

    o_orderkey = o_orderkey.contiguous();
    o_orderdate_days = o_orderdate_days.contiguous();
    o_orderpriority_codes = o_orderpriority_codes.contiguous();
    l_orderkey = l_orderkey.contiguous();
    l_commitdate_days = l_commitdate_days.contiguous();
    l_receiptdate_days = l_receiptdate_days.contiguous();

    int64_t n_orders = o_orderkey.numel();
    int64_t n_lineitem = l_orderkey.numel();

    TORCH_CHECK(o_orderdate_days.numel() == n_orders, "orders date length mismatch");
    TORCH_CHECK(o_orderpriority_codes.numel() == n_orders, "orders priority length mismatch");
    TORCH_CHECK(l_commitdate_days.numel() == n_lineitem, "lineitem commitdate length mismatch");
    TORCH_CHECK(l_receiptdate_days.numel() == n_lineitem, "lineitem receiptdate length mismatch");

    auto counts = torch::zeros(
        {num_priorities},
        torch::TensorOptions().device(o_orderkey.device()).dtype(torch::kInt64)
    );

    if (num_priorities == 0 || n_orders == 0 || n_lineitem == 0) {
        return counts;
    }

    int64_t max_key = l_orderkey.max().item<int64_t>();
    if (max_key < 0) {
        return counts;
    }
    TORCH_CHECK(max_key < std::numeric_limits<int64_t>::max() - 1, "l_orderkey max is too large");

    int64_t flag_len = max_key + 1;
    auto flags = torch::zeros(
        {flag_len},
        torch::TensorOptions().device(l_orderkey.device()).dtype(torch::kUInt8)
    );

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    int blocks_l = static_cast<int>((n_lineitem + BLOCK_SIZE - 1) / BLOCK_SIZE);
    q4_mark_late_orders_kernel<<<blocks_l, BLOCK_SIZE, 0, stream>>>(
        l_orderkey.data_ptr<int64_t>(),
        l_commitdate_days.data_ptr<int32_t>(),
        l_receiptdate_days.data_ptr<int32_t>(),
        flags.data_ptr<uint8_t>(),
        flag_len,
        n_lineitem
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    int blocks_o = static_cast<int>((n_orders + BLOCK_SIZE - 1) / BLOCK_SIZE);
    size_t shmem_bytes = static_cast<size_t>(num_priorities) * sizeof(unsigned long long);
    q4_count_orders_kernel<<<blocks_o, BLOCK_SIZE, shmem_bytes, stream>>>(
        o_orderkey.data_ptr<int64_t>(),
        o_orderdate_days.data_ptr<int32_t>(),
        o_orderpriority_codes.data_ptr<int32_t>(),
        flags.data_ptr<uint8_t>(),
        flag_len,
        date_lo_days,
        date_hi_days,
        n_orders,
        num_priorities,
        counts.data_ptr<int64_t>()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return counts;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q4_bitmap_launcher", &q4_bitmap_launcher, "TPC-H Q4 EXISTS/group count using fused CUDA bitmap kernels");
}
'''


def _load_cuda() -> Any:
    """Compile the CUDA extension from the in-module .cu source on disk.

    The hot path kernels live in CUDA/C++ and are JIT-compiled by PyTorch's
    extension loader.  H100 uses sm_90.  The Python side only writes the source
    and imports the resulting module.
    """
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


def _to_torch_i64(series: cudf.Series) -> torch.Tensor:
    """Convert a cuDF numeric column to a CUDA int64 Torch tensor without CPU materialization."""
    return torch.as_tensor(series.to_cupy(), dtype=torch.int64)


def _to_torch_i32(series: cudf.Series) -> torch.Tensor:
    """Convert a cuDF numeric column to a CUDA int32 Torch tensor without CPU materialization."""
    return torch.as_tensor(series.to_cupy(), dtype=torch.int32)


def _datetime_days_i32(series: cudf.Series) -> torch.Tensor:
    """Convert cuDF datetime64[s] to int32 epoch-day Torch tensor on GPU.

    cuDF performs the timestamp-to-integer cast/divide on GPU, then Torch views
    the CuPy buffer.  This matches the reference's date semantics exactly.
    """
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
) -> torch.Tensor:
    """Run the Q4 hot path in CUDA and return counts by priority code.

    CUDA builds a compact byte bitmap of orderkeys having at least one late
    lineitem, then scans orders once to apply the date predicate, bitmap EXISTS
    test, and small-group count.  This replaces Torch unique/isin/bincount with
    coalesced fused scans and avoids large temporary filtered tensors.
    """
    return _EXT.q4_bitmap_launcher(
        o_orderkey,
        o_orderdate_days,
        o_orderpriority_codes,
        l_orderkey,
        l_commitdate_days,
        l_receiptdate_days,
        int(date_lo_days),
        int(date_hi_days),
        int(num_priorities),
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
        FROM orders
        WHERE o_orderdate >= CAST('1993-07-01' AS date)
          AND o_orderdate < CAST('1993-10-01' AS date)
          AND EXISTS (
              SELECT *
              FROM lineitem
              WHERE l_orderkey = o_orderkey
                AND l_commitdate < l_receiptdate)
        GROUP BY o_orderpriority
        ORDER BY o_orderpriority;

    Description:
        TPC-H Q4. cuDF handles string categorical encoding and final tiny result
        construction/sorting.  The bulk memory-bound work runs in hand-written
        CUDA: one pass over lineitem marks orderkeys with late lineitems in a
        GPU bitmap, and one pass over orders applies the date predicate plus
        EXISTS lookup and accumulates per-priority counts.  This avoids the
        reference Torch unique/isin intermediates and reduces hot-path passes
        and temporary allocation.

    Params:
        tables: Mapping containing cuDF DataFrames "orders" and "lineitem".
        date_lo (str): Inclusive lower bound for o_orderdate.
        date_hi (str): Exclusive upper bound for o_orderdate.
    """
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    date_lo_days = int(pd.to_datetime(date_lo).timestamp() // 86400)
    date_hi_days = int(pd.to_datetime(date_hi).timestamp() // 86400)

    priority_cat = df_orders["o_orderpriority"].astype("category")
    priority_codes = priority_cat.cat.codes.astype("int32")
    priority_categories = priority_cat.cat.categories.to_pandas().tolist()
    num_priorities = len(priority_categories)

    o_orderkey_t = _to_torch_i64(df_orders["o_orderkey"])
    o_orderdate_days_t = _datetime_days_i32(df_orders["o_orderdate"])
    o_priority_codes_t = _to_torch_i32(priority_codes)

    l_orderkey_t = _to_torch_i64(df_lineitem["l_orderkey"])
    l_commitdate_days_t = _datetime_days_i32(df_lineitem["l_commitdate"])
    l_receiptdate_days_t = _datetime_days_i32(df_lineitem["l_receiptdate"])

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
    )

    counts_host = counts_t.cpu().tolist()
    out_priorities: list[str] = []
    out_counts: list[int] = []
    for i, count in enumerate(counts_host):
        if int(count) > 0:
            out_priorities.append(priority_categories[i])
            out_counts.append(int(count))

    result = cudf.DataFrame(
        {
            "o_orderpriority": cudf.Series(out_priorities, dtype="object"),
            "order_count": cudf.Series(out_counts, dtype="int64"),
        }
    )
    return result.sort_values("o_orderpriority").reset_index(drop=True)
