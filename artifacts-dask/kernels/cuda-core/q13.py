from __future__ import annotations

import os
import re
import tempfile
from typing import Any

import torch
import cudf
import dask_cudf
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <climits>
#include <vector>

#define BLOCK_SIZE 1024

__global__ void max_reduce_i64_kernel(
    const int64_t* __restrict__ x,
    int64_t* __restrict__ partial,
    int64_t n
) {
    __shared__ int64_t smem[BLOCK_SIZE];

    int tid = threadIdx.x;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;
    int64_t v = LLONG_MIN;
    if (idx < n) {
        v = x[idx];
    }
    smem[tid] = v;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            int64_t other = smem[tid + stride];
            if (other > smem[tid]) {
                smem[tid] = other;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        partial[blockIdx.x] = smem[0];
    }
}

__global__ void count_hist_i64_kernel(
    const int64_t* __restrict__ x,
    int64_t* __restrict__ hist,
    int64_t n,
    int64_t hist_size
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;

    for (int64_t i = idx; i < n; i += stride) {
        int64_t key = x[i];
        if (key >= 0 && key < hist_size) {
            atomicAdd(reinterpret_cast<unsigned long long*>(&hist[key]), 1ULL);
        }
    }
}

__global__ void block_flag_prefix_kernel(
    const int64_t* __restrict__ hist,
    int32_t* __restrict__ local_prefix,
    int32_t* __restrict__ block_counts,
    int64_t hist_size
) {
    __shared__ int32_t scan[BLOCK_SIZE];

    int tid = threadIdx.x;
    int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;
    int32_t flag = (gid < hist_size && hist[gid] != 0) ? 1 : 0;

    scan[tid] = flag;
    __syncthreads();

    for (int offset = 1; offset < blockDim.x; offset <<= 1) {
        int32_t val = 0;
        if (tid >= offset) {
            val = scan[tid - offset];
        }
        __syncthreads();
        scan[tid] += val;
        __syncthreads();
    }

    if (gid < hist_size) {
        local_prefix[gid] = scan[tid] - flag;
    }

    if (tid == blockDim.x - 1) {
        block_counts[blockIdx.x] = scan[tid];
    }
}

__global__ void fill_compact_kernel(
    const int64_t* __restrict__ hist,
    const int32_t* __restrict__ local_prefix,
    const int32_t* __restrict__ block_offsets,
    int64_t* __restrict__ keys,
    int64_t* __restrict__ counts,
    int64_t hist_size
) {
    int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid < hist_size) {
        int64_t c = hist[gid];
        if (c != 0) {
            int32_t pos = block_offsets[blockIdx.x] + local_prefix[gid];
            keys[pos] = gid;
            counts[pos] = c;
        }
    }
}

static int64_t reduce_max_i64(torch::Tensor input, cudaStream_t stream) {
    int64_t n = input.numel();
    torch::Tensor cur = input;
    int64_t cur_n = n;

    while (cur_n > 1) {
        int blocks = static_cast<int>((cur_n + BLOCK_SIZE - 1) / BLOCK_SIZE);
        auto partial = torch::empty({blocks}, input.options());
        max_reduce_i64_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
            cur.data_ptr<int64_t>(),
            partial.data_ptr<int64_t>(),
            cur_n
        );
        TORCH_CHECK(cudaGetLastError() == cudaSuccess, "max_reduce_i64_kernel launch failed");
        cur = partial;
        cur_n = blocks;
    }

    int64_t max_host = LLONG_MIN;
    TORCH_CHECK(
        cudaMemcpyAsync(&max_host, cur.data_ptr<int64_t>(), sizeof(int64_t),
                        cudaMemcpyDeviceToHost, stream) == cudaSuccess,
        "cudaMemcpyAsync max to host failed"
    );
    TORCH_CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "stream sync after max failed");
    return max_host;
}

std::vector<torch::Tensor> int64_unique_count_launcher(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(input.scalar_type() == torch::kInt64, "input must be int64");
    input = input.contiguous();

    const int64_t n = input.numel();
    auto opts_i64 = input.options();
    if (n == 0) {
        return {
            torch::empty({0}, opts_i64),
            torch::empty({0}, opts_i64)
        };
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int64_t max_key = reduce_max_i64(input, stream);
    TORCH_CHECK(max_key >= 0, "histogram unique/count expects non-negative keys");

    const int64_t hist_size = max_key + 1;
    TORCH_CHECK(hist_size > 0, "invalid histogram size");
    TORCH_CHECK(hist_size <= static_cast<int64_t>(INT_MAX), "key range too large for compact scan");

    auto hist = torch::zeros({hist_size}, opts_i64);

    int count_blocks = static_cast<int>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    if (count_blocks > 65535) {
        count_blocks = 65535;
    }
    count_hist_i64_kernel<<<count_blocks, BLOCK_SIZE, 0, stream>>>(
        input.data_ptr<int64_t>(),
        hist.data_ptr<int64_t>(),
        n,
        hist_size
    );
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "count_hist_i64_kernel launch failed");

    const int hist_blocks = static_cast<int>((hist_size + BLOCK_SIZE - 1) / BLOCK_SIZE);
    auto opts_i32 = input.options().dtype(torch::kInt32);
    auto local_prefix = torch::empty({hist_size}, opts_i32);
    auto block_counts = torch::empty({hist_blocks}, opts_i32);

    block_flag_prefix_kernel<<<hist_blocks, BLOCK_SIZE, 0, stream>>>(
        hist.data_ptr<int64_t>(),
        local_prefix.data_ptr<int32_t>(),
        block_counts.data_ptr<int32_t>(),
        hist_size
    );
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "block_flag_prefix_kernel launch failed");

    std::vector<int32_t> block_counts_h(hist_blocks);
    TORCH_CHECK(
        cudaMemcpyAsync(block_counts_h.data(), block_counts.data_ptr<int32_t>(),
                        static_cast<size_t>(hist_blocks) * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, stream) == cudaSuccess,
        "cudaMemcpyAsync block counts to host failed"
    );
    TORCH_CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "stream sync after block counts failed");

    std::vector<int32_t> block_offsets_h(hist_blocks);
    int64_t nnz = 0;
    for (int i = 0; i < hist_blocks; ++i) {
        block_offsets_h[i] = static_cast<int32_t>(nnz);
        nnz += static_cast<int64_t>(block_counts_h[i]);
    }
    TORCH_CHECK(nnz <= static_cast<int64_t>(INT_MAX), "too many unique keys for int32 offsets");

    auto block_offsets = torch::empty({hist_blocks}, opts_i32);
    TORCH_CHECK(
        cudaMemcpyAsync(block_offsets.data_ptr<int32_t>(), block_offsets_h.data(),
                        static_cast<size_t>(hist_blocks) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream) == cudaSuccess,
        "cudaMemcpyAsync block offsets to device failed"
    );
    TORCH_CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "stream sync after block offsets failed");

    auto keys = torch::empty({nnz}, opts_i64);
    auto counts = torch::empty({nnz}, opts_i64);

    fill_compact_kernel<<<hist_blocks, BLOCK_SIZE, 0, stream>>>(
        hist.data_ptr<int64_t>(),
        local_prefix.data_ptr<int32_t>(),
        block_offsets.data_ptr<int32_t>(),
        keys.data_ptr<int64_t>(),
        counts.data_ptr<int64_t>(),
        hist_size
    );
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "fill_compact_kernel launch failed");

    return {keys, counts};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "int64_unique_count_launcher",
        &int64_unique_count_launcher,
        "Non-negative int64 unique/count via CUDA histogram and compact"
    );
}
'''


_EXT: Any | None = None


def _load_cuda() -> Any:
    """Compile the CUDA extension from the embedded source on the local worker."""
    tmpdir = tempfile.mkdtemp(prefix="q13_cuda_")
    cu_path = os.path.join(tmpdir, "_q13_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q13_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )


def _get_ext() -> Any:
    """Lazy-load the compiled CUDA extension; only compiled kernels are cached."""
    global _EXT
    if _EXT is None:
        _EXT = _load_cuda()
    return _EXT


def _launch_unique_count_i64(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Run on GPU tensors using a CUDA histogram for non-negative int64 keys.

    This replaces torch.unique/scatter_add with one coalesced pass over input keys,
    an int64 histogram in device memory, and a compact pass over the bounded key
    range. For TPC-H Q13 keys this avoids the sort-heavy Torch unique hot path.
    """
    outs = _get_ext().int64_unique_count_launcher(x)
    return outs[0], outs[1]


def _query_core_agg(
    o_custkey: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    GPU tensor core for partition-local order counts.

    Runs inside each dask-cuDF partition after cudf-to-torch conversion. The CUDA
    extension computes unique customer keys and counts with a bounded histogram,
    which is faster than sorting-based torch.unique for non-negative TPC-H keys.
    """
    if o_custkey.numel() == 0:
        return (
            o_custkey,
            torch.empty((0,), dtype=torch.int64, device=o_custkey.device),
        )

    return _launch_unique_count_i64(o_custkey)


def _process_partition_agg(
    df_part: cudf.DataFrame,
) -> cudf.DataFrame:
    keys, counts = _query_core_agg(
        torch.as_tensor(df_part["o_custkey"].to_cupy(), dtype=torch.int64),
    )
    return cudf.DataFrame(
        {
            "c_custkey": cudf.Series(keys),
            "order_count": cudf.Series(counts),
        }
    )


def _query_core_final(
    c_count: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    GPU tensor core for partition-local customer-count distribution.

    Runs after the dask-cuDF customer left join has materialized per-customer counts.
    The same CUDA histogram/count primitive groups non-negative order-count values
    with fewer tensor temporaries than torch.unique plus scatter_add.
    """
    if c_count.numel() == 0:
        return (
            c_count,
            torch.empty((0,), dtype=torch.int64, device=c_count.device),
        )

    return _launch_unique_count_i64(c_count)


def _process_partition_final(
    df_part: cudf.DataFrame,
) -> cudf.DataFrame:
    keys, custdist = _query_core_final(
        torch.as_tensor(df_part["c_count"].to_cupy(), dtype=torch.int64),
    )
    return cudf.DataFrame(
        {
            "c_count": cudf.Series(keys),
            "custdist": cudf.Series(custdist),
        }
    )


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    comment_word_1: str = "special",
    comment_word_2: str = "requests",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            c_count,
            count(*) AS custdist
        FROM (
            SELECT
                c_custkey,
                count(o_orderkey)
            FROM
                customer
            LEFT OUTER JOIN orders
                ON c_custkey = o_custkey
               AND o_comment NOT LIKE '%special%requests%'
            GROUP BY
                c_custkey
        ) AS c_orders (c_custkey, c_count)
        GROUP BY
            c_count
        ORDER BY
            custdist DESC,
            c_count DESC;

    Description:
        Implements TPC-H Q13-style customer order distribution. Orders whose comments
        contain `special` followed later by `requests` are excluded before aggregation.
        The remaining orders are counted per customer using partition-local Torch
        groupby partials and a global dask-cudf reduction. The result is left-joined
        to all customers so customers with zero qualifying orders are preserved.
        A second Torch partition-local groupby computes the distribution of customers
        by order count, followed by a global dask-cudf reduction and final ordering.

    Params:
        comment_word_1 (str): first LIKE literal, default "special".
        comment_word_2 (str): second LIKE literal, default "requests".
    """
    df_customer = tables["customer"][["c_custkey"]]
    df_orders = tables["orders"]

    comment_regex = f"{re.escape(comment_word_1)}.*{re.escape(comment_word_2)}"

    df_orders_filtered = df_orders[
        ~df_orders["o_comment"].str.contains(comment_regex, regex=True, na=True)
    ][["o_custkey"]]

    meta_order_counts = cudf.DataFrame(
        {
            "c_custkey": cudf.Series(dtype="int64"),
            "order_count": cudf.Series(dtype="int64"),
        }
    )

    partial_order_counts = df_orders_filtered.map_partitions(
        _process_partition_agg,
        meta=meta_order_counts,
    )

    order_counts = (
        partial_order_counts.groupby("c_custkey")["order_count"]
        .sum()
        .reset_index()
    )

    joined = df_customer.merge(order_counts, on="c_custkey", how="left")
    joined = joined.assign(
        c_count=joined["order_count"].fillna(0).astype("int64")
    )[["c_count"]]

    meta_dist = cudf.DataFrame(
        {
            "c_count": cudf.Series(dtype="int64"),
            "custdist": cudf.Series(dtype="int64"),
        }
    )

    partial_dist = joined.map_partitions(
        _process_partition_final,
        meta=meta_dist,
    )

    result = (
        partial_dist.groupby("c_count")["custdist"]
        .sum()
        .reset_index()
        .compute()
    )

    result = result.sort_values(
        by=["custdist", "c_count"],
        ascending=[False, False],
    ).reset_index(drop=True)

    return result
