import os
import tempfile
from typing import Any

import cupy as cp
import cudf
import dask_cudf
import pandas as pd
import torch
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cstdint>

#define BLOCK_SIZE 1024
#define NUM_PRIORITIES 5

__device__ __forceinline__ void reduce_and_add_u64(
    unsigned long long value,
    unsigned long long* __restrict__ out_ptr,
    unsigned long long* __restrict__ scratch
) {
    int tid = threadIdx.x;
    scratch[tid] = value;
    __syncthreads();

    #pragma unroll
    for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            scratch[tid] += scratch[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0 && scratch[0] != 0ULL) {
        atomicAdd(out_ptr, scratch[0]);
    }
    __syncthreads();
}

__global__ void q4_count_priorities_kernel(
    const int16_t* __restrict__ codes,
    int64_t n_elements,
    unsigned long long* __restrict__ out_counts
) {
    __shared__ unsigned long long scratch[BLOCK_SIZE];

    unsigned long long c0 = 0ULL;
    unsigned long long c1 = 0ULL;
    unsigned long long c2 = 0ULL;
    unsigned long long c3 = 0ULL;
    unsigned long long c4 = 0ULL;

    int64_t stride = static_cast<int64_t>(blockDim.x) * static_cast<int64_t>(gridDim.x);
    int64_t idx = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x)
                + static_cast<int64_t>(threadIdx.x);

    for (; idx < n_elements; idx += stride) {
        int16_t code = codes[idx];
        if (code == 0) {
            c0 += 1ULL;
        } else if (code == 1) {
            c1 += 1ULL;
        } else if (code == 2) {
            c2 += 1ULL;
        } else if (code == 3) {
            c3 += 1ULL;
        } else if (code == 4) {
            c4 += 1ULL;
        }
    }

    reduce_and_add_u64(c0, out_counts + 0, scratch);
    reduce_and_add_u64(c1, out_counts + 1, scratch);
    reduce_and_add_u64(c2, out_counts + 2, scratch);
    reduce_and_add_u64(c3, out_counts + 3, scratch);
    reduce_and_add_u64(c4, out_counts + 4, scratch);
}

torch::Tensor q4_count_priorities_launcher(torch::Tensor priority_code) {
    TORCH_CHECK(priority_code.is_cuda(), "priority_code must be a CUDA tensor");
    TORCH_CHECK(priority_code.scalar_type() == torch::kInt16, "priority_code must be int16");

    priority_code = priority_code.contiguous();
    int64_t n = priority_code.numel();

    auto counts = torch::zeros({NUM_PRIORITIES}, priority_code.options().dtype(torch::kInt64));
    if (n == 0) {
        return counts;
    }

    int blocks = static_cast<int>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    if (blocks < 1) {
        blocks = 1;
    }
    if (blocks > 4096) {
        blocks = 4096;
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    q4_count_priorities_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
        priority_code.data_ptr<int16_t>(),
        n,
        reinterpret_cast<unsigned long long*>(counts.data_ptr<int64_t>())
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return counts;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q4_count_priorities_launcher", &q4_count_priorities_launcher,
          "TPC-H Q4 fixed-priority count kernel (CUDA)");
}
'''


_EXT: Any = None


def _load_cuda() -> Any:
    """Compile the hand-written CUDA extension from the in-module source string."""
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


def _get_ext() -> Any:
    """Lazily load compiled CUDA kernels; module state stores only code, not data."""
    global _EXT
    if _EXT is None:
        _EXT = _load_cuda()
    return _EXT


def _query_core_agg(
    priority_code: torch.Tensor,
    num_priorities: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    GPU tensor core stage: counts compact int16 priority codes with one fused CUDA
    scan/reduce.  The kernel performs coalesced reads and fixed five-bin block
    reductions, avoiding torch.bincount temporaries for each dask partition.
    """
    if num_priorities != 5:
        raise ValueError("TPC-H Q4 priority aggregation expects exactly 5 priorities")
    counts = _get_ext().q4_count_priorities_launcher(priority_code)
    keys = torch.arange(num_priorities, dtype=torch.int16, device=priority_code.device)
    return keys, counts


def _process_partition_orders(
    df_part: cudf.DataFrame,
    start_day: int,
    end_day: int,
    priority_1: str,
    priority_2: str,
    priority_3: str,
    priority_4: str,
    priority_5: str,
) -> cudf.DataFrame:
    """
    Partition cuDF stage: first applies the date predicate on the orders partition,
    then encodes only surviving order-priority strings into small int16 codes.
    This is faster than comparing all five strings for every order row before the
    selective date filter.  The result remains a lazy dask-cuDF frame for the
    subsequent semi-join.
    """
    if int(df_part.shape[0]) == 0:
        return cudf.DataFrame(
            {
                "o_orderkey": cudf.Series(dtype="int64"),
                "priority_code": cudf.Series(dtype="int16"),
            }
        )

    o_orderday = (df_part["o_orderdate"].astype("int64") // 86400).astype("int32")
    date_mask = (o_orderday >= start_day) & (o_orderday < end_day)

    df_date = df_part.loc[date_mask, ["o_orderkey", "o_orderpriority"]].reset_index(drop=True)
    n = int(df_date.shape[0])
    if n == 0:
        return cudf.DataFrame(
            {
                "o_orderkey": cudf.Series(dtype="int64"),
                "priority_code": cudf.Series(dtype="int16"),
            }
        )

    priority_col = df_date["o_orderpriority"]
    codes = cudf.Series(cp.full(n, -1, dtype=cp.int16))

    codes[priority_col == priority_1] = 0
    codes[priority_col == priority_2] = 1
    codes[priority_col == priority_3] = 2
    codes[priority_col == priority_4] = 3
    codes[priority_col == priority_5] = 4

    out = cudf.DataFrame(
        {
            "o_orderkey": df_date["o_orderkey"].astype("int64"),
            "priority_code": codes.astype("int16"),
        }
    )
    out = out[out["priority_code"] >= 0]
    return out.reset_index(drop=True)


def _process_partition_agg(
    df_part: cudf.DataFrame,
    num_priorities: int,
) -> cudf.DataFrame:
    """
    Partition GPU stage: converts the post-EXISTS priority-code partition to a
    torch CUDA tensor and calls the hand-written CUDA fixed-bin aggregation.
    Only five rows are emitted per partition, so the final dask reduction is tiny.
    """
    priority_tensor = torch.as_tensor(df_part["priority_code"].to_cupy(), dtype=torch.int16)
    keys, counts = _query_core_agg(priority_tensor, num_priorities)
    return cudf.DataFrame(
        {
            "priority_code": cudf.Series(keys),
            "order_count": cudf.Series(counts),
        }
    )


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    start_date: str = "1993-07-01",
    end_date: str = "1993-10-01",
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
                SELECT
                    *
                FROM
                    lineitem
                WHERE
                    l_orderkey = o_orderkey
                    AND l_commitdate < l_receiptdate)
        GROUP BY
            o_orderpriority
        ORDER BY
            o_orderpriority;

    Description:
        dask-cuDF orchestrates the lazy table scans and joins.  The orders side is
        partition-filtered by date before priority-string encoding, reducing string
        work substantially.  Instead of building distinct qualifying lineitem keys
        for the entire lineitem table up front, this plan joins qualifying lineitems
        directly with the small date-filtered orders set and then drops duplicate
        matched order keys; this implements the EXISTS predicate while avoiding a
        large global distinct on all qualifying lineitems.  After the semi-join,
        each partition's compact int16 priority codes are counted by a fused
        hand-written CUDA kernel using coalesced reads and block reductions, and
        dask-cuDF performs only the final five-row reduction and ordering.

    Params:
        start_date (str): inclusive lower bound for o_orderdate.
        end_date (str): exclusive upper bound for o_orderdate.
    """
    start_day = int(pd.to_datetime(start_date).timestamp() // 86400)
    end_day = int(pd.to_datetime(end_date).timestamp() // 86400)

    priority_1 = "1-URGENT"
    priority_2 = "2-HIGH"
    priority_3 = "3-MEDIUM"
    priority_4 = "4-NOT SPECIFIED"
    priority_5 = "5-LOW"
    num_priorities = 5

    df_orders = tables["orders"][["o_orderkey", "o_orderdate", "o_orderpriority"]]

    meta_orders = cudf.DataFrame(
        {
            "o_orderkey": cudf.Series(dtype="int64"),
            "priority_code": cudf.Series(dtype="int16"),
        }
    )

    filtered_orders = df_orders.map_partitions(
        _process_partition_orders,
        start_day,
        end_day,
        priority_1,
        priority_2,
        priority_3,
        priority_4,
        priority_5,
        meta=meta_orders,
    )

    df_lineitem = tables["lineitem"][["l_orderkey", "l_commitdate", "l_receiptdate"]]
    qualifying_lineitems = df_lineitem[
        df_lineitem["l_commitdate"] < df_lineitem["l_receiptdate"]
    ][["l_orderkey"]]

    matched_orders = qualifying_lineitems.merge(
        filtered_orders,
        left_on="l_orderkey",
        right_on="o_orderkey",
        how="inner",
    )[["o_orderkey", "priority_code"]]

    semi_joined = matched_orders.drop_duplicates(subset=["o_orderkey"])[["priority_code"]]

    meta_agg = cudf.DataFrame(
        {
            "priority_code": cudf.Series(dtype="int16"),
            "order_count": cudf.Series(dtype="int64"),
        }
    )

    partials = semi_joined.map_partitions(
        _process_partition_agg,
        num_priorities,
        meta=meta_agg,
    )

    reduced = (
        partials.groupby("priority_code")["order_count"]
        .sum(split_out=1)
        .compute()
        .reset_index()
    )

    reduced = reduced[reduced["order_count"] > 0]
    reduced["priority_code"] = reduced["priority_code"].astype("int16")
    reduced["order_count"] = reduced["order_count"].astype("int64")

    labels = cudf.DataFrame(
        {
            "priority_code": cudf.Series([0, 1, 2, 3, 4], dtype="int16"),
            "o_orderpriority": cudf.Series(
                [
                    priority_1,
                    priority_2,
                    priority_3,
                    priority_4,
                    priority_5,
                ],
                dtype="object",
            ),
        }
    )

    out = labels.merge(reduced, on="priority_code", how="inner")
    out = out.sort_values("o_orderpriority")
    return out[["o_orderpriority", "order_count"]].reset_index(drop=True)
