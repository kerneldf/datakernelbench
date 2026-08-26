import os
import tempfile
from typing import Optional

import torch
import cudf
import dask_cudf
import pandas as pd
import cupy as cp
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

#define AGG_BLOCK_SIZE 256
#define MAX_PRIORITIES 64

__device__ __forceinline__ unsigned long long atomic_add_u64(unsigned long long* address, unsigned long long val) {
    return atomicAdd(address, val);
}

__global__ void q4_init_kernel(
    int16_t* __restrict__ keys,
    int64_t* __restrict__ counts,
    int num_priorities
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < num_priorities) {
        keys[i] = static_cast<int16_t>(i);
        counts[i] = 0;
    }
}

__global__ void q4_agg_kernel(
    const int16_t* __restrict__ priority_code,
    int64_t n,
    int num_priorities,
    int64_t* __restrict__ counts
) {
    __shared__ unsigned long long local_counts[MAX_PRIORITIES];

    for (int i = threadIdx.x; i < num_priorities; i += blockDim.x) {
        local_counts[i] = 0ull;
    }
    __syncthreads();

    int tid = threadIdx.x;
    int lane = tid & 31;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;

    int code = -1;
    if (idx < n) {
        code = static_cast<int>(priority_code[idx]);
    }

    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        if (c < num_priorities) {
            unsigned int mask = __ballot_sync(0xffffffffu, code == c);
            if (lane == 0) {
                unsigned int v = __popc(mask);
                if (v != 0u) {
                    atomic_add_u64(&local_counts[c], static_cast<unsigned long long>(v));
                }
            }
        }
    }
    __syncthreads();

    for (int i = threadIdx.x; i < num_priorities; i += blockDim.x) {
        unsigned long long v = local_counts[i];
        if (v != 0ull) {
            atomic_add_u64(reinterpret_cast<unsigned long long*>(&counts[i]), v);
        }
    }
}

std::vector<torch::Tensor> q4_agg_launcher(
    torch::Tensor priority_code,
    int64_t num_priorities_in
) {
    TORCH_CHECK(priority_code.is_cuda(), "priority_code must be CUDA");
    TORCH_CHECK(priority_code.scalar_type() == torch::kInt16, "priority_code must be int16");
    TORCH_CHECK(num_priorities_in >= 0 && num_priorities_in <= MAX_PRIORITIES, "num_priorities out of supported range");

    priority_code = priority_code.contiguous();
    int num_priorities = static_cast<int>(num_priorities_in);
    int64_t n = priority_code.numel();

    auto stream = at::cuda::getCurrentCUDAStream();
    auto keys = torch::empty({num_priorities}, torch::TensorOptions().dtype(torch::kInt16).device(priority_code.device()));
    auto counts = torch::empty({num_priorities}, torch::TensorOptions().dtype(torch::kInt64).device(priority_code.device()));

    if (num_priorities > 0) {
        int init_blocks = (num_priorities + AGG_BLOCK_SIZE - 1) / AGG_BLOCK_SIZE;
        q4_init_kernel<<<init_blocks, AGG_BLOCK_SIZE, 0, stream>>>(
            keys.data_ptr<int16_t>(),
            counts.data_ptr<int64_t>(),
            num_priorities
        );
        cudaError_t err1 = cudaGetLastError();
        TORCH_CHECK(err1 == cudaSuccess, "q4_init_kernel launch failed: ", cudaGetErrorString(err1));

        if (n > 0) {
            int blocks = static_cast<int>((n + AGG_BLOCK_SIZE - 1) / AGG_BLOCK_SIZE);
            q4_agg_kernel<<<blocks, AGG_BLOCK_SIZE, 0, stream>>>(
                priority_code.data_ptr<int16_t>(),
                n,
                num_priorities,
                counts.data_ptr<int64_t>()
            );
            cudaError_t err2 = cudaGetLastError();
            TORCH_CHECK(err2 == cudaSuccess, "q4_agg_kernel launch failed: ", cudaGetErrorString(err2));
        }
    }

    return {keys, counts};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q4_agg_launcher", &q4_agg_launcher, "TPC-H Q4 fixed-priority count aggregation (CUDA)");
}
'''


_EXT: Optional[object] = None


def _load_cuda() -> object:
    tmpdir = tempfile.mkdtemp(prefix="q4_cuda_")
    cu_path = os.path.join(tmpdir, "_q4_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q4_cuda_ext_v4",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


def _get_ext() -> object:
    global _EXT
    if _EXT is None:
        _EXT = _load_cuda()
    return _EXT


def _query_core_filter(
    o_orderkey: torch.Tensor,
    o_orderday: torch.Tensor,
    priority_code: torch.Tensor,
    start_day: int,
    end_day: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GPU tensor partition stage for Q4 order filtering.

    Runs on CUDA tensors produced from an eager cuDF partition. The query plan applies
    a dask-cuDF date prefilter before this stage, so the tensor work here is the compact
    reference-equivalent mask/gather over a much smaller orders subset; this avoids the
    slower custom compaction kernel and preserves exact row semantics for the join.
    """
    keep = (
        (o_orderday >= start_day)
        & (o_orderday < end_day)
        & (priority_code >= 0)
    )
    return o_orderkey[keep], priority_code[keep]


def _process_partition_filter(
    df_part: cudf.DataFrame,
    start_day: int,
    end_day: int,
    priority_1: str,
    priority_2: str,
    priority_3: str,
    priority_4: str,
    priority_5: str,
) -> cudf.DataFrame:
    """Eager cuDF partition wrapper for orders.

    Runs inside dask workers on a materialized cuDF partition. It encodes priority
    strings into compact int16 codes, normalizes dates to epoch days, then calls the
    GPU tensor core filter. In the optimized dask plan this partition usually receives
    date-filtered orders, reducing string-code work and tensor temporary volume.
    """
    df_work = df_part.reset_index(drop=True)
    n = int(df_work.shape[0])

    priority_col = df_work["o_orderpriority"]
    codes = cudf.Series(cp.full(n, -1, dtype=cp.int16))

    codes[priority_col == priority_1] = 0
    codes[priority_col == priority_2] = 1
    codes[priority_col == priority_3] = 2
    codes[priority_col == priority_4] = 3
    codes[priority_col == priority_5] = 4

    o_orderday = (df_work["o_orderdate"].astype("int64") // 86400).astype("int32")

    orderkey_out, priority_out = _query_core_filter(
        torch.as_tensor(df_work["o_orderkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(o_orderday.to_cupy(), dtype=torch.int32),
        torch.as_tensor(codes.to_cupy(), dtype=torch.int16),
        start_day,
        end_day,
    )

    return cudf.DataFrame(
        {
            "o_orderkey": cudf.Series(orderkey_out),
            "priority_code": cudf.Series(priority_out),
        }
    )


def _query_core_agg(
    priority_code: torch.Tensor,
    num_priorities: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """CUDA tensor core stage for local fixed-group aggregation.

    Runs on the GPU tensor extracted from each semi-joined cuDF partition. A hand-written
    CUDA kernel counts the five priority codes with shared-memory block bins and emits
    one global atomic per non-empty bin per block, avoiding Torch bincount temporaries
    while returning the same key/count tensor layout as the reference.
    """
    res = _get_ext().q4_agg_launcher(priority_code, int(num_priorities))
    return res[0], res[1]


def _process_partition_agg(
    df_part: cudf.DataFrame,
    num_priorities: int,
) -> cudf.DataFrame:
    """Eager cuDF partition wrapper for local aggregation.

    Runs inside dask workers after the semi-join/distinct stage has materialized a small
    priority-code column. It converts that column to a CUDA tensor and calls the CUDA
    aggregation core, returning a tiny cuDF frame for the final dask reduction.
    """
    keys, counts = _query_core_agg(
        torch.as_tensor(df_part["priority_code"].to_cupy(), dtype=torch.int16),
        num_priorities,
    )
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
        Uses dask-cuDF for table orchestration, partition cuDF wrappers for column
        preparation, and a CUDA tensor kernel for the fixed five-bin final aggregation.
        The plan first applies the orders date predicate lazily before priority encoding,
        so only the relevant orders are string-coded. For the EXISTS predicate it joins
        the small date-filtered orders against qualifying lineitems first and performs
        drop_duplicates after the join, avoiding the reference plan's very large global
        distinct over all qualifying lineitem order keys. This preserves semi-join
        semantics while reducing shuffle/hash work on the memory-bound hot path.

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

    start_ts = pd.to_datetime(start_date)
    end_ts = pd.to_datetime(end_date)

    df_orders = tables["orders"][["o_orderkey", "o_orderdate", "o_orderpriority"]]
    df_orders = df_orders[
        (df_orders["o_orderdate"] >= start_ts)
        & (df_orders["o_orderdate"] < end_ts)
    ]

    meta_filter = cudf.DataFrame(
        {
            "o_orderkey": cudf.Series(dtype="int64"),
            "priority_code": cudf.Series(dtype="int16"),
        }
    )

    filtered_orders = df_orders.map_partitions(
        _process_partition_filter,
        start_day,
        end_day,
        priority_1,
        priority_2,
        priority_3,
        priority_4,
        priority_5,
        meta=meta_filter,
    )

    df_lineitem = tables["lineitem"][["l_orderkey", "l_commitdate", "l_receiptdate"]]
    qualifying_lineitem = df_lineitem[
        df_lineitem["l_commitdate"] < df_lineitem["l_receiptdate"]
    ][["l_orderkey"]]

    joined = filtered_orders.merge(
        qualifying_lineitem,
        left_on="o_orderkey",
        right_on="l_orderkey",
        how="inner",
    )[["o_orderkey", "priority_code"]]

    semi_joined = joined.drop_duplicates(subset=["o_orderkey"])[["priority_code"]]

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
