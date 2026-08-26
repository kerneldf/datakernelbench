import os
import tempfile
from typing import Any

import torch
import cudf
import dask_cudf
import pandas as pd
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <cstdint>
#include <vector>

#define BLOCK_SIZE 1024

__global__ void q12_counts_prefiltered_kernel(
    const int8_t* __restrict__ shipmode_code,
    const bool* __restrict__ high_priority,
    int64_t* __restrict__ high_counts,
    int64_t* __restrict__ low_counts,
    int64_t n_elements
) {
    __shared__ unsigned int s_high0[BLOCK_SIZE];
    __shared__ unsigned int s_high1[BLOCK_SIZE];
    __shared__ unsigned int s_low0[BLOCK_SIZE];
    __shared__ unsigned int s_low1[BLOCK_SIZE];

    const int tid = threadIdx.x;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;

    unsigned int high0 = 0;
    unsigned int high1 = 0;
    unsigned int low0 = 0;
    unsigned int low1 = 0;

    if (idx < n_elements) {
        const int8_t code = shipmode_code[idx];
        const bool is_high = high_priority[idx];

        if (code == 0) {
            if (is_high) {
                high0 = 1;
            } else {
                low0 = 1;
            }
        } else {
            if (is_high) {
                high1 = 1;
            } else {
                low1 = 1;
            }
        }
    }

    s_high0[tid] = high0;
    s_high1[tid] = high1;
    s_low0[tid] = low0;
    s_low1[tid] = low1;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_high0[tid] += s_high0[tid + stride];
            s_high1[tid] += s_high1[tid + stride];
            s_low0[tid] += s_low0[tid + stride];
            s_low1[tid] += s_low1[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        if (s_high0[0] != 0) {
            atomicAdd(
                reinterpret_cast<unsigned long long int*>(high_counts + 0),
                static_cast<unsigned long long int>(s_high0[0])
            );
        }
        if (s_high1[0] != 0) {
            atomicAdd(
                reinterpret_cast<unsigned long long int*>(high_counts + 1),
                static_cast<unsigned long long int>(s_high1[0])
            );
        }
        if (s_low0[0] != 0) {
            atomicAdd(
                reinterpret_cast<unsigned long long int*>(low_counts + 0),
                static_cast<unsigned long long int>(s_low0[0])
            );
        }
        if (s_low1[0] != 0) {
            atomicAdd(
                reinterpret_cast<unsigned long long int*>(low_counts + 1),
                static_cast<unsigned long long int>(s_low1[0])
            );
        }
    }
}

__global__ void q12_counts_full_kernel(
    const int8_t* __restrict__ shipmode_code,
    const bool* __restrict__ shipmode_valid,
    const bool* __restrict__ high_priority,
    const int32_t* __restrict__ ship_day,
    const int32_t* __restrict__ commit_day,
    const int32_t* __restrict__ receipt_day,
    int32_t start_day,
    int32_t end_day,
    int64_t* __restrict__ high_counts,
    int64_t* __restrict__ low_counts,
    int64_t n_elements
) {
    __shared__ unsigned int s_high0[BLOCK_SIZE];
    __shared__ unsigned int s_high1[BLOCK_SIZE];
    __shared__ unsigned int s_low0[BLOCK_SIZE];
    __shared__ unsigned int s_low1[BLOCK_SIZE];

    const int tid = threadIdx.x;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;

    unsigned int high0 = 0;
    unsigned int high1 = 0;
    unsigned int low0 = 0;
    unsigned int low1 = 0;

    if (idx < n_elements) {
        const int32_t cd = commit_day[idx];
        const int32_t rd = receipt_day[idx];
        const int32_t sd = ship_day[idx];

        const bool keep =
            shipmode_valid[idx] &&
            (cd < rd) &&
            (sd < cd) &&
            (rd >= start_day) &&
            (rd < end_day);

        if (keep) {
            const int8_t code = shipmode_code[idx];
            const bool is_high = high_priority[idx];

            if (code == 0) {
                if (is_high) {
                    high0 = 1;
                } else {
                    low0 = 1;
                }
            } else if (code == 1) {
                if (is_high) {
                    high1 = 1;
                } else {
                    low1 = 1;
                }
            }
        }
    }

    s_high0[tid] = high0;
    s_high1[tid] = high1;
    s_low0[tid] = low0;
    s_low1[tid] = low1;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_high0[tid] += s_high0[tid + stride];
            s_high1[tid] += s_high1[tid + stride];
            s_low0[tid] += s_low0[tid + stride];
            s_low1[tid] += s_low1[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        if (s_high0[0] != 0) {
            atomicAdd(
                reinterpret_cast<unsigned long long int*>(high_counts + 0),
                static_cast<unsigned long long int>(s_high0[0])
            );
        }
        if (s_high1[0] != 0) {
            atomicAdd(
                reinterpret_cast<unsigned long long int*>(high_counts + 1),
                static_cast<unsigned long long int>(s_high1[0])
            );
        }
        if (s_low0[0] != 0) {
            atomicAdd(
                reinterpret_cast<unsigned long long int*>(low_counts + 0),
                static_cast<unsigned long long int>(s_low0[0])
            );
        }
        if (s_low1[0] != 0) {
            atomicAdd(
                reinterpret_cast<unsigned long long int*>(low_counts + 1),
                static_cast<unsigned long long int>(s_low1[0])
            );
        }
    }
}

std::vector<torch::Tensor> q12_counts_prefiltered_launcher(
    torch::Tensor shipmode_code,
    torch::Tensor high_priority
) {
    TORCH_CHECK(shipmode_code.is_cuda(), "shipmode_code must be a CUDA tensor");
    TORCH_CHECK(high_priority.is_cuda(), "high_priority must be a CUDA tensor");
    TORCH_CHECK(shipmode_code.scalar_type() == torch::kInt8, "shipmode_code must be int8");
    TORCH_CHECK(high_priority.scalar_type() == torch::kBool, "high_priority must be bool");
    TORCH_CHECK(shipmode_code.dim() == 1, "shipmode_code must be 1D");
    TORCH_CHECK(high_priority.dim() == 1, "high_priority must be 1D");

    const int64_t n = shipmode_code.numel();
    TORCH_CHECK(high_priority.numel() == n, "high_priority length mismatch");

    const c10::cuda::CUDAGuard device_guard(shipmode_code.device());

    shipmode_code = shipmode_code.contiguous();
    high_priority = high_priority.contiguous();

    auto count_options = torch::TensorOptions()
        .dtype(torch::kInt64)
        .device(shipmode_code.device());

    torch::Tensor high_counts = torch::zeros({2}, count_options);
    torch::Tensor low_counts = torch::zeros({2}, count_options);

    if (n > 0) {
        const int blocks = static_cast<int>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
        cudaStream_t stream = at::cuda::getCurrentCUDAStream(shipmode_code.get_device());

        q12_counts_prefiltered_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
            shipmode_code.data_ptr<int8_t>(),
            high_priority.data_ptr<bool>(),
            high_counts.data_ptr<int64_t>(),
            low_counts.data_ptr<int64_t>(),
            n
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return {high_counts, low_counts};
}

std::vector<torch::Tensor> q12_counts_full_launcher(
    torch::Tensor shipmode_code,
    torch::Tensor shipmode_valid,
    torch::Tensor high_priority,
    torch::Tensor ship_day,
    torch::Tensor commit_day,
    torch::Tensor receipt_day,
    int32_t start_day,
    int32_t end_day
) {
    TORCH_CHECK(shipmode_code.is_cuda(), "shipmode_code must be a CUDA tensor");
    TORCH_CHECK(shipmode_valid.is_cuda(), "shipmode_valid must be a CUDA tensor");
    TORCH_CHECK(high_priority.is_cuda(), "high_priority must be a CUDA tensor");
    TORCH_CHECK(ship_day.is_cuda(), "ship_day must be a CUDA tensor");
    TORCH_CHECK(commit_day.is_cuda(), "commit_day must be a CUDA tensor");
    TORCH_CHECK(receipt_day.is_cuda(), "receipt_day must be a CUDA tensor");

    TORCH_CHECK(shipmode_code.scalar_type() == torch::kInt8, "shipmode_code must be int8");
    TORCH_CHECK(shipmode_valid.scalar_type() == torch::kBool, "shipmode_valid must be bool");
    TORCH_CHECK(high_priority.scalar_type() == torch::kBool, "high_priority must be bool");
    TORCH_CHECK(ship_day.scalar_type() == torch::kInt32, "ship_day must be int32");
    TORCH_CHECK(commit_day.scalar_type() == torch::kInt32, "commit_day must be int32");
    TORCH_CHECK(receipt_day.scalar_type() == torch::kInt32, "receipt_day must be int32");

    TORCH_CHECK(shipmode_code.dim() == 1, "shipmode_code must be 1D");
    TORCH_CHECK(shipmode_valid.dim() == 1, "shipmode_valid must be 1D");
    TORCH_CHECK(high_priority.dim() == 1, "high_priority must be 1D");
    TORCH_CHECK(ship_day.dim() == 1, "ship_day must be 1D");
    TORCH_CHECK(commit_day.dim() == 1, "commit_day must be 1D");
    TORCH_CHECK(receipt_day.dim() == 1, "receipt_day must be 1D");

    const int64_t n = shipmode_code.numel();
    TORCH_CHECK(shipmode_valid.numel() == n, "shipmode_valid length mismatch");
    TORCH_CHECK(high_priority.numel() == n, "high_priority length mismatch");
    TORCH_CHECK(ship_day.numel() == n, "ship_day length mismatch");
    TORCH_CHECK(commit_day.numel() == n, "commit_day length mismatch");
    TORCH_CHECK(receipt_day.numel() == n, "receipt_day length mismatch");

    const c10::cuda::CUDAGuard device_guard(shipmode_code.device());

    shipmode_code = shipmode_code.contiguous();
    shipmode_valid = shipmode_valid.contiguous();
    high_priority = high_priority.contiguous();
    ship_day = ship_day.contiguous();
    commit_day = commit_day.contiguous();
    receipt_day = receipt_day.contiguous();

    auto count_options = torch::TensorOptions()
        .dtype(torch::kInt64)
        .device(shipmode_code.device());

    torch::Tensor high_counts = torch::zeros({2}, count_options);
    torch::Tensor low_counts = torch::zeros({2}, count_options);

    if (n > 0) {
        const int blocks = static_cast<int>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
        cudaStream_t stream = at::cuda::getCurrentCUDAStream(shipmode_code.get_device());

        q12_counts_full_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
            shipmode_code.data_ptr<int8_t>(),
            shipmode_valid.data_ptr<bool>(),
            high_priority.data_ptr<bool>(),
            ship_day.data_ptr<int32_t>(),
            commit_day.data_ptr<int32_t>(),
            receipt_day.data_ptr<int32_t>(),
            start_day,
            end_day,
            high_counts.data_ptr<int64_t>(),
            low_counts.data_ptr<int64_t>(),
            n
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return {high_counts, low_counts};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q12_counts_prefiltered_launcher", &q12_counts_prefiltered_launcher, "TPC-H Q12 prefiltered fixed-group counts (CUDA)");
    m.def("q12_counts_full_launcher", &q12_counts_full_launcher, "TPC-H Q12 full fixed-group counts (CUDA)");
}
'''


_EXT = None


def _load_cuda() -> Any:
    """
    Build the CUDA extension on the importing process/worker.

    The embedded .cu source is written to a temporary file and compiled for H100
    (sm_90). Only the compiled extension handle is kept at module scope; no query
    data, scan results, or parameter-dependent intermediates are cached.
    """
    tmpdir = tempfile.mkdtemp(prefix="q12_cuda_")
    cu_path = os.path.join(tmpdir, "_q12_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q12_cuda_ext_v2",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


def _get_ext() -> Any:
    """
    Lazily load the CUDA extension.

    Dask workers can import and tokenize this module without compiling CUDA. The
    extension is compiled only when a partition reaches the tensor hot path.
    """
    global _EXT
    if _EXT is None:
        _EXT = _load_cuda()
    return _EXT


def _compact_counts(
    high_counts: torch.Tensor,
    low_counts: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compact the two fixed CUDA counters to the reference tuple layout on GPU.

    This is a tiny tensor operation after the fused CUDA scan; it preserves the
    reference behavior of omitting ship modes with zero partition-local rows.
    """
    codes = torch.arange(2, dtype=torch.int8, device=device)
    keep = (high_counts + low_counts) > 0
    return codes[keep], high_counts[keep], low_counts[keep]


def _query_core_prefiltered(
    shipmode_code: torch.Tensor,
    high_priority: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Partition hot path used by run_query after dask-cuDF has already applied all
    Q12 lineitem predicates.

    CUDA scans only the encoded ship mode and high-priority flag, reducing four
    fixed counters in a single pass. This avoids re-reading date columns and avoids
    redundant per-partition date conversions after the lazy lineitem filter.
    """
    high_counts, low_counts = _get_ext().q12_counts_prefiltered_launcher(
        shipmode_code,
        high_priority,
    )
    return _compact_counts(high_counts, low_counts, shipmode_code.device)


def _query_core(
    shipmode_code: torch.Tensor,
    shipmode_valid: torch.Tensor,
    high_priority: torch.Tensor,
    ship_day: torch.Tensor,
    commit_day: torch.Tensor,
    receipt_day: torch.Tensor,
    start_day: int,
    end_day: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Public tensor hot path with the reference signature.

    For standalone calls this fused CUDA kernel evaluates shipmode validity, date
    predicates, priority classification, and fixed two-group aggregation in one
    coalesced pass with shared-memory block reductions. In run_query, a faster
    private prefiltered variant is used because dask-cuDF has already enforced the
    same row predicates before the join.
    """
    high_counts, low_counts = _get_ext().q12_counts_full_launcher(
        shipmode_code,
        shipmode_valid,
        high_priority,
        ship_day,
        commit_day,
        receipt_day,
        int(start_day),
        int(end_day),
    )
    return _compact_counts(high_counts, low_counts, shipmode_code.device)


def _process_partition(
    df_part: cudf.DataFrame,
    start_day: int,
    end_day: int,
    shipmode1: str,
    shipmode2: str,
    high_priority1: str,
    high_priority2: str,
) -> cudf.DataFrame:
    """
    Eager per-partition cuDF wrapper.

    The dask layer has already filtered lineitem by ship mode and date predicates,
    so this wrapper only encodes the remaining joined rows' ship mode and priority
    class, then calls the fused CUDA fixed-counter scan. Avoiding partition-local
    date materialization/conversion removes several memory-bound cuDF passes.
    """
    mode2_mask = df_part["l_shipmode"] == shipmode2
    shipmode_code_s = mode2_mask.astype("int8")

    high_priority_s = (
        (df_part["o_orderpriority"] == high_priority1)
        | (df_part["o_orderpriority"] == high_priority2)
    )

    codes_t, high_counts_t, low_counts_t = _query_core_prefiltered(
        torch.as_tensor(shipmode_code_s.to_cupy(), dtype=torch.int8),
        torch.as_tensor(high_priority_s.to_cupy(), dtype=torch.bool),
    )

    return cudf.DataFrame(
        {
            "shipmode_code": cudf.Series(codes_t),
            "high_line_count": cudf.Series(high_counts_t),
            "low_line_count": cudf.Series(low_counts_t),
        }
    )


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    shipmode1: str = "MAIL",
    shipmode2: str = "SHIP",
    start_date: str = "1994-01-01",
    end_date: str = "1995-01-01",
    high_priority1: str = "1-URGENT",
    high_priority2: str = "2-HIGH",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            l_shipmode,
            SUM(CASE
                WHEN o_orderpriority = '1-URGENT'
                  OR o_orderpriority = '2-HIGH'
                THEN 1 ELSE 0
            END) AS high_line_count,
            SUM(CASE
                WHEN o_orderpriority <> '1-URGENT'
                 AND o_orderpriority <> '2-HIGH'
                THEN 1 ELSE 0
            END) AS low_line_count
        FROM orders, lineitem
        WHERE
            o_orderkey = l_orderkey
            AND l_shipmode IN ('MAIL', 'SHIP')
            AND l_commitdate < l_receiptdate
            AND l_shipdate < l_commitdate
            AND l_receiptdate >= CAST('1994-01-01' AS date)
            AND l_receiptdate < CAST('1995-01-01' AS date)
        GROUP BY l_shipmode
        ORDER BY l_shipmode;

    Description:
        Implements TPC-H Q12 priority classification. Dask-cuDF lazily applies the
        lineitem shipmode/date filters and performs the orders join. The projection
        keeps only columns needed after filtering (l_shipmode and o_orderpriority),
        reducing join/shuffle bytes. Each materialized partition is converted to
        tensors, and a fused CUDA kernel counts high/low priority rows for the two
        ship modes in one memory pass. Dask performs the final small grouped
        reduction, and the materialized cuDF result is ordered by l_shipmode.

    Params:
        shipmode1 (str): first ship mode literal, default 'MAIL'.
        shipmode2 (str): second ship mode literal, default 'SHIP'.
        start_date (str): inclusive receipt date lower bound.
        end_date (str): exclusive receipt date upper bound.
        high_priority1 (str): first high-priority order literal.
        high_priority2 (str): second high-priority order literal.
    """
    start_day = int(pd.to_datetime(start_date).timestamp() // 86400)
    end_day = int(pd.to_datetime(end_date).timestamp() // 86400)

    start_ts = pd.to_datetime(start_date)
    end_ts = pd.to_datetime(end_date)

    df_orders = tables["orders"][["o_orderkey", "o_orderpriority"]]

    df_lineitem = tables["lineitem"]
    df_lineitem = df_lineitem[
        df_lineitem["l_shipmode"].isin([shipmode1, shipmode2])
        & (df_lineitem["l_commitdate"] < df_lineitem["l_receiptdate"])
        & (df_lineitem["l_shipdate"] < df_lineitem["l_commitdate"])
        & (df_lineitem["l_receiptdate"] >= start_ts)
        & (df_lineitem["l_receiptdate"] < end_ts)
    ][
        [
            "l_orderkey",
            "l_shipmode",
        ]
    ]

    joined = df_lineitem.merge(
        df_orders,
        left_on="l_orderkey",
        right_on="o_orderkey",
        how="inner",
    )[
        [
            "l_shipmode",
            "o_orderpriority",
        ]
    ]

    meta = cudf.DataFrame(
        {
            "shipmode_code": cudf.Series(dtype="int8"),
            "high_line_count": cudf.Series(dtype="int64"),
            "low_line_count": cudf.Series(dtype="int64"),
        }
    )

    partials = joined.map_partitions(
        _process_partition,
        start_day,
        end_day,
        shipmode1,
        shipmode2,
        high_priority1,
        high_priority2,
        meta=meta,
    )

    reduced = (
        partials.groupby("shipmode_code")[["high_line_count", "low_line_count"]]
        .sum()
        .compute()
        .reset_index()
    )

    if reduced.shape[0] == 0:
        return cudf.DataFrame(
            {
                "l_shipmode": cudf.Series([], dtype="object"),
                "high_line_count": cudf.Series([], dtype="int64"),
                "low_line_count": cudf.Series([], dtype="int64"),
            }
        )

    codes = reduced["shipmode_code"].astype("int8").to_pandas().tolist()
    shipmodes = [shipmode2 if int(code) == 1 else shipmode1 for code in codes]

    reduced["l_shipmode"] = cudf.Series(shipmodes, dtype="object")

    out = reduced[
        ["l_shipmode", "high_line_count", "low_line_count"]
    ].sort_values("l_shipmode")

    return out.reset_index(drop=True)
