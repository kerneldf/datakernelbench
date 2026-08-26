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

#define BLOCK_SIZE 1024

__global__ void q12_count_kernel(
    const int32_t* __restrict__ shipmode_code,
    const int32_t* __restrict__ priority_high,
    const int32_t* __restrict__ commitdate_days,
    const int32_t* __restrict__ receiptdate_days,
    const int32_t* __restrict__ shipdate_days,
    int32_t receipt_lo_days,
    int32_t receipt_hi_days,
    unsigned long long* __restrict__ out_counts,
    int64_t n
) {
    __shared__ unsigned long long sh_h0[BLOCK_SIZE];
    __shared__ unsigned long long sh_h1[BLOCK_SIZE];
    __shared__ unsigned long long sh_l0[BLOCK_SIZE];
    __shared__ unsigned long long sh_l1[BLOCK_SIZE];

    const int tid = threadIdx.x;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;

    unsigned long long h0 = 0ULL;
    unsigned long long h1 = 0ULL;
    unsigned long long l0 = 0ULL;
    unsigned long long l1 = 0ULL;

    if (idx < n) {
        const int32_t c = commitdate_days[idx];
        const int32_t r = receiptdate_days[idx];
        const int32_t s = shipdate_days[idx];

        if ((c < r) && (s < c) && (r >= receipt_lo_days) && (r < receipt_hi_days)) {
            const int32_t code = shipmode_code[idx];
            const bool is_high = (priority_high[idx] != 0);

            if (code == 0) {
                if (is_high) {
                    h0 = 1ULL;
                } else {
                    l0 = 1ULL;
                }
            } else {
                if (is_high) {
                    h1 = 1ULL;
                } else {
                    l1 = 1ULL;
                }
            }
        }
    }

    sh_h0[tid] = h0;
    sh_h1[tid] = h1;
    sh_l0[tid] = l0;
    sh_l1[tid] = l1;
    __syncthreads();

    for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sh_h0[tid] += sh_h0[tid + stride];
            sh_h1[tid] += sh_h1[tid + stride];
            sh_l0[tid] += sh_l0[tid + stride];
            sh_l1[tid] += sh_l1[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(out_counts + 0, sh_h0[0]);
        atomicAdd(out_counts + 1, sh_h1[0]);
        atomicAdd(out_counts + 2, sh_l0[0]);
        atomicAdd(out_counts + 3, sh_l1[0]);
    }
}

torch::Tensor q12_launcher(
    torch::Tensor shipmode_code,
    torch::Tensor priority_high,
    torch::Tensor commitdate_days,
    torch::Tensor receiptdate_days,
    torch::Tensor shipdate_days,
    int32_t receipt_lo_days,
    int32_t receipt_hi_days
) {
    TORCH_CHECK(shipmode_code.scalar_type() == torch::kInt32, "shipmode_code must be int32");
    TORCH_CHECK(priority_high.scalar_type() == torch::kInt32, "priority_high must be int32");
    TORCH_CHECK(commitdate_days.scalar_type() == torch::kInt32, "commitdate_days must be int32");
    TORCH_CHECK(receiptdate_days.scalar_type() == torch::kInt32, "receiptdate_days must be int32");
    TORCH_CHECK(shipdate_days.scalar_type() == torch::kInt32, "shipdate_days must be int32");

    if (!shipmode_code.is_cuda()) shipmode_code = shipmode_code.cuda();
    if (!priority_high.is_cuda()) priority_high = priority_high.cuda();
    if (!commitdate_days.is_cuda()) commitdate_days = commitdate_days.cuda();
    if (!receiptdate_days.is_cuda()) receiptdate_days = receiptdate_days.cuda();
    if (!shipdate_days.is_cuda()) shipdate_days = shipdate_days.cuda();

    shipmode_code = shipmode_code.contiguous();
    priority_high = priority_high.contiguous();
    commitdate_days = commitdate_days.contiguous();
    receiptdate_days = receiptdate_days.contiguous();
    shipdate_days = shipdate_days.contiguous();

    const int64_t n = shipmode_code.numel();
    TORCH_CHECK(priority_high.numel() == n, "priority_high length mismatch");
    TORCH_CHECK(commitdate_days.numel() == n, "commitdate_days length mismatch");
    TORCH_CHECK(receiptdate_days.numel() == n, "receiptdate_days length mismatch");
    TORCH_CHECK(shipdate_days.numel() == n, "shipdate_days length mismatch");

    auto out = torch::zeros(
        {4},
        torch::TensorOptions().dtype(torch::kInt64).device(shipmode_code.device())
    );

    if (n == 0) {
        return out;
    }

    const int blocks = static_cast<int>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    q12_count_kernel<<<blocks, BLOCK_SIZE, 0, at::cuda::getCurrentCUDAStream()>>>(
        shipmode_code.data_ptr<int32_t>(),
        priority_high.data_ptr<int32_t>(),
        commitdate_days.data_ptr<int32_t>(),
        receiptdate_days.data_ptr<int32_t>(),
        shipdate_days.data_ptr<int32_t>(),
        receipt_lo_days,
        receipt_hi_days,
        reinterpret_cast<unsigned long long*>(out.data_ptr<int64_t>()),
        n
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q12_launcher", &q12_launcher, "TPC-H Q12 fused date filter and grouped counts (CUDA)");
}
'''


def _load_cuda() -> Any:
    """Compile the CUDA extension from the embedded .cu source once at import time."""
    tmpdir = tempfile.mkdtemp(prefix="q12_cuda_")
    cu_path = os.path.join(tmpdir, "_q12_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)

    return load(
        name="q12_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90", "--expt-relaxed-constexpr"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


_EXT = _load_cuda()


def _to_epoch_days_tensor(series: cudf.Series) -> torch.Tensor:
    """
    Convert a cuDF datetime64[s] column to an int32 CUDA tensor of epoch days.

    Runs the datetime cast/divide in cuDF, then exposes the GPU buffer to PyTorch.
    The CUDA kernel consumes compact int32 day values, matching the reference date
    semantics while reducing bytes read versus int64 timestamps.
    """
    return torch.as_tensor(
        ((series.astype("int64") // 86400).astype("int32")).to_cupy(),
        dtype=torch.int32,
    )


def _query_core(
    l_shipmode_code: torch.Tensor,
    o_orderpriority_high: torch.Tensor,
    l_commitdate: torch.Tensor,
    l_receiptdate: torch.Tensor,
    l_shipdate: torch.Tensor,
    receipt_lo_days: int,
    receipt_hi_days: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Execute the post-join Q12 filter and grouped count in one hand-written CUDA pass.

    The kernel performs coalesced scans of the joined columns, applies all date
    predicates in registers, and reduces four counters with shared-memory block
    reductions plus one global atomic per counter per block. This avoids PyTorch
    boolean-mask temporaries, masked gathers, and scatter_add kernels from the
    reference hot path.
    """
    counts = _EXT.q12_launcher(
        l_shipmode_code,
        o_orderpriority_high,
        l_commitdate,
        l_receiptdate,
        l_shipdate,
        int(receipt_lo_days),
        int(receipt_hi_days),
    )
    group_ids = torch.arange(2, device=counts.device, dtype=torch.int64)
    high_counts = counts[0:2]
    low_counts = counts[2:4]
    return group_ids, high_counts, low_counts


def run_query(
    tables: dict[str, cudf.DataFrame],
    shipmode1: str = "MAIL",
    shipmode2: str = "SHIP",
    receipt_lo: str = "1994-01-01",
    receipt_hi: str = "1995-01-01",
    priority1: str = "1-URGENT",
    priority2: str = "2-HIGH",
) -> cudf.DataFrame:
    """
    SQL:
      SELECT l_shipmode,
             SUM(CASE WHEN o_orderpriority = '1-URGENT'
                        OR o_orderpriority = '2-HIGH' THEN 1 ELSE 0 END) AS high_line_count,
             SUM(CASE WHEN o_orderpriority <> '1-URGENT'
                        AND o_orderpriority <> '2-HIGH' THEN 1 ELSE 0 END) AS low_line_count
      FROM orders, lineitem
      WHERE o_orderkey = l_orderkey
        AND l_shipmode IN ('MAIL', 'SHIP')
        AND l_commitdate < l_receiptdate
        AND l_shipdate < l_commitdate
        AND l_receiptdate >= CAST('1994-01-01' AS date)
        AND l_receiptdate < CAST('1995-01-01' AS date)
      GROUP BY l_shipmode
      ORDER BY l_shipmode;

    Description:
      TPC-H Q12. cuDF handles string predicates, compact projection, and the
      orders-lineitem hash join. Only required columns are joined: lineitem key,
      three dates, encoded shipmode, and encoded order-priority flag. The bulk
      post-join date filter and two-group aggregation run in a fused CUDA kernel,
      which is faster for this memory-bound scan because it reads each joined
      column once and avoids materializing masks, filtered tensors, and scatter
      intermediates.

    Params:
      tables: Mapping containing cuDF DataFrames "orders" and "lineitem".
      shipmode1, shipmode2: Shipping modes to include; code 0 maps to shipmode1
        and code 1 maps to shipmode2.
      receipt_lo, receipt_hi: Inclusive lower and exclusive upper receipt-date
        bounds, converted to int32 epoch days.
      priority1, priority2: Order priorities counted as high priority.

    Returns:
      cuDF DataFrame with columns l_shipmode, high_line_count, low_line_count,
      ordered by l_shipmode.
    """
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    receipt_lo_days = int(pd.to_datetime(receipt_lo).timestamp() // 86400)
    receipt_hi_days = int(pd.to_datetime(receipt_hi).timestamp() // 86400)

    shipmode_mask = df_lineitem["l_shipmode"].isin([shipmode1, shipmode2])

    li = df_lineitem.loc[
        shipmode_mask,
        ["l_orderkey", "l_commitdate", "l_receiptdate", "l_shipdate"],
    ].copy()
    li["l_shipmode_code"] = (
        df_lineitem.loc[shipmode_mask, "l_shipmode"] == shipmode2
    ).astype("int32")

    orders_small = cudf.DataFrame()
    orders_small["o_orderkey"] = df_orders["o_orderkey"]
    orders_small["o_orderpriority_high"] = (
        (df_orders["o_orderpriority"] == priority1)
        | (df_orders["o_orderpriority"] == priority2)
    ).astype("int32")

    joined = li.merge(
        orders_small,
        left_on="l_orderkey",
        right_on="o_orderkey",
        how="inner",
    )

    shipmode_t = torch.as_tensor(
        joined["l_shipmode_code"].to_cupy(),
        dtype=torch.int32,
    )
    priority_t = torch.as_tensor(
        joined["o_orderpriority_high"].to_cupy(),
        dtype=torch.int32,
    )
    l_commit_t = _to_epoch_days_tensor(joined["l_commitdate"])
    l_receipt_t = _to_epoch_days_tensor(joined["l_receiptdate"])
    l_ship_t = _to_epoch_days_tensor(joined["l_shipdate"])

    _, high_counts, low_counts = _query_core(
        shipmode_t,
        priority_t,
        l_commit_t,
        l_receipt_t,
        l_ship_t,
        receipt_lo_days,
        receipt_hi_days,
    )

    names = [shipmode1, shipmode2]
    ordered = sorted(range(2), key=lambda i: names[i])
    hc_host = high_counts.detach().cpu().tolist()
    lc_host = low_counts.detach().cpu().tolist()

    return cudf.DataFrame(
        {
            "l_shipmode": [names[i] for i in ordered],
            "high_line_count": [int(hc_host[i]) for i in ordered],
            "low_line_count": [int(lc_host[i]) for i in ordered],
        }
    )
