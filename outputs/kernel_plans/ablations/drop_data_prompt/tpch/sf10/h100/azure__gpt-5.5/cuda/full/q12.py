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

#define BLOCK_SIZE 1024

__global__ void q12_date_counts_kernel(
    const int32_t* __restrict__ shipmode_code,
    const int32_t* __restrict__ priority_high,
    const int32_t* __restrict__ commit_days,
    const int32_t* __restrict__ receipt_days,
    const int32_t* __restrict__ ship_days,
    int32_t receipt_lo_days,
    int32_t receipt_hi_days,
    unsigned long long* __restrict__ out_counts,
    int64_t n_elements
) {
    // Layout: [high_MAIL_or_group0, high_SHIP_or_group1, low_group0, low_group1]
    __shared__ unsigned long long sh[4][BLOCK_SIZE];

    const int tid = threadIdx.x;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;

    sh[0][tid] = 0ULL;
    sh[1][tid] = 0ULL;
    sh[2][tid] = 0ULL;
    sh[3][tid] = 0ULL;

    if (idx < n_elements) {
        const int32_t cd = commit_days[idx];
        const int32_t rd = receipt_days[idx];
        const int32_t sd = ship_days[idx];

        const bool keep =
            (cd < rd) &&
            (sd < cd) &&
            (rd >= receipt_lo_days) &&
            (rd < receipt_hi_days);

        // Load group/priority only for rows that survive the date predicates.
        if (keep) {
            const int32_t mode = shipmode_code[idx];      // 0 = shipmode1, 1 = shipmode2
            const int32_t is_high = priority_high[idx];   // 0/1
            if (is_high != 0) {
                sh[mode][tid] = 1ULL;
            } else {
                sh[2 + mode][tid] = 1ULL;
            }
        }
    }

    __syncthreads();

    for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sh[0][tid] += sh[0][tid + stride];
            sh[1][tid] += sh[1][tid + stride];
            sh[2][tid] += sh[2][tid + stride];
            sh[3][tid] += sh[3][tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(out_counts + 0, sh[0][0]);
        atomicAdd(out_counts + 1, sh[1][0]);
        atomicAdd(out_counts + 2, sh[2][0]);
        atomicAdd(out_counts + 3, sh[3][0]);
    }
}

torch::Tensor q12_counts_launcher(
    torch::Tensor shipmode_code,
    torch::Tensor priority_high,
    torch::Tensor commit_days,
    torch::Tensor receipt_days,
    torch::Tensor ship_days,
    int32_t receipt_lo_days,
    int32_t receipt_hi_days
) {
    TORCH_CHECK(shipmode_code.is_cuda(), "shipmode_code must be a CUDA tensor");
    TORCH_CHECK(priority_high.is_cuda(), "priority_high must be a CUDA tensor");
    TORCH_CHECK(commit_days.is_cuda(), "commit_days must be a CUDA tensor");
    TORCH_CHECK(receipt_days.is_cuda(), "receipt_days must be a CUDA tensor");
    TORCH_CHECK(ship_days.is_cuda(), "ship_days must be a CUDA tensor");

    TORCH_CHECK(shipmode_code.scalar_type() == at::kInt, "shipmode_code must be int32");
    TORCH_CHECK(priority_high.scalar_type() == at::kInt, "priority_high must be int32");
    TORCH_CHECK(commit_days.scalar_type() == at::kInt, "commit_days must be int32");
    TORCH_CHECK(receipt_days.scalar_type() == at::kInt, "receipt_days must be int32");
    TORCH_CHECK(ship_days.scalar_type() == at::kInt, "ship_days must be int32");

    shipmode_code = shipmode_code.contiguous();
    priority_high = priority_high.contiguous();
    commit_days = commit_days.contiguous();
    receipt_days = receipt_days.contiguous();
    ship_days = ship_days.contiguous();

    const int64_t n = shipmode_code.numel();
    TORCH_CHECK(priority_high.numel() == n, "priority_high length mismatch");
    TORCH_CHECK(commit_days.numel() == n, "commit_days length mismatch");
    TORCH_CHECK(receipt_days.numel() == n, "receipt_days length mismatch");
    TORCH_CHECK(ship_days.numel() == n, "ship_days length mismatch");

    auto out = torch::zeros({4}, shipmode_code.options().dtype(at::kLong));

    if (n > 0) {
        const int blocks = static_cast<int>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
        q12_date_counts_kernel<<<blocks, BLOCK_SIZE, 0, at::cuda::getCurrentCUDAStream()>>>(
            shipmode_code.data_ptr<int32_t>(),
            priority_high.data_ptr<int32_t>(),
            commit_days.data_ptr<int32_t>(),
            receipt_days.data_ptr<int32_t>(),
            ship_days.data_ptr<int32_t>(),
            receipt_lo_days,
            receipt_hi_days,
            reinterpret_cast<unsigned long long*>(out.data_ptr<int64_t>()),
            n
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q12_counts_launcher", &q12_counts_launcher, "TPC-H Q12 fused date filter and two-group count aggregation (CUDA)");
}
'''


def _load_cuda() -> Any:
    """Compile the CUDA extension once at module import; the query hot scan runs in this extension."""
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
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


_EXT = _load_cuda()


def _date_days_i32(series: cudf.Series) -> cudf.Series:
    """Convert a cuDF datetime64[s] column to int32 epoch days on GPU using cuDF primitives."""
    return ((series.astype("int64") // 86400).astype("int32"))


def _series_to_torch_i32(series: cudf.Series) -> torch.Tensor:
    """Create a CUDA torch int32 tensor view/copy from a cuDF Series through CuPy/DLPack-compatible storage."""
    return torch.as_tensor(series.to_cupy(), dtype=torch.int32)


def _launch_q12_counts(
    l_shipmode_code: torch.Tensor,
    o_orderpriority_high: torch.Tensor,
    l_commitdate_days: torch.Tensor,
    l_receiptdate_days: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    receipt_lo_days: int,
    receipt_hi_days: int,
) -> torch.Tensor:
    """
    Run the fused CUDA hot path.

    The kernel performs the remaining lineitem date predicates and the two fixed GROUP BY
    count aggregations in one coalesced pass, using shared-memory block reductions and only
    four global atomics per block. This replaces the reference's eager Torch mask materialization,
    filtered gathers, and scatter_add temporaries.
    """
    return _EXT.q12_counts_launcher(
        l_shipmode_code,
        o_orderpriority_high,
        l_commitdate_days,
        l_receiptdate_days,
        l_shipdate_days,
        int(receipt_lo_days),
        int(receipt_hi_days),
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
    CUDA implementation of the reference tensor core.

    Input tensors are already compact joined columns on GPU. CUDA fuses filter and aggregation
    into one memory-bound scan, avoiding Torch boolean masks, materialized filtered columns, and
    scatter_add launches.
    """
    counts = _launch_q12_counts(
        l_shipmode_code,
        o_orderpriority_high,
        l_commitdate,
        l_receiptdate,
        l_shipdate,
        receipt_lo_days,
        receipt_hi_days,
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
      TPC-H Q12. cuDF handles string predicates, column pruning, priority/shipmode encoding,
      date-to-day conversion, and the hash join. The post-join bulk filter and fixed two-group
      count aggregation run in a hand-written CUDA kernel. This is faster than the reference
      tensor path because it scans the joined columns once, conditionally loads group/priority
      only for rows passing date predicates, avoids materialized masks/gathers, and uses
      shared-memory reductions with one global atomic per count per block.

    Params:
      tables: dict containing cuDF DataFrames "orders" and "lineitem".
      shipmode1, shipmode2: shipping modes to include; group code 0 maps to shipmode1 and
        group code 1 maps to shipmode2, then rows are ordered alphabetically by ship mode.
      receipt_lo, receipt_hi: half-open receipt date range.
      priority1, priority2: order priorities counted as high priority.
    """
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    receipt_lo_days = int(pd.to_datetime(receipt_lo).timestamp() // 86400)
    receipt_hi_days = int(pd.to_datetime(receipt_hi).timestamp() // 86400)

    # cuDF: string filtering and column pruning before the join reduce join payload versus
    # joining full TPC-H tables. Dates are converted to int32 epoch days before joining so the
    # CUDA hot path reads compact 4-byte columns.
    shipmode_col = df_lineitem["l_shipmode"]
    ship_mask = shipmode_col.isin([shipmode1, shipmode2])
    filtered_shipmode = shipmode_col[ship_mask]

    li = cudf.DataFrame()
    li["l_orderkey"] = df_lineitem["l_orderkey"][ship_mask]
    li["__shipmode_code"] = (filtered_shipmode == shipmode2).astype("int32")
    li["__commit_days"] = _date_days_i32(df_lineitem["l_commitdate"][ship_mask])
    li["__receipt_days"] = _date_days_i32(df_lineitem["l_receiptdate"][ship_mask])
    li["__ship_days"] = _date_days_i32(df_lineitem["l_shipdate"][ship_mask])

    orders_small = cudf.DataFrame()
    orders_small["o_orderkey"] = df_orders["o_orderkey"]
    orders_small["__priority_high"] = (
        (df_orders["o_orderpriority"] == priority1)
        | (df_orders["o_orderpriority"] == priority2)
    ).astype("int32")

    joined = li.merge(
        orders_small,
        left_on="l_orderkey",
        right_on="o_orderkey",
        how="inner",
    )

    shipmode_t = _series_to_torch_i32(joined["__shipmode_code"])
    priority_t = _series_to_torch_i32(joined["__priority_high"])
    commit_t = _series_to_torch_i32(joined["__commit_days"])
    receipt_t = _series_to_torch_i32(joined["__receipt_days"])
    ship_t = _series_to_torch_i32(joined["__ship_days"])

    _, high_counts, low_counts = _query_core(
        shipmode_t,
        priority_t,
        commit_t,
        receipt_t,
        ship_t,
        receipt_lo_days,
        receipt_hi_days,
    )

    names = [shipmode1, shipmode2]
    ordered = sorted(range(2), key=lambda i: names[i])

    hc_host = high_counts.cpu().tolist()
    lc_host = low_counts.cpu().tolist()

    return cudf.DataFrame(
        {
            "l_shipmode": [names[i] for i in ordered],
            "high_line_count": [int(hc_host[i]) for i in ordered],
            "low_line_count": [int(lc_host[i]) for i in ordered],
        }
    )
