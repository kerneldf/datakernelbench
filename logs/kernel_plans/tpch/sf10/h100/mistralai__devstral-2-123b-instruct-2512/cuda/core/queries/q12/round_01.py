import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <c10/cuda/CUDAFunctions.h>
#include <ATen/cuda/CUDAContext.h>

#define BLOCK_SIZE 1024

__global__ void q12_kernel(
    const int32_t* __restrict__ shipmode_ptr,
    const int32_t* __restrict__ priority_ptr,
    const int32_t* __restrict__ commitdate_ptr,
    const int32_t* __restrict__ receiptdate_ptr,
    const int32_t* __restrict__ shipdate_ptr,
    int32_t receipt_lo,
    int32_t receipt_hi,
    int64_t* __restrict__ high_count_ptr,
    int64_t* __restrict__ low_count_ptr,
    int64_t n_elements
) {
    __shared__ int64_t block_high[2][BLOCK_SIZE/32];
    __shared__ int64_t block_low[2][BLOCK_SIZE/32];

    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t warp_id = threadIdx.x / 32;
    int32_t lane_id = threadIdx.x % 32;

    int64_t high = 0;
    int64_t low = 0;

    if (idx < n_elements) {
        int32_t cm = commitdate_ptr[idx];
        int32_t rc = receiptdate_ptr[idx];
        int32_t sh = shipdate_ptr[idx];

        bool keep = (rc > cm) && (sh < cm) && (rc >= receipt_lo) && (rc < receipt_hi);
        if (keep) {
            int32_t mode = shipmode_ptr[idx];
            int32_t high_bit = priority_ptr[idx];
            if (mode < 2) {
                if (high_bit) {
                    high = 1;
                } else {
                    low = 1;
                }
            }
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        high += __shfl_down_sync(0xFFFFFFFF, high, offset);
        low += __shfl_down_sync(0xFFFFFFFF, low, offset);
    }

    if (lane_id == 0) {
        block_high[0][warp_id] = high;
        block_low[0][warp_id] = low;
    }
    __syncthreads();

    if (warp_id == 0 && lane_id < 32) {
        high = block_high[0][lane_id];
        low = block_low[0][lane_id];
        for (int offset = 16; offset > 0; offset >>= 1) {
            high += __shfl_down_sync(0xFFFFFFFF, high, offset);
            low += __shfl_down_sync(0xFFFFFFFF, low, offset);
        }
        if (lane_id == 0) {
            atomicAdd(&high_count_ptr[shipmode_ptr[idx]], high);
            atomicAdd(&low_count_ptr[shipmode_ptr[idx]], low);
        }
    }
}

std::vector<torch::Tensor> q12_launcher(
    torch::Tensor shipmode_code,
    torch::Tensor priority_high,
    torch::Tensor commitdate_days,
    torch::Tensor receiptdate_days,
    torch::Tensor shipdate_days,
    int32_t receipt_lo_days,
    int32_t receipt_hi_days
) {
    TORCH_CHECK(shipmode_code.scalar_type() == torch::kInt32);
    TORCH_CHECK(priority_high.scalar_type() == torch::kInt32);
    TORCH_CHECK(commitdate_days.scalar_type() == torch::kInt32);
    TORCH_CHECK(receiptdate_days.scalar_type() == torch::kInt32);
    TORCH_CHECK(shipdate_days.scalar_type() == torch::kInt32);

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

    int64_t n = commitdate_days.numel();
    auto high_count = torch::zeros({2}, shipmode_code.options().dtype(torch::kInt64));
    auto low_count = torch::zeros({2}, shipmode_code.options().dtype(torch::kInt64));

    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    q12_kernel<<<blocks, BLOCK_SIZE>>>(
        shipmode_code.data_ptr<int32_t>(),
        priority_high.data_ptr<int32_t>(),
        commitdate_days.data_ptr<int32_t>(),
        receiptdate_days.data_ptr<int32_t>(),
        shipdate_days.data_ptr<int32_t>(),
        receipt_lo_days,
        receipt_hi_days,
        high_count.data_ptr<int64_t>(),
        low_count.data_ptr<int64_t>(),
        n
    );
    return {high_count, low_count};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q12_launcher", &q12_launcher, "TPC-H Q12 line counts per shipmode (CUDA)");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q12_cuda_")
    cu_path = os.path.join(tmpdir, "_q12_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q12_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90", "--use_fast_math"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()

def _query_core(
    l_shipmode_code: torch.Tensor,
    o_orderpriority_high: torch.Tensor,
    l_commitdate: torch.Tensor,
    l_receiptdate: torch.Tensor,
    l_shipdate: torch.Tensor,
    receipt_lo_days: int,
    receipt_hi_days: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    high_count, low_count = _EXT.q12_launcher(
        l_shipmode_code.int(),
        o_orderpriority_high.int(),
        l_commitdate.int(),
        l_receiptdate.int(),
        l_shipdate.int(),
        receipt_lo_days,
        receipt_hi_days,
    )
    group_ids = torch.arange(2, dtype=torch.int64, device=l_shipmode_code.device)
    return group_ids, high_count.view(-1), low_count.view(-1)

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
    SQL: SELECT l_shipmode,
         SUM(CASE WHEN o_orderpriority IN ('1-URGENT','2-HIGH') THEN 1 ELSE 0 END) AS high_line_count,
         SUM(CASE WHEN o_orderpriority NOT IN ('1-URGENT','2-HIGH') THEN 1 ELSE 0 END) AS low_line_count
         FROM orders, lineitem WHERE o_orderkey = l_orderkey AND l_shipmode IN ('MAIL','SHIP')
         AND l_commitdate < l_receiptdate AND l_shipdate < l_commitdate
         AND l_receiptdate >= '1994-01-01' AND l_receiptdate < '1995-01-01'
         GROUP BY l_shipmode ORDER BY l_shipmode;
    Description: TPC-H Q12 - counts urgent vs non-urgent orders by ship mode.
    Params:
      shipmode1, shipmode2 (str): allowed shipping modes.
      receipt_lo, receipt_hi (str): receipt date range.
      priority1, priority2 (str): high-priority order priority values.
    """
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    receipt_lo_days = int(pd.to_datetime(receipt_lo).timestamp() // 86400)
    receipt_hi_days = int(pd.to_datetime(receipt_hi).timestamp() // 86400)

    # Pre-filter lineitem on shipmode (reduces join size)
    li = df_lineitem[df_lineitem["l_shipmode"].isin([shipmode1, shipmode2])]

    joined = li.merge(df_orders, left_on="l_orderkey", right_on="o_orderkey")

    # Encode shipmode: MAIL=0, SHIP=1
    shipmode_code = (joined["l_shipmode"] == shipmode2).astype("int32")
    priority_high = (
        (joined["o_orderpriority"] == priority1)
        | (joined["o_orderpriority"] == priority2)
    ).astype("int32")

    l_commit_t = torch.as_tensor(
        ((joined["l_commitdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    l_receipt_t = torch.as_tensor(
        ((joined["l_receiptdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    l_ship_t = torch.as_tensor(
        ((joined["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    shipmode_t = torch.as_tensor(shipmode_code.to_cupy(), dtype=torch.int32)
    priority_t = torch.as_tensor(priority_high.to_cupy(), dtype=torch.int32)

    group_ids, high_counts, low_counts = _query_core(
        shipmode_t,
        priority_t,
        l_commit_t,
        l_receipt_t,
        l_ship_t,
        receipt_lo_days,
        receipt_hi_days,
    )

    # Decode group ids back to strings; order alphabetically (MAIL < SHIP)
    names = [shipmode1, shipmode2]  # index 0 -> MAIL, 1 -> SHIP
    ordered = sorted(range(2), key=lambda i: names[i])
    hc_host = high_counts.cpu().tolist()
    lc_host = low_counts.cpu().tolist()

    result = cudf.DataFrame({
        "l_shipmode": [names[i] for i in ordered],
        "high_line_count": [hc_host[i] for i in ordered],
        "low_line_count": [lc_host[i] for i in ordered],
    })
    return result
