import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 256

__global__ void q12_kernel(
    const int32_t* __restrict__ shipmode_code,
    const int32_t* __restrict__ priority_high,
    const int32_t* __restrict__ l_commitdate,
    const int32_t* __restrict__ l_receiptdate,
    const int32_t* __restrict__ l_shipdate,
    int32_t receipt_lo,
    int32_t receipt_hi,
    int64_t* __restrict__ out_high,  // [2]
    int64_t* __restrict__ out_low,   // [2]
    int64_t n
) {
    // shared accumulators per group (2 groups)
    __shared__ int64_t sh_high[2];
    __shared__ int64_t sh_low[2];
    if (threadIdx.x < 2) {
        sh_high[threadIdx.x] = 0;
        sh_low[threadIdx.x] = 0;
    }
    __syncthreads();

    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;

    int64_t local_h0 = 0, local_h1 = 0, local_l0 = 0, local_l1 = 0;

    for (int64_t i = idx; i < n; i += stride) {
        int32_t commit = l_commitdate[i];
        int32_t receipt = l_receiptdate[i];
        int32_t ship = l_shipdate[i];
        bool keep = (commit < receipt) && (ship < commit)
                 && (receipt >= receipt_lo) && (receipt < receipt_hi);
        if (keep) {
            int32_t code = shipmode_code[i];
            int32_t hi = priority_high[i];
            if (code == 0) {
                local_h0 += hi;
                local_l0 += (1 - hi);
            } else {
                local_h1 += hi;
                local_l1 += (1 - hi);
            }
        }
    }

    atomicAdd((unsigned long long*)&sh_high[0], (unsigned long long)local_h0);
    atomicAdd((unsigned long long*)&sh_high[1], (unsigned long long)local_h1);
    atomicAdd((unsigned long long*)&sh_low[0],  (unsigned long long)local_l0);
    atomicAdd((unsigned long long*)&sh_low[1],  (unsigned long long)local_l1);
    __syncthreads();

    if (threadIdx.x == 0) {
        atomicAdd((unsigned long long*)&out_high[0], (unsigned long long)sh_high[0]);
        atomicAdd((unsigned long long*)&out_high[1], (unsigned long long)sh_high[1]);
        atomicAdd((unsigned long long*)&out_low[0],  (unsigned long long)sh_low[0]);
        atomicAdd((unsigned long long*)&out_low[1],  (unsigned long long)sh_low[1]);
    }
}

std::vector<torch::Tensor> q12_launcher(
    torch::Tensor shipmode_code,
    torch::Tensor priority_high,
    torch::Tensor l_commitdate,
    torch::Tensor l_receiptdate,
    torch::Tensor l_shipdate,
    int64_t receipt_lo,
    int64_t receipt_hi
) {
    TORCH_CHECK(shipmode_code.is_cuda(), "shipmode_code must be cuda");
    shipmode_code = shipmode_code.contiguous();
    priority_high = priority_high.contiguous();
    l_commitdate = l_commitdate.contiguous();
    l_receiptdate = l_receiptdate.contiguous();
    l_shipdate = l_shipdate.contiguous();

    int64_t n = shipmode_code.numel();
    auto opts = torch::TensorOptions().dtype(torch::kInt64).device(shipmode_code.device());
    auto out_high = torch::zeros({2}, opts);
    auto out_low = torch::zeros({2}, opts);

    if (n > 0) {
        int max_blocks = 4096;
        int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
        if (blocks > max_blocks) blocks = max_blocks;
        if (blocks < 1) blocks = 1;

        q12_kernel<<<blocks, BLOCK_SIZE>>>(
            shipmode_code.data_ptr<int32_t>(),
            priority_high.data_ptr<int32_t>(),
            l_commitdate.data_ptr<int32_t>(),
            l_receiptdate.data_ptr<int32_t>(),
            l_shipdate.data_ptr<int32_t>(),
            (int32_t)receipt_lo,
            (int32_t)receipt_hi,
            out_high.data_ptr<int64_t>(),
            out_low.data_ptr<int64_t>(),
            n
        );
    }

    return {out_high, out_low};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q12_launcher", &q12_launcher, "TPC-H Q12 fused filter+groupby (CUDA)");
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
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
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
    """
    Fused CUDA kernel: filter (commit<receipt, ship<commit, receipt in [lo,hi))
    + 2-group aggregation on shipmode_code in {0,1} producing high/low counts.
    Single HBM pass; block-local accumulators flushed once per block to globals.
    """
    out_high, out_low = _EXT.q12_launcher(
        l_shipmode_code.to(torch.int32),
        o_orderpriority_high.to(torch.int32),
        l_commitdate.to(torch.int32),
        l_receiptdate.to(torch.int32),
        l_shipdate.to(torch.int32),
        int(receipt_lo_days),
        int(receipt_hi_days),
    )
    group_ids = torch.arange(2, device=l_shipmode_code.device, dtype=torch.int64)
    return group_ids, out_high, out_low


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
    SQL: SELECT l_shipmode, SUM(CASE WHEN o_orderpriority IN ('1-URGENT','2-HIGH') THEN 1 ELSE 0 END) AS high_line_count,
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
