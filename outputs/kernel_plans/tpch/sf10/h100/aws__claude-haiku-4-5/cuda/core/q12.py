import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>

#define BLOCK_SIZE 1024

__global__ void q12_kernel(
    const int32_t* __restrict__ shipmode_ptr,
    const int32_t* __restrict__ priority_ptr,
    const int32_t* __restrict__ commitdate_ptr,
    const int32_t* __restrict__ receiptdate_ptr,
    const int32_t* __restrict__ shipdate_ptr,
    int32_t receipt_lo,
    int32_t receipt_hi,
    unsigned long long* __restrict__ high_counts,
    unsigned long long* __restrict__ low_counts,
    int64_t n_elements
) {
    __shared__ unsigned long long block_high[2];
    __shared__ unsigned long long block_low[2];
    
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (tid < 2) {
        block_high[tid] = 0;
        block_low[tid] = 0;
    }
    __syncthreads();
    
    unsigned long long my_high[2] = {0, 0};
    unsigned long long my_low[2] = {0, 0};
    
    if (gid < n_elements) {
        int32_t commit = commitdate_ptr[gid];
        int32_t receipt = receiptdate_ptr[gid];
        int32_t ship = shipdate_ptr[gid];
        int32_t mode = shipmode_ptr[gid];
        int32_t prio = priority_ptr[gid];
        
        bool keep = (commit < receipt) && (ship < commit) 
                 && (receipt >= receipt_lo) && (receipt < receipt_hi);
        
        if (keep && mode >= 0 && mode < 2) {
            if (prio == 1) {
                my_high[mode] += 1;
            } else {
                my_low[mode] += 1;
            }
        }
    }
    
    atomicAdd(&block_high[0], my_high[0]);
    atomicAdd(&block_high[1], my_high[1]);
    atomicAdd(&block_low[0], my_low[0]);
    atomicAdd(&block_low[1], my_low[1]);
    
    __syncthreads();
    
    if (tid < 2) {
        atomicAdd(&high_counts[tid], block_high[tid]);
        atomicAdd(&low_counts[tid], block_low[tid]);
    }
}

void q12_launcher(
    torch::Tensor shipmode,
    torch::Tensor priority,
    torch::Tensor commitdate,
    torch::Tensor receiptdate,
    torch::Tensor shipdate,
    int32_t receipt_lo,
    int32_t receipt_hi,
    torch::Tensor high_counts_out,
    torch::Tensor low_counts_out
) {
    TORCH_CHECK(shipmode.scalar_type() == torch::kInt32);
    TORCH_CHECK(priority.scalar_type() == torch::kInt32);
    TORCH_CHECK(commitdate.scalar_type() == torch::kInt32);
    TORCH_CHECK(receiptdate.scalar_type() == torch::kInt32);
    TORCH_CHECK(shipdate.scalar_type() == torch::kInt32);
    
    shipmode = shipmode.contiguous().cuda();
    priority = priority.contiguous().cuda();
    commitdate = commitdate.contiguous().cuda();
    receiptdate = receiptdate.contiguous().cuda();
    shipdate = shipdate.contiguous().cuda();
    
    int64_t n = shipmode.numel();
    auto high_counts = torch::zeros({2}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA));
    auto low_counts = torch::zeros({2}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA));
    
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    q12_kernel<<<blocks, BLOCK_SIZE>>>(
        shipmode.data_ptr<int32_t>(),
        priority.data_ptr<int32_t>(),
        commitdate.data_ptr<int32_t>(),
        receiptdate.data_ptr<int32_t>(),
        shipdate.data_ptr<int32_t>(),
        receipt_lo,
        receipt_hi,
        reinterpret_cast<unsigned long long*>(high_counts.data_ptr<int64_t>()),
        reinterpret_cast<unsigned long long*>(low_counts.data_ptr<int64_t>()),
        n
    );
    
    high_counts_out.copy_(high_counts);
    low_counts_out.copy_(low_counts);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q12_launcher", &q12_launcher, "TPC-H Q12 fused filter+aggregate (CUDA)");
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

def _launch_q12(
    shipmode_t: torch.Tensor,
    priority_t: torch.Tensor,
    commitdate_t: torch.Tensor,
    receiptdate_t: torch.Tensor,
    shipdate_t: torch.Tensor,
    receipt_lo_days: int,
    receipt_hi_days: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Launch fused CUDA kernel for Q12: filter + per-group aggregation.
    - One kernel pass: coalesced loads, block-level atomic aggregation.
    - Outputs: group_ids (0=MAIL, 1=SHIP), high_counts, low_counts (int64).
    """
    device = shipmode_t.device
    high_counts = torch.zeros(2, dtype=torch.int64, device=device)
    low_counts = torch.zeros(2, dtype=torch.int64, device=device)
    
    _EXT.q12_launcher(
        shipmode_t,
        priority_t,
        commitdate_t,
        receiptdate_t,
        shipdate_t,
        receipt_lo_days,
        receipt_hi_days,
        high_counts,
        low_counts,
    )
    
    group_ids = torch.arange(2, device=device, dtype=torch.int64)
    return group_ids, high_counts, low_counts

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
    Hot path: fused filter + aggregation via CUDA kernel.
    
    Input:
      l_shipmode_code: int32, 0=MAIL or 1=SHIP
      o_orderpriority_high: int32, 1=high priority, 0=low
      l_commitdate, l_receiptdate, l_shipdate: int32 epoch days
      receipt_lo_days, receipt_hi_days: int, epoch day bounds
    
    Output: (group_ids, high_counts, low_counts)
      group_ids: [0, 1] (MAIL, SHIP)
      high_counts, low_counts: int64 counts per group
    
    Strategy: Single CUDA kernel fuses predicates + block-level reduction.
    """
    return _launch_q12(
        l_shipmode_code,
        o_orderpriority_high,
        l_commitdate,
        l_receiptdate,
        l_shipdate,
        receipt_lo_days,
        receipt_hi_days,
    )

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
