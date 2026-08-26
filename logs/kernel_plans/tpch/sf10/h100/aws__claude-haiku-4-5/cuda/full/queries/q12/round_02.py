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
    __shared__ unsigned long long high_mail[BLOCK_SIZE];
    __shared__ unsigned long long low_mail[BLOCK_SIZE];
    __shared__ unsigned long long high_ship[BLOCK_SIZE];
    __shared__ unsigned long long low_ship[BLOCK_SIZE];
    
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long my_high_mail = 0, my_low_mail = 0;
    unsigned long long my_high_ship = 0, my_low_ship = 0;
    
    if (idx < n_elements) {
        int32_t mode = shipmode_ptr[idx];
        int32_t priority = priority_ptr[idx];
        int32_t cd = commitdate_ptr[idx];
        int32_t rd = receiptdate_ptr[idx];
        int32_t sd = shipdate_ptr[idx];
        
        bool keep = (cd < rd) && (sd < cd) && (rd >= receipt_lo) && (rd < receipt_hi);
        
        if (keep) {
            if (mode == 0) {  // MAIL
                if (priority == 1) {
                    my_high_mail = 1;
                } else {
                    my_low_mail = 1;
                }
            } else {  // SHIP (mode == 1)
                if (priority == 1) {
                    my_high_ship = 1;
                } else {
                    my_low_ship = 1;
                }
            }
        }
    }
    
    high_mail[threadIdx.x] = my_high_mail;
    low_mail[threadIdx.x] = my_low_mail;
    high_ship[threadIdx.x] = my_high_ship;
    low_ship[threadIdx.x] = my_low_ship;
    __syncthreads();
    
    // Tree reduce
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            high_mail[threadIdx.x] += high_mail[threadIdx.x + s];
            low_mail[threadIdx.x] += low_mail[threadIdx.x + s];
            high_ship[threadIdx.x] += high_ship[threadIdx.x + s];
            low_ship[threadIdx.x] += low_ship[threadIdx.x + s];
        }
        __syncthreads();
    }
    
    if (threadIdx.x == 0) {
        atomicAdd(&high_counts[0], high_mail[0]);
        atomicAdd(&low_counts[0], low_mail[0]);
        atomicAdd(&high_counts[1], high_ship[0]);
        atomicAdd(&low_counts[1], low_ship[0]);
    }
}

void q12_launcher(
    torch::Tensor shipmode,
    torch::Tensor priority,
    torch::Tensor commitdate_days,
    torch::Tensor receiptdate_days,
    torch::Tensor shipdate_days,
    int32_t receipt_lo,
    int32_t receipt_hi,
    torch::Tensor high_counts_out,
    torch::Tensor low_counts_out
) {
    TORCH_CHECK(shipmode.scalar_type() == torch::kInt32);
    TORCH_CHECK(priority.scalar_type() == torch::kInt32);
    TORCH_CHECK(commitdate_days.scalar_type() == torch::kInt32);
    TORCH_CHECK(receiptdate_days.scalar_type() == torch::kInt32);
    TORCH_CHECK(shipdate_days.scalar_type() == torch::kInt32);
    
    if (!shipmode.is_cuda()) shipmode = shipmode.cuda();
    if (!priority.is_cuda()) priority = priority.cuda();
    if (!commitdate_days.is_cuda()) commitdate_days = commitdate_days.cuda();
    if (!receiptdate_days.is_cuda()) receiptdate_days = receiptdate_days.cuda();
    if (!shipdate_days.is_cuda()) shipdate_days = shipdate_days.cuda();
    if (!high_counts_out.is_cuda()) high_counts_out = high_counts_out.cuda();
    if (!low_counts_out.is_cuda()) low_counts_out = low_counts_out.cuda();
    
    shipmode = shipmode.contiguous();
    priority = priority.contiguous();
    commitdate_days = commitdate_days.contiguous();
    receiptdate_days = receiptdate_days.contiguous();
    shipdate_days = shipdate_days.contiguous();
    high_counts_out = high_counts_out.contiguous();
    low_counts_out = low_counts_out.contiguous();
    
    int64_t n = shipmode.numel();
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    q12_kernel<<<blocks, BLOCK_SIZE>>>(
        shipmode.data_ptr<int32_t>(),
        priority.data_ptr<int32_t>(),
        commitdate_days.data_ptr<int32_t>(),
        receiptdate_days.data_ptr<int32_t>(),
        shipdate_days.data_ptr<int32_t>(),
        receipt_lo, receipt_hi,
        (unsigned long long*)high_counts_out.data_ptr<int64_t>(),
        (unsigned long long*)low_counts_out.data_ptr<int64_t>(),
        n
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q12_launcher", &q12_launcher, "TPC-H Q12 fused filter+aggregate");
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
    Uses fused CUDA kernel for filter+aggregate on joined data.
    Joins on cuDF (orders ⨝ lineitem), pre-filters shipmode to reduce join size,
    then launches single fused CUDA kernel for 4-way date comparison and priority aggregation.
    Avoids multiple cuDF passes and materializes aggregates directly on GPU using block-level
    shared-memory reduction followed by atomic adds per block (not per thread).
    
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
    # Encode priority: high-priority=1, low-priority=0
    priority_high = (
        (joined["o_orderpriority"] == priority1)
        | (joined["o_orderpriority"] == priority2)
    ).astype("int32")

    # Convert dates to int32 epoch days
    l_commit_t = torch.as_tensor(
        ((joined["l_commitdate"].astype("int64") // 86400).astype("int32")).to_cupy(),
        dtype=torch.int32,
        device="cuda"
    )
    l_receipt_t = torch.as_tensor(
        ((joined["l_receiptdate"].astype("int64") // 86400).astype("int32")).to_cupy(),
        dtype=torch.int32,
        device="cuda"
    )
    l_ship_t = torch.as_tensor(
        ((joined["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy(),
        dtype=torch.int32,
        device="cuda"
    )
    shipmode_t = torch.as_tensor(shipmode_code.to_cupy(), dtype=torch.int32, device="cuda")
    priority_t = torch.as_tensor(priority_high.to_cupy(), dtype=torch.int32, device="cuda")

    # Allocate output tensors on GPU (int64, but will be cast to unsigned long long in kernel)
    high_counts = torch.zeros(2, dtype=torch.int64, device="cuda")
    low_counts = torch.zeros(2, dtype=torch.int64, device="cuda")

    # Launch fused kernel
    _EXT.q12_launcher(
        shipmode_t,
        priority_t,
        l_commit_t,
        l_receipt_t,
        l_ship_t,
        receipt_lo_days,
        receipt_hi_days,
        high_counts,
        low_counts,
    )

    # Copy results to host
    hc_host = high_counts.cpu().tolist()
    lc_host = low_counts.cpu().tolist()

    # Decode group ids back to strings; order alphabetically (MAIL < SHIP)
    names = [shipmode1, shipmode2]  # index 0 -> MAIL, 1 -> SHIP
    ordered = sorted(range(2), key=lambda i: names[i])

    result = cudf.DataFrame({
        "l_shipmode": [names[i] for i in ordered],
        "high_line_count": [hc_host[i] for i in ordered],
        "low_line_count": [lc_host[i] for i in ordered],
    })
    return result
