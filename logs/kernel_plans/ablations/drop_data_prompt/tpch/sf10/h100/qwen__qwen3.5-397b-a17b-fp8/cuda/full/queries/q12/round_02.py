import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 1024

__global__ void q12_kernel(
    const int32_t* __restrict__ shipmode_ptr,
    const int32_t* __restrict__ priority_ptr,
    const int32_t* __restrict__ commit_ptr,
    const int32_t* __restrict__ receipt_ptr,
    const int32_t* __restrict__ ship_ptr,
    int32_t receipt_lo,
    int32_t receipt_hi,
    int64_t* __restrict__ high_counts,
    int64_t* __restrict__ low_counts,
    int64_t n_elements
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n_elements) {
        int32_t commit = commit_ptr[idx];
        int32_t receipt = receipt_ptr[idx];
        int32_t ship = ship_ptr[idx];

        // Filter conditions: commit < receipt AND ship < commit AND receipt in range
        bool date_ok = (receipt >= receipt_lo) && (receipt < receipt_hi);
        bool order_ok = (commit < receipt) && (ship < commit);

        if (date_ok && order_ok) {
            int32_t mode = shipmode_ptr[idx];
            int32_t prio = priority_ptr[idx];
            
            if (mode == 0) {
                // MAIL
                if (prio == 1) {
                    atomicAdd(&high_counts[0], 1LL);
                } else {
                    atomicAdd(&low_counts[0], 1LL);
                }
            } else if (mode == 1) {
                // SHIP
                if (prio == 1) {
                    atomicAdd(&high_counts[1], 1LL);
                } else {
                    atomicAdd(&low_counts[1], 1LL);
                }
            }
        }
    }
}

std::vector<torch::Tensor> q12_launcher(
    torch::Tensor shipmode,
    torch::Tensor priority,
    torch::Tensor commit,
    torch::Tensor receipt,
    torch::Tensor ship,
    int32_t receipt_lo,
    int32_t receipt_hi
) {
    // Ensure CUDA and contiguous
    auto device = torch::kCUDA;
    shipmode = shipmode.to(device).contiguous();
    priority = priority.to(device).contiguous();
    commit = commit.to(device).contiguous();
    receipt = receipt.to(device).contiguous();
    ship = ship.to(device).contiguous();

    TORCH_CHECK(shipmode.scalar_type() == torch::kInt32, "shipmode must be int32");
    TORCH_CHECK(priority.scalar_type() == torch::kInt32, "priority must be int32");
    TORCH_CHECK(commit.scalar_type() == torch::kInt32, "commit must be int32");
    TORCH_CHECK(receipt.scalar_type() == torch::kInt32, "receipt must be int32");
    TORCH_CHECK(ship.scalar_type() == torch::kInt32, "ship must be int32");

    int64_t n = shipmode.numel();
    
    // Output tensors: 2 groups (MAIL=0, SHIP=1)
    auto options = torch::TensorOptions().dtype(torch::kInt64).device(device);
    auto high_counts = torch::zeros({2}, options);
    auto low_counts = torch::zeros({2}, options);

    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;

    q12_kernel<<<blocks, BLOCK_SIZE>>>(
        shipmode.data_ptr<int32_t>(),
        priority.data_ptr<int32_t>(),
        commit.data_ptr<int32_t>(),
        receipt.data_ptr<int32_t>(),
        ship.data_ptr<int32_t>(),
        receipt_lo,
        receipt_hi,
        high_counts.data_ptr<int64_t>(),
        low_counts.data_ptr<int64_t>(),
        n
    );

    // Check for errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(err));
    }

    // Synchronize to ensure completion
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(err));
    }

    return {high_counts, low_counts};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q12_launcher", &q12_launcher, "TPC-H Q12 fused kernel");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q12_cuda_")
    cu_path = os.path.join(tmpdir, "_q12_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    
    # H100 is sm_90
    return load(
        name="q12_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=True,
    )

# Load extension at module import
_EXT = _load_cuda()

def _launch_cuda(
    shipmode: torch.Tensor,
    priority: torch.Tensor,
    commit: torch.Tensor,
    receipt: torch.Tensor,
    ship: torch.Tensor,
    receipt_lo: int,
    receipt_hi: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    high, low = _EXT.q12_launcher(
        shipmode, priority, commit, receipt, ship, receipt_lo, receipt_hi
    )
    return high, low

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
                 Uses a fused CUDA kernel to filter and aggregate in one pass, reducing HBM traffic.
                 cuDF handles the join and string encoding; CUDA handles the scan and group-by.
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
    # Ensure consistent mapping: shipmode1 -> 0, shipmode2 -> 1
    shipmode_code = (joined["l_shipmode"] == shipmode2).astype("int32")
    
    # Encode priority: 1 if High (priority1 or priority2), else 0
    priority_high = (
        (joined["o_orderpriority"] == priority1)
        | (joined["o_orderpriority"] == priority2)
    ).astype("int32")

    # Convert dates to int32 epoch days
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

    high_counts, low_counts = _launch_cuda(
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
