import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 1024
#define NUM_GROUPS 2  // MAIL=0, SHIP=1
#define NUM_COUNTERS (NUM_GROUPS * 2)  // per group: high=0, low=1

// Fused kernel: filter (dates) + project (shipmode, priority) + aggregate (counts)
// Memory-bound optimization: single pass through data, coalesced access, 
// shared-memory block reduction, one atomicAdd per block per counter
__global__ void q12_kernel(
    const int32_t* __restrict__ shipmode_ptr,    // 0=MAIL, 1=SHIP
    const int32_t* __restrict__ priority_ptr,    // 1=high, 0=low
    const int32_t* __restrict__ commit_ptr,      // epoch days
    const int32_t* __restrict__ receipt_ptr,     // epoch days
    const int32_t* __restrict__ ship_ptr,        // epoch days
    int32_t receipt_lo,
    int32_t receipt_hi,
    unsigned long long* __restrict__ out_ptr,    // 4 counters: [MAIL_high, MAIL_low, SHIP_high, SHIP_low]
    int64_t n_elements
) {
    // Shared memory: NUM_COUNTERS * BLOCK_SIZE unsigned long long values
    // Layout: counter[g * BLOCK_SIZE + tid] = thread tid's contribution to counter g
    __shared__ unsigned long long shm[NUM_COUNTERS * BLOCK_SIZE];
    
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;
    
    // Initialize shared memory and compute per-thread contributions
    for (int g = 0; g < NUM_COUNTERS; g++) {
        unsigned long long val = 0;
        if (idx < n_elements) {
            int32_t commit_date = commit_ptr[idx];
            int32_t receipt_date = receipt_ptr[idx];
            int32_t ship_date = ship_ptr[idx];
            
            // Apply date filters: commit < receipt, ship < commit, receipt in [lo, hi)
            bool date_filter = (commit_date < receipt_date) &&
                              (ship_date < commit_date) &&
                              (receipt_date >= receipt_lo) &&
                              (receipt_date < receipt_hi);
            
            if (date_filter) {
                int32_t shipmode = shipmode_ptr[idx];
                int32_t priority = priority_ptr[idx];
                
                if (shipmode >= 0 && shipmode < NUM_GROUPS) {
                    // counter_idx: group*2 + (0=high, 1=low)
                    int counter_idx = shipmode * 2 + (priority == 1 ? 0 : 1);
                    if (counter_idx == g) {
                        val = 1;
                    }
                }
            }
        }
        shm[g * BLOCK_SIZE + tid] = val;
    }
    __syncthreads();
    
    // Tree reduction for each counter, then atomicAdd to global output
    for (int g = 0; g < NUM_COUNTERS; g++) {
        unsigned long long* counter = &shm[g * BLOCK_SIZE];
        
        // Parallel tree reduction within block
        for (int s = BLOCK_SIZE / 2; s > 0; s >>= 1) {
            if (tid < s) {
                counter[tid] += counter[tid + s];
            }
            __syncthreads();
        }
        
        // Thread 0 writes block sum to global output
        if (tid == 0) {
            atomicAdd(&out_ptr[g], counter[0]);
        }
        __syncthreads();  // Ensure all threads sync before next counter
    }
}

// C++ launcher: validates tensors, launches kernel, returns result
torch::Tensor q12_launcher(
    torch::Tensor shipmode,
    torch::Tensor priority,
    torch::Tensor commit,
    torch::Tensor receipt,
    torch::Tensor ship,
    int32_t receipt_lo,
    int32_t receipt_hi
) {
    // Validate input types
    TORCH_CHECK(shipmode.scalar_type() == torch::kInt32, "shipmode must be int32");
    TORCH_CHECK(priority.scalar_type() == torch::kInt32, "priority must be int32");
    TORCH_CHECK(commit.scalar_type() == torch::kInt32, "commit must be int32");
    TORCH_CHECK(receipt.scalar_type() == torch::kInt32, "receipt must be int32");
    TORCH_CHECK(ship.scalar_type() == torch::kInt32, "ship must be int32");
    
    // Move to CUDA if needed and ensure contiguous
    if (!shipmode.is_cuda()) shipmode = shipmode.cuda();
    if (!priority.is_cuda()) priority = priority.cuda();
    if (!commit.is_cuda()) commit = commit.cuda();
    if (!receipt.is_cuda()) receipt = receipt.cuda();
    if (!ship.is_cuda()) ship = ship.cuda();
    
    shipmode = shipmode.contiguous();
    priority = priority.contiguous();
    commit = commit.contiguous();
    receipt = receipt.contiguous();
    ship = ship.contiguous();
    
    int64_t n = shipmode.numel();
    
    // Output: 4 counters [MAIL_high, MAIL_low, SHIP_high, SHIP_low]
    // Use int64 for compatibility with PyTorch, but atomicAdd uses unsigned long long
    auto out = torch::zeros({NUM_COUNTERS}, shipmode.options().dtype(torch::kInt64));
    
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    q12_kernel<<<blocks, BLOCK_SIZE>>>(
        shipmode.data_ptr<int32_t>(),
        priority.data_ptr<int32_t>(),
        commit.data_ptr<int32_t>(),
        receipt.data_ptr<int32_t>(),
        ship.data_ptr<int32_t>(),
        receipt_lo,
        receipt_hi,
        reinterpret_cast<unsigned long long*>(out.data_ptr<int64_t>()),
        n
    );
    
    cudaDeviceSynchronize();
    
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q12_launcher", &q12_launcher, "TPC-H Q12: fused filter+aggregate kernel (CUDA)");
}
'''

def _load_cuda():
    """
    Write CUDA source to temp file and compile via torch.utils.cpp_extension.load().
    Uses sm_90 for H100 (from ENVIRONMENT_VERSIONS).
    """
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
    Fused CUDA kernel for Q12: filter + project + aggregate in one pass.
    
    GPU: Single fused kernel handles date filtering, shipmode/priority projection,
    and grouped counting. Uses shared-memory tree reduction with one atomicAdd
    per block per counter (4 counters total: MAIL_high, MAIL_low, SHIP_high, SHIP_low).
    
    This is memory-bound optimization: reduces HBM traffic by fusing operations
    that the reference does in multiple eager passes.
    
    Args:
        l_shipmode_code: int32 tensor, 0=MAIL, 1=SHIP
        o_orderpriority_high: int32 tensor, 1=high priority, 0=low
        l_commitdate: int32 epoch days
        l_receiptdate: int32 epoch days
        l_shipdate: int32 epoch days
        receipt_lo_days: int32, lower bound for receipt date
        receipt_hi_days: int32, upper bound for receipt date
    
    Returns:
        group_ids: torch.Tensor [2], [0, 1]
        high_counts: torch.Tensor [2], high priority counts per group
        low_counts: torch.Tensor [2], low priority counts per group
    """
    n = l_shipmode_code.numel()
    out = _EXT.q12_launcher(
        l_shipmode_code,
        o_orderpriority_high,
        l_commitdate,
        l_receiptdate,
        l_shipdate,
        receipt_lo_days,
        receipt_hi_days,
    )
    # out layout: [MAIL_high, MAIL_low, SHIP_high, SHIP_low]
    group_ids = torch.arange(2, device=l_shipmode_code.device, dtype=torch.int64)
    high_counts = out[::2].clone()  # indices 0, 2
    low_counts = out[1::2].clone()  # indices 1, 3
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
    SQL: SELECT l_shipmode,
                SUM(CASE WHEN o_orderpriority IN ('1-URGENT','2-HIGH') THEN 1 ELSE 0 END) AS high_line_count,
                SUM(CASE WHEN o_orderpriority NOT IN ('1-URGENT','2-HIGH') THEN 1 ELSE 0 END) AS low_line_count
         FROM orders, lineitem
         WHERE o_orderkey = l_orderkey
           AND l_shipmode IN ('MAIL','SHIP')
           AND l_commitdate < l_receiptdate
           AND l_shipdate < l_commitdate
           AND l_receiptdate >= '1994-01-01'
           AND l_receiptdate < '1995-01-01'
         GROUP BY l_shipmode
         ORDER BY l_shipmode;
    
    Description: TPC-H Q12 - counts urgent vs non-urgent orders by ship mode.
    Uses fused CUDA kernel for filter+project+aggregate in one pass (memory-bound optimization).
    cuDF handles join and string operations; CUDA kernel processes numeric columns.
    
    Params:
      shipmode1, shipmode2 (str): allowed shipping modes (default: 'MAIL', 'SHIP').
      receipt_lo, receipt_hi (str): receipt date range (default: '1994-01-01' to '1995-01-01').
      priority1, priority2 (str): high-priority order priority values (default: '1-URGENT', '2-HIGH').
    
    Returns:
      cudf.DataFrame with columns: l_shipmode, high_line_count, low_line_count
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
