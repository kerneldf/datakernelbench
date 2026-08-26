import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define BLOCK_SIZE 1024

// Fused kernel: filter rows and accumulate high/low counts per shipmode group.
// Groups: 0 = shipmode1 (e.g. MAIL), 1 = shipmode2 (e.g. SHIP)
// Predicate: commitdate < receiptdate AND shipdate < commitdate
//            AND receiptdate >= receipt_lo AND receiptdate < receipt_hi
// Then scatter high/low counts per group atomically.
__global__ void q12_kernel(
    const int32_t* __restrict__ shipmode_ptr,    // 0 or 1 (encoded)
    const int32_t* __restrict__ priority_ptr,    // 1 if high priority else 0
    const int32_t* __restrict__ commitdate_ptr,  // epoch days
    const int32_t* __restrict__ receiptdate_ptr, // epoch days
    const int32_t* __restrict__ shipdate_ptr,    // epoch days
    int32_t receipt_lo,
    int32_t receipt_hi,
    int64_t* __restrict__ high_counts,           // [2]
    int64_t* __restrict__ low_counts,            // [2]
    int64_t n_elements
) {
    // Shared memory for block-level reductions: [group][high/low] = [2][2]
    // Layout: [0]=high_group0, [1]=high_group1, [2]=low_group0, [3]=low_group1
    __shared__ int64_t smem[4 * BLOCK_SIZE]; // 4 arrays of BLOCK_SIZE but we do it differently
    // Actually use 4 slots for block-level accumulation before global atomic
    // Each thread accumulates locally, then we reduce via shared memory

    // Per-thread local accumulators
    int64_t my_high0 = 0, my_high1 = 0;
    int64_t my_low0  = 0, my_low1  = 0;

    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elements) {
        int32_t cd = commitdate_ptr[idx];
        int32_t rd = receiptdate_ptr[idx];
        int32_t sd = shipdate_ptr[idx];
        bool keep = (cd < rd) & (sd < cd) & (rd >= receipt_lo) & (rd < receipt_hi);
        if (keep) {
            int32_t grp = shipmode_ptr[idx];   // 0 or 1
            int32_t hi  = priority_ptr[idx];   // 1 if high, 0 if low
            int32_t lo  = 1 - hi;
            if (grp == 0) {
                my_high0 += hi;
                my_low0  += lo;
            } else {
                my_high1 += hi;
                my_low1  += lo;
            }
        }
    }

    // Block-level reduction using shared memory
    // smem layout: [0..BLOCK_SIZE-1]=high0, [BLOCK_SIZE..2*BLOCK_SIZE-1]=high1, etc.
    // To keep it simpler, use 4 separate arrays
    // But that's 4*BLOCK_SIZE*8 bytes = 4*1024*8 = 32KB - fine for H100 (shared mem ~228KB/SM)
    __shared__ int64_t sh_high0[BLOCK_SIZE];
    __shared__ int64_t sh_high1[BLOCK_SIZE];
    __shared__ int64_t sh_low0[BLOCK_SIZE];
    __shared__ int64_t sh_low1[BLOCK_SIZE];

    int tid = threadIdx.x;
    sh_high0[tid] = my_high0;
    sh_high1[tid] = my_high1;
    sh_low0[tid]  = my_low0;
    sh_low1[tid]  = my_low1;
    __syncthreads();

    for (int s = BLOCK_SIZE / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sh_high0[tid] += sh_high0[tid + s];
            sh_high1[tid] += sh_high1[tid + s];
            sh_low0[tid]  += sh_low0[tid + s];
            sh_low1[tid]  += sh_low1[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(&high_counts[0], sh_high0[0]);
        atomicAdd(&high_counts[1], sh_high1[0]);
        atomicAdd(&low_counts[0],  sh_low0[0]);
        atomicAdd(&low_counts[1],  sh_low1[0]);
    }
}

// smem declaration conflicts - rewrite with a single shared array approach
// Actually the above has duplicate __shared__ declarations after the (unused) smem[4*BLOCK_SIZE].
// Let me provide a clean version with only the needed shared arrays.

// Launcher function
std::vector<torch::Tensor> q12_launcher(
    torch::Tensor shipmode,
    torch::Tensor priority,
    torch::Tensor commitdate,
    torch::Tensor receiptdate,
    torch::Tensor shipdate,
    int32_t receipt_lo,
    int32_t receipt_hi
) {
    TORCH_CHECK(shipmode.scalar_type() == torch::kInt32, "shipmode must be int32");
    TORCH_CHECK(priority.scalar_type() == torch::kInt32, "priority must be int32");
    TORCH_CHECK(commitdate.scalar_type() == torch::kInt32, "commitdate must be int32");
    TORCH_CHECK(receiptdate.scalar_type() == torch::kInt32, "receiptdate must be int32");
    TORCH_CHECK(shipdate.scalar_type() == torch::kInt32, "shipdate must be int32");

    // Ensure CUDA and contiguous
    shipmode    = shipmode.contiguous().cuda();
    priority    = priority.contiguous().cuda();
    commitdate  = commitdate.contiguous().cuda();
    receiptdate = receiptdate.contiguous().cuda();
    shipdate    = shipdate.contiguous().cuda();

    int64_t n = shipmode.numel();
    auto opts = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);
    auto high_counts = torch::zeros({2}, opts);
    auto low_counts  = torch::zeros({2}, opts);

    int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    q12_kernel<<<blocks, BLOCK_SIZE>>>(
        shipmode.data_ptr<int32_t>(),
        priority.data_ptr<int32_t>(),
        commitdate.data_ptr<int32_t>(),
        receiptdate.data_ptr<int32_t>(),
        shipdate.data_ptr<int32_t>(),
        receipt_lo,
        receipt_hi,
        high_counts.data_ptr<int64_t>(),
        low_counts.data_ptr<int64_t>(),
        n
    );
    cudaDeviceSynchronize();
    return {high_counts, low_counts};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q12_launcher", &q12_launcher, "TPC-H Q12 high/low counts by shipmode (CUDA fused)");
}
'''

# The above CUDA source has duplicate __shared__ declarations (smem + sh_high0/etc.)
# Let's write a clean version without the conflict.

_CUDA_SOURCE_CLEAN = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define BLOCK_SIZE 1024

__global__ void q12_kernel(
    const int32_t* __restrict__ shipmode_ptr,
    const int32_t* __restrict__ priority_ptr,
    const int32_t* __restrict__ commitdate_ptr,
    const int32_t* __restrict__ receiptdate_ptr,
    const int32_t* __restrict__ shipdate_ptr,
    int32_t receipt_lo,
    int32_t receipt_hi,
    int64_t* __restrict__ high_counts,
    int64_t* __restrict__ low_counts,
    int64_t n_elements
) {
    __shared__ int64_t sh_high0[BLOCK_SIZE];
    __shared__ int64_t sh_high1[BLOCK_SIZE];
    __shared__ int64_t sh_low0[BLOCK_SIZE];
    __shared__ int64_t sh_low1[BLOCK_SIZE];

    int64_t my_high0 = 0, my_high1 = 0;
    int64_t my_low0  = 0, my_low1  = 0;

    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elements) {
        int32_t cd = commitdate_ptr[idx];
        int32_t rd = receiptdate_ptr[idx];
        int32_t sd = shipdate_ptr[idx];
        bool keep = (cd < rd) & (sd < cd) & (rd >= receipt_lo) & (rd < receipt_hi);
        if (keep) {
            int32_t grp = shipmode_ptr[idx];
            int32_t hi  = priority_ptr[idx];
            int32_t lo  = 1 - hi;
            if (grp == 0) {
                my_high0 += (int64_t)hi;
                my_low0  += (int64_t)lo;
            } else {
                my_high1 += (int64_t)hi;
                my_low1  += (int64_t)lo;
            }
        }
    }

    int tid = threadIdx.x;
    sh_high0[tid] = my_high0;
    sh_high1[tid] = my_high1;
    sh_low0[tid]  = my_low0;
    sh_low1[tid]  = my_low1;
    __syncthreads();

    for (int s = BLOCK_SIZE / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sh_high0[tid] += sh_high0[tid + s];
            sh_high1[tid] += sh_high1[tid + s];
            sh_low0[tid]  += sh_low0[tid + s];
            sh_low1[tid]  += sh_low1[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd((unsigned long long*)&high_counts[0], (unsigned long long)sh_high0[0]);
        atomicAdd((unsigned long long*)&high_counts[1], (unsigned long long)sh_high1[0]);
        atomicAdd((unsigned long long*)&low_counts[0],  (unsigned long long)sh_low0[0]);
        atomicAdd((unsigned long long*)&low_counts[1],  (unsigned long long)sh_low1[0]);
    }
}

std::vector<torch::Tensor> q12_launcher(
    torch::Tensor shipmode,
    torch::Tensor priority,
    torch::Tensor commitdate,
    torch::Tensor receiptdate,
    torch::Tensor shipdate,
    int32_t receipt_lo,
    int32_t receipt_hi
) {
    TORCH_CHECK(shipmode.scalar_type() == torch::kInt32, "shipmode must be int32");
    TORCH_CHECK(priority.scalar_type() == torch::kInt32, "priority must be int32");
    TORCH_CHECK(commitdate.scalar_type() == torch::kInt32, "commitdate must be int32");
    TORCH_CHECK(receiptdate.scalar_type() == torch::kInt32, "receiptdate must be int32");
    TORCH_CHECK(shipdate.scalar_type() == torch::kInt32, "shipdate must be int32");

    shipmode    = shipmode.contiguous();
    priority    = priority.contiguous();
    commitdate  = commitdate.contiguous();
    receiptdate = receiptdate.contiguous();
    shipdate    = shipdate.contiguous();

    if (!shipmode.is_cuda())    shipmode    = shipmode.cuda();
    if (!priority.is_cuda())    priority    = priority.cuda();
    if (!commitdate.is_cuda())  commitdate  = commitdate.cuda();
    if (!receiptdate.is_cuda()) receiptdate = receiptdate.cuda();
    if (!shipdate.is_cuda())    shipdate    = shipdate.cuda();

    int64_t n = shipmode.numel();
    auto opts = torch::TensorOptions().dtype(torch::kInt64).device(shipmode.device());
    auto high_counts = torch::zeros({2}, opts);
    auto low_counts  = torch::zeros({2}, opts);

    if (n > 0) {
        int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
        q12_kernel<<<blocks, BLOCK_SIZE>>>(
            shipmode.data_ptr<int32_t>(),
            priority.data_ptr<int32_t>(),
            commitdate.data_ptr<int32_t>(),
            receiptdate.data_ptr<int32_t>(),
            shipdate.data_ptr<int32_t>(),
            receipt_lo,
            receipt_hi,
            high_counts.data_ptr<int64_t>(),
            low_counts.data_ptr<int64_t>(),
            n
        );
        cudaDeviceSynchronize();
    }
    return {high_counts, low_counts};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q12_launcher", &q12_launcher,
          "TPC-H Q12: fused filter+scatter-agg for high/low counts by shipmode (CUDA)");
}
'''


def _load_cuda():
    """
    Write CUDA source to a temp file and JIT-compile via torch.utils.cpp_extension.load().
    Compiled once at import time; subsequent calls reuse the cached .so.
    Kernel is memory-bound (scan + scatter-agg); fused single pass avoids multiple HBM reads.
    """
    tmpdir = tempfile.mkdtemp(prefix="q12_cuda_")
    cu_path = os.path.join(tmpdir, "_q12_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE_CLEAN)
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
    Fused CUDA kernel replaces the reference eager-PyTorch hot path.

    What runs where:
      - GPU (CUDA kernel): single-pass filter (commitdate < receiptdate, shipdate < commitdate,
        receiptdate in [lo, hi)) + per-thread accumulation of high/low counts per shipmode group
        + block-level shared-memory tree reduction + one atomicAdd per block per counter.
      - Host: minimal Python wrapping, result tensor creation.

    Why faster than reference:
      - One kernel pass over 5 int32 arrays vs reference's multiple masked index + scatter_add.
      - Block-level reduction (shared memory) before global atomicAdd → far fewer atomic conflicts.
      - No temporary masked tensors allocated; predicate evaluated in registers.
      - Memory-bound query: fused single pass minimizes HBM reads/writes.
    """
    # Ensure int32 contiguous tensors on CUDA
    sm = l_shipmode_code.to(dtype=torch.int32).contiguous()
    pr = o_orderpriority_high.to(dtype=torch.int32).contiguous()
    cd = l_commitdate.to(dtype=torch.int32).contiguous()
    rd = l_receiptdate.to(dtype=torch.int32).contiguous()
    sd = l_shipdate.to(dtype=torch.int32).contiguous()

    results = _EXT.q12_launcher(
        sm, pr, cd, rd, sd,
        int(receipt_lo_days),
        int(receipt_hi_days),
    )
    high_counts = results[0]  # shape [2], int64, on CUDA
    low_counts  = results[1]  # shape [2], int64, on CUDA

    group_ids = torch.arange(2, device=high_counts.device, dtype=torch.int64)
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
