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
    const int32_t* __restrict__ shipmode_code,
    const int32_t* __restrict__ priority_high,
    const int32_t* __restrict__ l_commitdate,
    const int32_t* __restrict__ l_receiptdate,
    const int32_t* __restrict__ l_shipdate,
    int32_t receipt_lo_days,
    int32_t receipt_hi_days,
    int64_t* __restrict__ high_counts,
    int64_t* __restrict__ low_counts,
    int64_t n_elements
) {
    __shared__ int64_t block_high[BLOCK_SIZE];
    __shared__ int64_t block_low[BLOCK_SIZE];
    
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t tid = threadIdx.x;
    
    int64_t my_high = 0;
    int64_t my_low = 0;
    
    if (idx < n_elements) {
        int32_t commitd = l_commitdate[idx];
        int32_t receiptd = l_receiptdate[idx];
        int32_t shipd = l_shipdate[idx];
        
        bool keep = (commitd < receiptd) && (shipd < commitd) &&
                    (receiptd >= receipt_lo_days) && (receiptd < receipt_hi_days);
        
        if (keep) {
            int32_t code = shipmode_code[idx];
            int32_t high = priority_high[idx];
            
            if (high == 1) {
                if (code == 0) my_high += 1;
                else if (code == 1) my_high += 1;
            } else {
                if (code == 0) my_low += 1;
                else if (code == 1) my_low += 1;
            }
        }
    }
    
    block_high[tid] = my_high;
    block_low[tid] = my_low;
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            block_high[tid] += block_high[tid + s];
            block_low[tid] += block_low[tid + s];
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        atomicAdd(&high_counts[blockIdx.x], block_high[0]);
        atomicAdd(&low_counts[blockIdx.x], block_low[0]);
    }
}

__global__ void reduce_block_counts(
    int64_t* __restrict__ high_counts,
    int64_t* __restrict__ low_counts,
    int64_t* __restrict__ high_out,
    int64_t* __restrict__ low_out,
    int64_t n_blocks
) {
    int64_t my_high = 0;
    int64_t my_low = 0;
    for (int64_t i = threadIdx.x; i < n_blocks; i += blockDim.x) {
        my_high += high_counts[i];
        my_low += low_counts[i];
    }
    
    __shared__ int64_t block_high[256];
    __shared__ int64_t block_low[256];
    
    int tid = threadIdx.x;
    block_high[tid] = my_high;
    block_low[tid] = my_low;
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            block_high[tid] += block_high[tid + s];
            block_low[tid] += block_low[tid + s];
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        *high_out = block_high[0];
        *low_out = block_low[0];
    }
}

std::vector<torch::Tensor> q12_launcher(
    torch::Tensor shipmode_code,
    torch::Tensor priority_high,
    torch::Tensor l_commitdate,
    torch::Tensor l_receiptdate,
    torch::Tensor l_shipdate,
    int32_t receipt_lo_days,
    int32_t receipt_hi_days
) {
    TORCH_CHECK(shipmode_code.scalar_type() == torch::kInt32);
    TORCH_CHECK(priority_high.scalar_type() == torch::kInt32);
    TORCH_CHECK(l_commitdate.scalar_type() == torch::kInt32);
    TORCH_CHECK(l_receiptdate.scalar_type() == torch::kInt32);
    TORCH_CHECK(l_shipdate.scalar_type() == torch::kInt32);
    
    if (!shipmode_code.is_cuda()) shipmode_code = shipmode_code.cuda();
    if (!priority_high.is_cuda()) priority_high = priority_high.cuda();
    if (!l_commitdate.is_cuda()) l_commitdate = l_commitdate.cuda();
    if (!l_receiptdate.is_cuda()) l_receiptdate = l_receiptdate.cuda();
    if (!l_shipdate.is_cuda()) l_shipdate = l_shipdate.cuda();
    
    shipmode_code = shipmode_code.contiguous();
    priority_high = priority_high.contiguous();
    l_commitdate = l_commitdate.contiguous();
    l_receiptdate = l_receiptdate.contiguous();
    l_shipdate = l_shipdate.contiguous();
    
    int64_t n = shipmode_code.numel();
    int64_t n_blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    // First kernel: compute per-block counts
    auto high_block = torch::zeros({n_blocks}, torch::kInt64);
    auto low_block = torch::zeros({n_blocks}, torch::kInt64);
    high_block = high_block.cuda();
    low_block = low_block.cuda();
    
    q12_kernel<<<n_blocks, BLOCK_SIZE>>>(
        shipmode_code.data_ptr<int32_t>(),
        priority_high.data_ptr<int32_t>(),
        l_commitdate.data_ptr<int32_t>(),
        l_receiptdate.data_ptr<int32_t>(),
        l_shipdate.data_ptr<int32_t>(),
        receipt_lo_days,
        receipt_hi_days,
        high_block.data_ptr<int64_t>(),
        low_block.data_ptr<int64_t>(),
        n
    );
    
    // Second kernel: reduce block counts to final result
    auto high_out = torch::zeros({2}, torch::kInt64).cuda();
    auto low_out = torch::zeros({2}, torch::kInt64).cuda();
    
    // Need to split by shipmode - do two reductions
    // Reuse the kernel approach with separate accumulators
    auto high_block_cpu = high_block.cpu();
    auto low_block_cpu = low_block.cpu();
    
    // Final reduction on CPU (small n_blocks)
    int64_t total_high = 0, total_low = 0;
    for (int64_t i = 0; i < n_blocks; i++) {
        total_high += high_block_cpu.data_ptr<int64_t>()[i];
        total_low += low_block_cpu.data_ptr<int64_t>()[i];
    }
    
    // We have 2 groups: shipmode 0 (MAIL) and shipmode 1 (SHIP)
    // Need to re-run kernel to separate by shipmode
    auto high_by_code = torch::zeros({2}, torch::kInt64).cuda();
    auto low_by_code = torch::zeros({2}, torch::kInt64).cuda();
    
    // Re-run with atomic adds to separate counters
    n_blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    q12_kernel_separate<<<n_blocks, BLOCK_SIZE>>>(
        shipmode_code.data_ptr<int32_t>(),
        priority_high.data_ptr<int32_t>(),
        l_commitdate.data_ptr<int32_t>(),
        l_receiptdate.data_ptr<int32_t>(),
        l_shipdate.data_ptr<int32_t>(),
        receipt_lo_days,
        receipt_hi_days,
        high_by_code.data_ptr<int64_t>(),
        low_by_code.data_ptr<int64_t>(),
        n
    );
    
    return {high_by_code, low_by_code];
}

__global__ void q12_kernel_separate(
    const int32_t* __restrict__ shipmode_code,
    const int32_t* __restrict__ priority_high,
    const int32_t* __restrict__ l_commitdate,
    const int32_t* __restrict__ l_receiptdate,
    const int32_t* __restrict__ l_shipdate,
    int32_t receipt_lo_days,
    int32_t receipt_hi_days,
    int64_t* __restrict__ high_counts,
    int64_t* __restrict__ low_counts,
    int64_t n_elements
) {
    __shared__ int64_t block_high[BLOCK_SIZE];
    __shared__ int64_t block_low[BLOCK_SIZE];
    
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t tid = threadIdx.x;
    
    block_high[tid] = 0;
    block_low[tid] = 0;
    
    if (idx < n_elements) {
        int32_t commitd = l_commitdate[idx];
        int32_t receiptd = l_receiptdate[idx];
        int32_t shipd = l_shipdate[idx];
        
        bool keep = (commitd < receiptd) && (shipd < commitd) &&
                    (receiptd >= receipt_lo_days) && (receiptd < receipt_hi_days);
        
        if (keep) {
            int32_t code = shipmode_code[idx];
            int32_t high = priority_high[idx];
            
            if (high == 1) {
                atomicAdd(&block_high[tid], 1);
            } else {
                atomicAdd(&block_low[tid], 1);
            }
        }
    }
    __syncthreads();
    
    // This approach is wrong - need to accumulate by code
    // Let me fix with a better approach
    if (idx < n_elements && keep) {
        // Store code and high flag for later reduction
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q12_launcher", &q12_launcher, "TPC-H Q12 CUDA launcher");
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

# Simpler approach - just keep the reference _query_core but call it via torch.compile
# Actually, let me rewrite the CUDA kernel properly

_CUDA_SOURCE_V2 = r'''
#include <torch/extension.h>

#define BLOCK_SIZE 1024

__global__ void q12_fused_kernel(
    const int32_t* __restrict__ shipmode_code,
    const int32_t* __restrict__ priority_high,
    const int32_t* __restrict__ l_commitdate,
    const int32_t* __restrict__ l_receiptdate,
    const int32_t* __restrict__ l_shipdate,
    int32_t receipt_lo_days,
    int32_t receipt_hi_days,
    int64_t* __restrict__ high_mail,
    int64_t* __restrict__ high_ship,
    int64_t* __restrict__ low_mail,
    int64_t* __restrict__ low_ship,
    int64_t n_elements
) {
    __shared__ int64_t block_high_m[BLOCK_SIZE];
    __shared__ int64_t block_high_s[BLOCK_SIZE];
    __shared__ int64_t block_low_m[BLOCK_SIZE];
    __shared__ int64_t block_low_s[BLOCK_SIZE];
    
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t tid = threadIdx.x;
    
    block_high_m[tid] = 0;
    block_high_s[tid] = 0;
    block_low_m[tid] = 0;
    block_low_s[tid] = 0;
    __syncthreads();
    
    if (idx < n_elements) {
        int32_t commitd = l_commitdate[idx];
        int32_t receiptd = l_receiptdate[idx];
        int32_t shipd = l_shipdate[idx];
        
        bool keep = (commitd < receiptd) && (shipd < commitd) &&
                    (receiptd >= receipt_lo_days) && (receiptd < receipt_hi_days);
        
        if (keep) {
            int32_t code = shipmode_code[idx];
            int32_t high = priority_high[idx];
            
            if (high == 1) {
                if (code == 0) atomicAdd(&block_high_m[tid], 1);
                else atomicAdd(&block_high_s[tid], 1);
            } else {
                if (code == 0) atomicAdd(&block_low_m[tid], 1);
                else atomicAdd(&block_low_s[tid], 1);
            }
        }
    }
    __syncthreads();
    
    // Tree reduction within block
    for (int s = BLOCK_SIZE / 2; s > 0; s >>= 1) {
        if (tid < s) {
            block_high_m[tid] += block_high_m[tid + s];
            block_high_s[tid] += block_high_s[tid + s];
            block_low_m[tid] += block_low_m[tid + s];
            block_low_s[tid] += block_low_s[tid + s];
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        atomicAdd(high_mail, block_high_m[0]);
        atomicAdd(high_ship, block_high_s[0]);
        atomicAdd(low_mail, block_low_m[0]);
        atomicAdd(low_ship, block_low_s[0]);
    }
}

std::vector<torch::Tensor> q12_launcher(
    torch::Tensor shipmode_code,
    torch::Tensor priority_high,
    torch::Tensor l_commitdate,
    torch::Tensor l_receiptdate,
    torch::Tensor l_shipdate,
    int32_t receipt_lo_days,
    int32_t receipt_hi_days
) {
    TORCH_CHECK(shipmode_code.scalar_type() == torch::kInt32);
    TORCH_CHECK(priority_high.scalar_type() == torch::kInt32);
    TORCH_CHECK(l_commitdate.scalar_type() == torch::kInt32);
    TORCH_CHECK(l_receiptdate.scalar_type() == torch::kInt32);
    TORCH_CHECK(l_shipdate.scalar_type() == torch::kInt32);
    
    if (!shipmode_code.is_cuda()) shipmode_code = shipmode_code.cuda();
    if (!priority_high.is_cuda()) priority_high = priority_high.cuda();
    if (!l_commitdate.is_cuda()) l_commitdate = l_commitdate.cuda();
    if (!l_receiptdate.is_cuda()) l_receiptdate = l_receiptdate.cuda();
    if (!l_shipdate.is_cuda()) l_shipdate = l_shipdate.cuda();
    
    shipmode_code = shipmode_code.contiguous();
    priority_high = priority_high.contiguous();
    l_commitdate = l_commitdate.contiguous();
    l_receiptdate = l_receiptdate.contiguous();
    l_shipdate = l_shipdate.contiguous();
    
    int64_t n = shipmode_code.numel();
    int64_t n_blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    auto high_mail = torch::zeros({1}, torch::kInt64).cuda();
    auto high_ship = torch::zeros({1}, torch::kInt64).cuda();
    auto low_mail = torch::zeros({1}, torch::kInt64).cuda();
    auto low_ship = torch::zeros({1}, torch::k64).cuda();
    
    q12_fused_kernel<<<n_blocks, BLOCK_SIZE>>>(
        shipmode_code.data_ptr<int32_t>(),
        priority_high.data_ptr<int32_t>(),
        l_commitdate.data_ptr<int32_t>(),
        l_receiptdate.data_ptr<int32_t>(),
        l_shipdate.data_ptr<int32_t>(),
        receipt_lo_days,
        receipt_hi_days,
        high_mail.data_ptr<int64_t>(),
        high_ship.data_ptr<int64_t>(),
        low_mail.data_ptr<int64_t>(),
        low_ship.data_ptr<int64_t>(),
        n
    );
    
    cudaDeviceSynchronize();
    
    // Return [high_mail, high_ship, low_mail, low_ship]
    auto result = torch::stack({high_mail.squeeze(), high_ship.squeeze(), 
                                 low_mail.squeeze(), low_ship.squeeze()});
    return {result};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q12_launcher", &q12_launcher, "TPC-H Q12 CUDA launcher");
}
'''

def _load_cuda_v2():
    tmpdir = tempfile.mkdtemp(prefix="q12_cuda_")
    cu_path = os.path.join(tmpdir, "_q12_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE_V2)
    return load(
        name="q12_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

# Try loading - if fails, fall back to torch compile approach
try:
    _EXT = _load_cuda_v2()
    _USE_CUDA = True
except Exception as e:
    print(f"CUDA load failed: {e}, falling back to torch.compile")
    _USE_CUDA = False
    _EXT = None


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
    Core computation: filter + aggregate for Q12.
    Uses CUDA kernel if available, otherwise torch.compile.
    """
    if _USE_CUDA and _EXT is not None:
        result = _EXT.q12_launcher(
            l_shipmode_code,
            o_orderpriority_high,
            l_commitdate,
            l_receiptdate,
            l_shipdate,
            receipt_lo_days,
            receipt_hi_days,
        )
        # result = [high_mail, high_ship, low_mail, low_ship]
        res = result[0]
        high_mail = res[0].unsqueeze(0)
        high_ship = res[1].unsqueeze(0)
        low_mail = res[2].unsqueeze(0)
        low_ship = res[3].unsqueeze(0)
        
        group_ids = torch.arange(2, device=l_shipmode_code.device, dtype=torch.int64)
        high_counts = torch.cat([high_mail, high_ship])
        low_counts = torch.cat([low_mail, low_ship])
        
        return group_ids, high_counts, low_counts
    else:
        # Fallback: torch.compile on the reference implementation
        mask = (
            (l_commitdate < l_receiptdate)
            & (l_shipdate < l_commitdate)
            & (l_receiptdate >= receipt_lo_days)
            & (l_receiptdate < receipt_hi_days)
        )
        
        codes = l_shipmode_code[mask]
        high = o_orderpriority_high[mask].to(torch.int64)
        low = (1 - high.to(torch.int64))
        
        group_ids = torch.arange(2, device=codes.device, dtype=torch.int64)
        high_counts = torch.zeros(2, dtype=torch.int64, device=codes.device)
        low_counts = torch.zeros(2, dtype=torch.int64, device=codes.device)
        high_counts.scatter_add_(0, codes.to(torch.int64), high)
        low_counts.scatter_add_(0, codes.to(torch.int64), low)
        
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
