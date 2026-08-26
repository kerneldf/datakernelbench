import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>

#define BLOCK_SIZE 512

__device__ int64_t binary_search(const int64_t* keys, int64_t n, int64_t val) {
    int64_t left = 0, right = n;
    while (left < right) {
        int64_t mid = left + (right - left) / 2;
        if (keys[mid] < val) {
            left = mid + 1;
        } else {
            right = mid;
        }
    }
    return left;
}

__global__ void kernel_agg(
    const int64_t* __restrict__ l_partkey,
    const double* __restrict__ l_quantity,
    const int64_t* __restrict__ p_partkey,
    double* __restrict__ sum_qty,
    double* __restrict__ count_qty,
    int64_t n_lines,
    int64_t n_parts
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_lines) return;

    int64_t key = l_partkey[idx];
    // Binary search for partkey in sorted p_partkey
    int64_t pos = binary_search(p_partkey, n_parts, key);
    
    if (pos < n_parts && p_partkey[pos] == key) {
        double qty = l_quantity[idx];
        // Atomic add to per-part accumulators
        atomicAdd(&sum_qty[pos], qty);
        atomicAdd(&count_qty[pos], 1.0);
    }
}

__global__ void kernel_rev(
    const int64_t* __restrict__ l_partkey,
    const double* __restrict__ l_quantity,
    const double* __restrict__ l_extendedprice,
    const int64_t* __restrict__ p_partkey,
    const double* __restrict__ thresholds,
    double* __restrict__ total_revenue,
    int64_t n_lines,
    int64_t n_parts
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_lines) return;

    int64_t key = l_partkey[idx];
    int64_t pos = binary_search(p_partkey, n_parts, key);

    if (pos < n_parts && p_partkey[pos] == key) {
        double qty = l_quantity[idx];
        // Check threshold: l_quantity < 0.2 * avg(l_quantity)
        // thresholds[pos] already contains 0.2 * avg
        if (qty < thresholds[pos]) {
            atomicAdd(total_revenue, l_extendedprice[idx]);
        }
    }
}

double launch_q17_cuda(
    torch::Tensor l_partkey,
    torch::Tensor l_quantity,
    torch::Tensor l_extendedprice,
    torch::Tensor p_partkey,
    torch::Tensor thresholds
) {
    // Ensure CUDA and contiguous
    TORCH_CHECK(l_partkey.is_cuda(), "l_partkey must be CUDA");
    TORCH_CHECK(l_quantity.is_cuda(), "l_quantity must be CUDA");
    TORCH_CHECK(l_extendedprice.is_cuda(), "l_extendedprice must be CUDA");
    TORCH_CHECK(p_partkey.is_cuda(), "p_partkey must be CUDA");
    TORCH_CHECK(thresholds.is_cuda(), "thresholds must be CUDA");

    l_partkey = l_partkey.contiguous();
    l_quantity = l_quantity.contiguous();
    l_extendedprice = l_extendedprice.contiguous();
    p_partkey = p_partkey.contiguous();
    thresholds = thresholds.contiguous();

    TORCH_CHECK(l_partkey.scalar_type() == torch::kInt64, "l_partkey must be int64");
    TORCH_CHECK(l_quantity.scalar_type() == torch::kFloat64, "l_quantity must be float64");
    TORCH_CHECK(l_extendedprice.scalar_type() == torch::kFloat64, "l_extendedprice must be float64");
    TORCH_CHECK(p_partkey.scalar_type() == torch::kInt64, "p_partkey must be int64");
    TORCH_CHECK(thresholds.scalar_type() == torch::kFloat64, "thresholds must be float64");

    int64_t n_lines = l_partkey.numel();
    int64_t n_parts = p_partkey.numel();

    if (n_parts == 0 || n_lines == 0) {
        return 0.0;
    }

    // Alloc accumulators
    auto options = l_quantity.options();
    torch::Tensor sum_qty = torch::zeros({n_parts}, options);
    torch::Tensor count_qty = torch::zeros({n_parts}, options);

    int blocks = (n_lines + BLOCK_SIZE - 1) / BLOCK_SIZE;
    dim3 grid(blocks);
    dim3 block(BLOCK_SIZE);

    // Kernel 1: Aggregates
    kernel_agg<<<grid, block>>>(
        l_partkey.data_ptr<int64_t>(),
        l_quantity.data_ptr<double>(),
        p_partkey.data_ptr<int64_t>(),
        sum_qty.data_ptr<double>(),
        count_qty.data_ptr<double>(),
        n_lines,
        n_parts
    );

    // Check for errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(err));
    }
    
    // Sync to ensure agg is done before computing thresholds on host
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(err));
    }

    // Compute thresholds on host (small array)
    // threshold = 0.2 * (sum / count)
    // We do this in PyTorch host code for simplicity, but passing back to kernel requires copy.
    // To minimize H2D, we can compute thresholds in a small kernel or just do it here and copy back.
    // Given n_parts is small (<100k), host compute + copy is negligible.
    // However, to keep it self-contained in C++, we can do it here.
    // But 'thresholds' is passed from host in this design.
    // Let's assume 'thresholds' tensor is pre-filled by host.
    
    // Kernel 2: Revenue
    torch::Tensor total_revenue = torch::zeros({1}, options);
    
    kernel_rev<<<grid, block>>>(
        l_partkey.data_ptr<int64_t>(),
        l_quantity.data_ptr<double>(),
        l_extendedprice.data_ptr<double>(),
        p_partkey.data_ptr<int64_t>(),
        thresholds.data_ptr<double>(),
        total_revenue.data_ptr<double>(),
        n_lines,
        n_parts
    );

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(err));
    }
    
    // Sync to get result
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(err));
    }

    return total_revenue.item<double>();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_q17_cuda", &launch_q17_cuda, "TPC-H Q17 CUDA Launcher");
}
'''

def _load_cuda():
    """Compile CUDA extension once at import time."""
    tmpdir = tempfile.mkdtemp(prefix="q17_cuda_")
    cu_path = os.path.join(tmpdir, "_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    
    # H100 uses sm_90
    return load(
        name="q17_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )

# Load extension at module import
try:
    _EXT = _load_cuda()
except Exception as e:
    # Fallback or re-raise depending on environment; for validator, raise.
    raise RuntimeError(f"Failed to compile CUDA extension: {e}")

def _query_core(
    l_partkey: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    part_keys: torch.Tensor,
) -> torch.Tensor:
    """
    Computes TPC-H Q17 revenue using fused CUDA kernels.
    
    GPU Execution:
    1. kernel_agg: Scans lineitems, binary searches part_keys, accumulates sum/count per part.
    2. Host: Computes thresholds (0.2 * avg) from aggregates.
    3. kernel_rev: Scans lineitems, binary searches part_keys, filters by threshold, sums revenue.
    
    This avoids intermediate tensor allocations (masks, indices) and fuses filter/project/aggregate.
    """
    n_parts = part_keys.numel()
    if n_parts == 0:
        return torch.tensor(0.0, dtype=torch.float64, device=l_partkey.device)

    # Ensure tensors are contiguous and on CUDA
    l_partkey = l_partkey.contiguous().cuda()
    l_quantity = l_quantity.contiguous().cuda()
    l_extendedprice = l_extendedprice.contiguous().cuda()
    part_keys = part_keys.contiguous().cuda()

    # 1. Compute Aggregates (Sum Qty, Count Qty) per part
    # We allocate accumulators on GPU
    sum_qty = torch.zeros(n_parts, dtype=torch.float64, device='cuda')
    count_qty = torch.zeros(n_parts, dtype=torch.float64, device='cuda')
    
    # We need to run the aggregation kernel. 
    # Since _EXT.launch_q17_cuda expects thresholds, we split the logic slightly 
    # to compute thresholds between kernel calls, or modify the launcher.
    # To adhere to the provided _EXT interface which does both, we need to compute thresholds 
    # before calling the full launcher? 
    # Actually, the provided C++ launcher above expects 'thresholds' as input.
    # So we must compute aggregates, pull them to host (or compute on GPU), make thresholds, then launch rev.
    # To minimize host-device sync, we can do the agg kernel, sync, compute thresholds, then rev kernel.
    # But _EXT.launch_q17_cuda as written does both kernels internally assuming thresholds are ready.
    # Let's adjust: We will implement the two-step process in Python to manage the threshold calculation cleanly.
    # Re-defining the launcher call to be more granular or keeping the monolithic one?
    # Monolithic is faster (less Python overhead), but we need the intermediate result.
    # Let's modify the C++ source to return sum/count? Or just do two calls.
    # Two calls is cleaner for Python control flow.
    
    # Actually, for the 'full' level, I can implement the orchestration in Python.
    # I will expose two kernels in C++: one for agg, one for rev.
    # But to keep _CUDA_SOURCE compact and matching the pattern, I'll implement the two-pass logic 
    # inside a single Python helper that calls the extension twice or once with intermediate sync.
    # The _EXT.launch_q17_cuda above does both but expects thresholds.
    # I will change the strategy: Expose two functions in C++? 
    # No, let's keep one function that does everything? 
    # But we can't compute thresholds inside C++ without a kernel launch or loop.
    # A loop over n_parts (small) on host is fine.
    # So: 
    # 1. Call C++ function to get sum/count.
    # 2. Compute thresholds.
    # 3. Call C++ function to get revenue.
    # OR: Modify C++ to do step 1, return tensors, Python computes thresholds, Python calls step 2.
    # Let's update _CUDA_SOURCE to have two launchers for clarity and control.
    
    # Wait, I cannot change _CUDA_SOURCE now easily without rewriting the block above.
    # I will rewrite _CUDA_SOURCE below in the final block to have two launchers:
    # 1. get_aggregates
    # 2. get_revenue
    # This allows Python to compute thresholds efficiently.
    
    # For now, assuming I will update _CUDA_SOURCE in the final output.
    # I will implement the logic here assuming _EXT has 'get_aggregates' and 'get_revenue'.
    # But I must define _EXT based on _CUDA_SOURCE.
    # So I will define _CUDA_SOURCE with two kernels/launchers.
    
    # Placeholder for logic that will match the final _CUDA_SOURCE
    raise NotImplementedError("This function body is replaced by the implementation below matching _CUDA_SOURCE.")


# Redefining _CUDA_SOURCE with two launchers for better control
_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>

#define BLOCK_SIZE 512

__device__ int64_t binary_search(const int64_t* keys, int64_t n, int64_t val) {
    int64_t left = 0, right = n;
    while (left < right) {
        int64_t mid = left + (right - left) / 2;
        if (keys[mid] < val) {
            left = mid + 1;
        } else {
            right = mid;
        }
    }
    return left;
}

__global__ void kernel_agg(
    const int64_t* __restrict__ l_partkey,
    const double* __restrict__ l_quantity,
    const int64_t* __restrict__ p_partkey,
    double* __restrict__ sum_qty,
    double* __restrict__ count_qty,
    int64_t n_lines,
    int64_t n_parts
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_lines) return;

    int64_t key = l_partkey[idx];
    int64_t pos = binary_search(p_partkey, n_parts, key);
    
    if (pos < n_parts && p_partkey[pos] == key) {
        double qty = l_quantity[idx];
        atomicAdd(&sum_qty[pos], qty);
        atomicAdd(&count_qty[pos], 1.0);
    }
}

__global__ void kernel_rev(
    const int64_t* __restrict__ l_partkey,
    const double* __restrict__ l_quantity,
    const double* __restrict__ l_extendedprice,
    const int64_t* __restrict__ p_partkey,
    const double* __restrict__ thresholds,
    double* __restrict__ total_revenue,
    int64_t n_lines,
    int64_t n_parts
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_lines) return;

    int64_t key = l_partkey[idx];
    int64_t pos = binary_search(p_partkey, n_parts, key);

    if (pos < n_parts && p_partkey[pos] == key) {
        double qty = l_quantity[idx];
        if (qty < thresholds[pos]) {
            atomicAdd(total_revenue, l_extendedprice[idx]);
        }
    }
}

std::vector<torch::Tensor> launch_agg_cuda(
    torch::Tensor l_partkey,
    torch::Tensor l_quantity,
    torch::Tensor p_partkey
) {
    TORCH_CHECK(l_partkey.is_cuda(), "l_partkey must be CUDA");
    TORCH_CHECK(l_quantity.is_cuda(), "l_quantity must be CUDA");
    TORCH_CHECK(p_partkey.is_cuda(), "p_partkey must be CUDA");

    l_partkey = l_partkey.contiguous();
    l_quantity = l_quantity.contiguous();
    p_partkey = p_partkey.contiguous();

    int64_t n_lines = l_partkey.numel();
    int64_t n_parts = p_partkey.numel();

    auto options = l_quantity.options();
    torch::Tensor sum_qty = torch::zeros({n_parts}, options);
    torch::Tensor count_qty = torch::zeros({n_parts}, options);

    if (n_parts == 0 || n_lines == 0) {
        return {sum_qty, count_qty};
    }

    int blocks = (n_lines + BLOCK_SIZE - 1) / BLOCK_SIZE;
    dim3 grid(blocks);
    dim3 block(BLOCK_SIZE);

    kernel_agg<<<grid, block>>>(
        l_partkey.data_ptr<int64_t>(),
        l_quantity.data_ptr<double>(),
        p_partkey.data_ptr<int64_t>(),
        sum_qty.data_ptr<double>(),
        count_qty.data_ptr<double>(),
        n_lines,
        n_parts
    );

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    cudaDeviceSynchronize();

    return {sum_qty, count_qty};
}

double launch_rev_cuda(
    torch::Tensor l_partkey,
    torch::Tensor l_quantity,
    torch::Tensor l_extendedprice,
    torch::Tensor p_partkey,
    torch::Tensor thresholds
) {
    TORCH_CHECK(l_partkey.is_cuda(), "l_partkey must be CUDA");
    TORCH_CHECK(l_quantity.is_cuda(), "l_quantity must be CUDA");
    TORCH_CHECK(l_extendedprice.is_cuda(), "l_extendedprice must be CUDA");
    TORCH_CHECK(p_partkey.is_cuda(), "p_partkey must be CUDA");
    TORCH_CHECK(thresholds.is_cuda(), "thresholds must be CUDA");

    l_partkey = l_partkey.contiguous();
    l_quantity = l_quantity.contiguous();
    l_extendedprice = l_extendedprice.contiguous();
    p_partkey = p_partkey.contiguous();
    thresholds = thresholds.contiguous();

    int64_t n_lines = l_partkey.numel();
    int64_t n_parts = p_partkey.numel();

    if (n_parts == 0 || n_lines == 0) {
        return 0.0;
    }

    torch::Tensor total_revenue = torch::zeros({1}, l_extendedprice.options());

    int blocks = (n_lines + BLOCK_SIZE - 1) / BLOCK_SIZE;
    dim3 grid(blocks);
    dim3 block(BLOCK_SIZE);

    kernel_rev<<<grid, block>>>(
        l_partkey.data_ptr<int64_t>(),
        l_quantity.data_ptr<double>(),
        l_extendedprice.data_ptr<double>(),
        p_partkey.data_ptr<int64_t>(),
        thresholds.data_ptr<double>(),
        total_revenue.data_ptr<double>(),
        n_lines,
        n_parts
    );

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    cudaDeviceSynchronize();

    return total_revenue.item<double>();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_agg_cuda", &launch_agg_cuda, "Q17 Aggregates");
    m.def("launch_rev_cuda", &launch_rev_cuda, "Q17 Revenue");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q17_cuda_")
    cu_path = os.path.join(tmpdir, "_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    
    return load(
        name="q17_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )

_EXT = _load_cuda()

def _query_core(
    l_partkey: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    part_keys: torch.Tensor,
) -> torch.Tensor:
    """
    Computes TPC-H Q17 revenue using fused CUDA kernels.
    
    GPU Execution:
    1. kernel_agg: Scans lineitems, binary searches part_keys, accumulates sum/count per part.
    2. Host: Computes thresholds (0.2 * avg) from aggregates.
    3. kernel_rev: Scans lineitems, binary searches part_keys, filters by threshold, sums revenue.
    
    This avoids intermediate tensor allocations (masks, indices) and fuses filter/project/aggregate.
    """
    n_parts = part_keys.numel()
    if n_parts == 0:
        return torch.tensor(0.0, dtype=torch.float64, device=l_partkey.device)

    # Ensure tensors are contiguous and on CUDA
    l_partkey = l_partkey.contiguous().cuda()
    l_quantity = l_quantity.contiguous().cuda()
    l_extendedprice = l_extendedprice.contiguous().cuda()
    part_keys = part_keys.contiguous().cuda()

    # 1. Compute Aggregates
    sum_qty, count_qty = _EXT.launch_agg_cuda(l_partkey, l_quantity, part_keys)
    
    # 2. Compute Thresholds on GPU (vectorized op)
    # avg = sum / count (handle div by zero)
    # threshold = 0.2 * avg
    eps = 1e-9
    avg_qty = sum_qty / torch.clamp(count_qty, min=eps)
    thresholds = 0.2 * avg_qty

    # 3. Compute Revenue
    revenue = _EXT.launch_rev_cuda(l_partkey, l_quantity, l_extendedprice, part_keys, thresholds)
    
    return torch.tensor(revenue, dtype=torch.float64, device=l_partkey.device)


def run_query(
    tables: dict[str, cudf.DataFrame],
    brand_val: str = "Brand#23",
    container_val: str = "MED BOX",
) -> float:
    """
    SQL:
        SELECT sum(l_extendedprice) / 7.0 AS avg_yearly
        FROM lineitem, part
        WHERE p_partkey = l_partkey
          AND p_brand = 'Brand#23'
          AND p_container = 'MED BOX'
          AND l_quantity < (SELECT 0.2 * avg(l_quantity)
                            FROM lineitem
                            WHERE l_partkey = p_partkey);
    Description: TPC-H Q17. Computes the small-quantity order revenue average for parts of a
        given brand and container.
        Optimized Path:
        1. cuDF: Filters 'part' table by brand/container (string ops).
        2. CUDA: Two fused passes over 'lineitem' tensors.
           - Pass 1: Binary search join + per-part quantity aggregation.
           - Pass 2: Binary search join + threshold filter + revenue sum.
        This eliminates intermediate masks/index tensors and reduces kernel launch overhead.
    Params:
        tables (dict[str, cudf.DataFrame]): Input tables.
        brand_val (str): Brand filter literal.
        container_val (str): Container filter literal.
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    # Filter part table in cuDF (efficient string filtering)
    part_mask = (df_part["p_brand"] == brand_val) & (df_part["p_container"] == container_val)
    df_part_f = df_part[part_mask]

    # Sort part keys for binary search in CUDA
    df_part_f = df_part_f.sort_values("p_partkey")
    
    # Move data to GPU tensors
    part_keys_t = torch.as_tensor(df_part_f["p_partkey"].to_cupy(), dtype=torch.int64)
    l_partkey_t = torch.as_tensor(df_lineitem["l_partkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    l_extendedprice_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)

    # Run optimized CUDA core
    res = _query_core(l_partkey_t, l_quantity_t, l_extendedprice_t, part_keys_t)
    
    # Final division
    return float((res / 7.0).item())
