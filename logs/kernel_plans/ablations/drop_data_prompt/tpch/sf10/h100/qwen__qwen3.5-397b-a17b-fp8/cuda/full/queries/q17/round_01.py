import os
import tempfile
import torch
import cudf
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 1024

// Kernel 1: Aggregate quantity per part index
__global__ void aggregate_qty_kernel(
    const int32_t* __restrict__ part_idx,
    const double* __restrict__ quantity,
    double* __restrict__ sum_qty,
    double* __restrict__ cnt_qty,
    int64_t n_rows
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_rows) return;

    int32_t p_idx = part_idx[idx];
    if (p_idx < 0) return;

    double qty = quantity[idx];
    atomicAdd(&sum_qty[p_idx], qty);
    atomicAdd(&cnt_qty[p_idx], 1.0);
}

// Kernel 2: Filter and sum price
__global__ void sum_price_kernel(
    const int32_t* __restrict__ part_idx,
    const double* __restrict__ quantity,
    const double* __restrict__ price,
    const double* __restrict__ thresholds,
    double* __restrict__ total,
    int64_t n_rows
) {
    __shared__ double block_sum[BLOCK_SIZE];
    block_sum[threadIdx.x] = 0.0;
    __syncthreads();

    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    double my_sum = 0.0;

    // Grid-stride loop
    int64_t stride = (int64_t)blockDim.x * gridDim.x;
    for (int64_t i = idx; i < n_rows; i += stride) {
        int32_t p_idx = part_idx[i];
        if (p_idx >= 0) {
            double thresh = thresholds[p_idx];
            if (quantity[i] < thresh) {
                my_sum += price[i];
            }
        }
    }

    block_sum[threadIdx.x] = my_sum;
    __syncthreads();

    // Block reduction
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            block_sum[threadIdx.x] += block_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(total, block_sum[0]);
    }
}

std::vector<torch::Tensor> q17_launcher(
    torch::Tensor part_idx,
    torch::Tensor quantity,
    torch::Tensor price,
    int32_t n_parts
) {
    // Ensure CUDA and contiguous
    if (!part_idx.is_cuda()) part_idx = part_idx.cuda();
    if (!quantity.is_cuda()) quantity = quantity.cuda();
    if (!price.is_cuda()) price = price.cuda();
    
    part_idx = part_idx.contiguous();
    quantity = quantity.contiguous();
    price = price.contiguous();

    int64_t n_rows = part_idx.numel();
    
    // Output tensors for Kernel 1
    auto options = quantity.options().dtype(torch::kFloat64);
    auto sum_qty = torch::zeros({n_parts}, options);
    auto cnt_qty = torch::zeros({n_parts}, options);
    
    // Launch Kernel 1
    int blocks1 = (int)((n_rows + BLOCK_SIZE - 1) / BLOCK_SIZE);
    // H100 supports large grids, but cap to int max just in case
    if (blocks1 > 2000000000) blocks1 = 2000000000;
    
    aggregate_qty_kernel<<<blocks1, BLOCK_SIZE>>>(
        part_idx.data_ptr<int32_t>(),
        quantity.data_ptr<double>(),
        sum_qty.data_ptr<double>(),
        cnt_qty.data_ptr<double>(),
        n_rows
    );

    // Compute thresholds on host
    torch::Tensor thresholds = torch::zeros({n_parts}, options);
    
    auto sum_qty_acc = sum_qty.accessor<double, 1>();
    auto cnt_qty_acc = cnt_qty.accessor<double, 1>();
    auto thresh_acc = thresholds.accessor<double, 1>();
    
    for (int32_t i = 0; i < n_parts; ++i) {
        double cnt = cnt_qty_acc[i];
        if (cnt > 0) {
            thresh_acc[i] = 0.2 * (sum_qty_acc[i] / cnt);
        } else {
            thresh_acc[i] = 0.0;
        }
    }
    
    thresholds = thresholds.cuda().contiguous();

    // Output for Kernel 2
    auto total = torch::zeros({1}, options);
    
    // Launch Kernel 2
    int blocks2 = (int)((n_rows + BLOCK_SIZE - 1) / BLOCK_SIZE);
    if (blocks2 > 2000000000) blocks2 = 2000000000;
    
    sum_price_kernel<<<blocks2, BLOCK_SIZE>>>(
        part_idx.data_ptr<int32_t>(),
        quantity.data_ptr<double>(),
        price.data_ptr<double>(),
        thresholds.data_ptr<double>(),
        total.data_ptr<double>(),
        n_rows
    );

    return {total};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q17_launcher", &q17_launcher, "TPC-H Q17 CUDA launcher");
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
    )

_EXT = _load_cuda()

def _query_core(
    l_partkey: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    part_keys: torch.Tensor,
) -> torch.Tensor:
    """
    CUDA optimized core for TPC-H Q17.
    1. Maps lineitem partkeys to filtered part indices.
    2. Aggregates quantity per part index (CUDA Kernel 1).
    3. Computes thresholds on host.
    4. Filters and sums price (CUDA Kernel 2).
    """
    # Ensure inputs are on CUDA and contiguous
    l_partkey = l_partkey.cuda().contiguous()
    l_quantity = l_quantity.cuda().contiguous()
    l_extendedprice = l_extendedprice.cuda().contiguous()
    part_keys = part_keys.cuda().contiguous()
    
    # Sort part_keys for searchsorted
    sorted_keys, _ = torch.sort(part_keys)
    n_parts = sorted_keys.numel()
    
    if n_parts == 0:
        return torch.tensor(0.0, dtype=torch.float64, device=l_quantity.device)
    
    # Map lineitem partkeys to indices in sorted_keys
    idx = torch.searchsorted(sorted_keys, l_partkey)
    idx_clamped = torch.clamp(idx, max=n_parts - 1)
    
    # Validate membership
    in_part = sorted_keys[idx_clamped] == l_partkey
    part_idx = idx_clamped.to(torch.int32)
    part_idx[~in_part] = -1
    part_idx = part_idx.contiguous()
    
    # Launch CUDA kernels
    results = _EXT.q17_launcher(part_idx, l_quantity, l_extendedprice, n_parts)
    total = results[0]
    
    return total / 7.0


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
    Description: TPC-H Q17. Uses CUDA kernels for aggregation and filtered summation.
        cuDF filters the part table. PyTorch handles index mapping. CUDA kernels perform
        the heavy aggregation and summation to minimize host-device transfer and kernel launch overhead.
    Params:
        brand_val (str): brand filter literal for p_brand.
        container_val (str): container filter literal for p_container.
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    # Filter the part table first (cuDF)
    part_mask = (df_part["p_brand"] == brand_val) & (df_part["p_container"] == container_val)
    df_part_f = df_part[part_mask]

    # Convert to tensors
    part_keys_t = torch.as_tensor(df_part_f["p_partkey"].to_cupy(), dtype=torch.int64)
    l_partkey_t = torch.as_tensor(df_lineitem["l_partkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    l_extendedprice_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)

    res = _query_core(l_partkey_t, l_quantity_t, l_extendedprice_t, part_keys_t)
    return float(res.item())
