import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cmath>

#define BLOCK_SIZE 1024

__global__ void q17_avg_kernel(
    const int64_t* __restrict__ l_partkey_ptr,
    const double* __restrict__ l_quantity_ptr,
    int64_t n_lineitems,
    const int64_t* __restrict__ part_keys_ptr,
    int64_t n_parts,
    double* __restrict__ out_sum_qty,
    double* __restrict__ out_cnt
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n_lineitems) {
        int64_t partkey = l_partkey_ptr[idx];
        double qty = l_quantity_ptr[idx];
        
        // Binary search in sorted part_keys to find index
        int64_t left = 0, right = n_parts - 1;
        int64_t found_idx = -1;
        
        while (left <= right) {
            int64_t mid = left + (right - left) / 2;
            if (part_keys_ptr[mid] == partkey) {
                found_idx = mid;
                break;
            } else if (part_keys_ptr[mid] < partkey) {
                left = mid + 1;
            } else {
                right = mid - 1;
            }
        }
        
        // If partkey found in part_keys, accumulate
        if (found_idx >= 0) {
            atomicAdd(&out_sum_qty[found_idx], qty);
            atomicAdd(&out_cnt[found_idx], 1.0);
        }
    }
}

__global__ void q17_filter_kernel(
    const int64_t* __restrict__ l_partkey_ptr,
    const double* __restrict__ l_quantity_ptr,
    const double* __restrict__ l_extendedprice_ptr,
    int64_t n_lineitems,
    const int64_t* __restrict__ part_keys_ptr,
    const double* __restrict__ avg_qty_ptr,
    int64_t n_parts,
    double* __restrict__ out_ptr
) {
    __shared__ double block_sum[BLOCK_SIZE];
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    double my_sum = 0.0;
    
    if (idx < n_lineitems) {
        int64_t partkey = l_partkey_ptr[idx];
        double qty = l_quantity_ptr[idx];
        double price = l_extendedprice_ptr[idx];
        
        // Binary search to find partkey in sorted part_keys
        int64_t left = 0, right = n_parts - 1;
        int64_t found_idx = -1;
        
        while (left <= right) {
            int64_t mid = left + (right - left) / 2;
            if (part_keys_ptr[mid] == partkey) {
                found_idx = mid;
                break;
            } else if (part_keys_ptr[mid] < partkey) {
                left = mid + 1;
            } else {
                right = mid - 1;
            }
        }
        
        // Check if partkey in filtered parts and qty < 0.2 * avg
        if (found_idx >= 0) {
            double threshold = 0.2 * avg_qty_ptr[found_idx];
            if (qty < threshold) {
                my_sum = price;
            }
        }
    }
    
    block_sum[threadIdx.x] = my_sum;
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s)
            block_sum[threadIdx.x] += block_sum[threadIdx.x + s];
        __syncthreads();
    }
    
    if (threadIdx.x == 0)
        atomicAdd(out_ptr, block_sum[0]);
}

double q17_launcher(
    torch::Tensor l_partkey,
    torch::Tensor l_quantity,
    torch::Tensor l_extendedprice,
    torch::Tensor part_keys
) {
    TORCH_CHECK(l_partkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(l_quantity.scalar_type() == torch::kFloat64);
    TORCH_CHECK(l_extendedprice.scalar_type() == torch::kFloat64);
    TORCH_CHECK(part_keys.scalar_type() == torch::kInt64);
    
    if (!l_partkey.is_cuda()) l_partkey = l_partkey.cuda();
    if (!l_quantity.is_cuda()) l_quantity = l_quantity.cuda();
    if (!l_extendedprice.is_cuda()) l_extendedprice = l_extendedprice.cuda();
    if (!part_keys.is_cuda()) part_keys = part_keys.cuda();
    
    l_partkey = l_partkey.contiguous();
    l_quantity = l_quantity.contiguous();
    l_extendedprice = l_extendedprice.contiguous();
    part_keys = part_keys.contiguous();
    
    int64_t n_lineitems = l_partkey.numel();
    int64_t n_parts = part_keys.numel();
    
    // Step 1: Sort part_keys and get indices
    auto sorted_result = torch::sort(part_keys);
    auto sorted_keys = std::get<0>(sorted_result);
    
    // Step 2: Compute per-part average quantity
    auto sum_qty = torch::zeros({n_parts}, l_quantity.options());
    auto cnt_qty = torch::zeros({n_parts}, l_quantity.options());
    
    int blocks_avg = (n_lineitems + BLOCK_SIZE - 1) / BLOCK_SIZE;
    q17_avg_kernel<<<blocks_avg, BLOCK_SIZE>>>(
        l_partkey.data_ptr<int64_t>(),
        l_quantity.data_ptr<double>(),
        n_lineitems,
        sorted_keys.data_ptr<int64_t>(),
        n_parts,
        sum_qty.data_ptr<double>(),
        cnt_qty.data_ptr<double>()
    );
    
    auto avg_qty = torch::where(
        cnt_qty > 0,
        sum_qty / cnt_qty,
        torch::zeros_like(sum_qty)
    );
    
    // Step 3: Filter and sum
    auto out = torch::zeros({1}, l_extendedprice.options());
    int blocks_filter = (n_lineitems + BLOCK_SIZE - 1) / BLOCK_SIZE;
    q17_filter_kernel<<<blocks_filter, BLOCK_SIZE>>>(
        l_partkey.data_ptr<int64_t>(),
        l_quantity.data_ptr<double>(),
        l_extendedprice.data_ptr<double>(),
        n_lineitems,
        sorted_keys.data_ptr<int64_t>(),
        avg_qty.data_ptr<double>(),
        n_parts,
        out.data_ptr<double>()
    );
    
    return out.item<double>() / 7.0;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q17_launcher", &q17_launcher, "TPC-H Q17 revenue (CUDA)");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q17_cuda_")
    cu_path = os.path.join(tmpdir, "_q17_kernels.cu")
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

def _launch_q17(
    l_partkey: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    part_keys: torch.Tensor,
) -> torch.Tensor:
    rev = _EXT.q17_launcher(l_partkey, l_quantity, l_extendedprice, part_keys)
    return torch.tensor(rev, dtype=torch.float64, device=l_partkey.device)

def _query_core(
    l_partkey: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    part_keys: torch.Tensor,
) -> torch.Tensor:
    """
    Compute TPC-H Q17: sum(l_extendedprice)/7.0 where l_quantity < 0.2 * avg(l_quantity) over parts
    matching brand/container filters, grouped by partkey.
    
    Runs on GPU via CUDA kernels:
    - First pass: compute per-part average quantity via atomic accumulation
    - Second pass: filter lineitems and sum prices where qty < 0.2 * avg
    
    Uses coalesced memory access and block-level reduction with atomic adds for efficiency.
    """
    return _launch_q17(l_partkey, l_quantity, l_extendedprice, part_keys)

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
        given brand and container. Correlated subquery is evaluated as a grouped average over
        all lineitems for each filtered partkey.
    Params:
        brand_val (str): brand filter literal for p_brand.
        container_val (str): container filter literal for p_container.
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    # Filter the part table first
    part_mask = (df_part["p_brand"] == brand_val) & (df_part["p_container"] == container_val)
    df_part_f = df_part[part_mask]

    part_keys_t = torch.as_tensor(df_part_f["p_partkey"].to_cupy(), dtype=torch.int64)
    l_partkey_t = torch.as_tensor(df_lineitem["l_partkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    l_extendedprice_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)

    res = _query_core(l_partkey_t, l_quantity_t, l_extendedprice_t, part_keys_t)
    return float(res.item())
