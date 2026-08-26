import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>

#define BLOCK_SIZE 1024

__global__ void q17_build_avg_kernel(
    const int64_t* __restrict__ sel_idx,
    const double* __restrict__ sel_qty,
    double* __restrict__ sum_qty_ptr,
    double* __restrict__ cnt_qty_ptr,
    int64_t n_sel
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_sel) {
        int64_t part_idx = sel_idx[idx];
        double qty = sel_qty[idx];
        atomicAdd(&sum_qty_ptr[part_idx], qty);
        atomicAdd(&cnt_qty_ptr[part_idx], 1.0);
    }
}

__global__ void q17_filter_agg_kernel(
    const int64_t* __restrict__ sel_idx,
    const double* __restrict__ sel_qty,
    const double* __restrict__ sel_price,
    const double* __restrict__ avg_qty,
    double* __restrict__ out_ptr,
    int64_t n_sel
) {
    __shared__ double block_sum[BLOCK_SIZE];
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    double my_sum = 0.0;
    
    if (idx < n_sel) {
        int64_t part_idx = sel_idx[idx];
        double qty = sel_qty[idx];
        double threshold = 0.2 * avg_qty[part_idx];
        if (qty < threshold) {
            my_sum = sel_price[idx];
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
    TORCH_CHECK(l_partkey.is_cuda() && l_partkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(l_quantity.is_cuda() && l_quantity.scalar_type() == torch::kFloat64);
    TORCH_CHECK(l_extendedprice.is_cuda() && l_extendedprice.scalar_type() == torch::kFloat64);
    TORCH_CHECK(part_keys.is_cuda() && part_keys.scalar_type() == torch::kInt64);
    
    l_partkey = l_partkey.contiguous();
    l_quantity = l_quantity.contiguous();
    l_extendedprice = l_extendedprice.contiguous();
    part_keys = part_keys.contiguous();
    
    int64_t n_lineitem = l_partkey.numel();
    int64_t n_parts = part_keys.numel();
    
    // Sort part_keys
    auto sorted_result = torch::sort(part_keys);
    torch::Tensor sorted_keys = std::get<0>(sorted_result);
    
    // searchsorted: find index in sorted_keys for each l_partkey
    torch::Tensor idx = torch::searchsorted(sorted_keys, l_partkey);
    torch::Tensor idx_clamped = torch::clamp(idx, 0, n_parts - 1);
    
    // Membership check
    auto sorted_keys_val = sorted_keys.data_ptr<int64_t>();
    auto idx_clamped_val = idx_clamped.data_ptr<int64_t>();
    auto l_partkey_val = l_partkey.data_ptr<int64_t>();
    
    torch::Tensor in_part_mask = torch::zeros({n_lineitem}, l_partkey.options().dtype(torch::kBool));
    auto in_part_ptr = in_part_mask.data_ptr<bool>();
    
    int blocks = (n_lineitem + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    // Build membership in a simple kernel (or use torch ops)
    for (int64_t i = 0; i < n_lineitem; i++) {
        int64_t clamped_idx = idx_clamped_val[i];
        if (sorted_keys_val[clamped_idx] == l_partkey_val[i]) {
            in_part_ptr[i] = true;
        }
    }
    
    // Filter lineitems by membership
    torch::Tensor sel_mask = in_part_mask;
    torch::Tensor sel_idx_full = torch::where(sel_mask)[0];
    torch::Tensor sel_idx = torch::index_select(idx_clamped, 0, sel_idx_full);
    torch::Tensor sel_qty = torch::index_select(l_quantity, 0, sel_idx_full);
    torch::Tensor sel_price = torch::index_select(l_extendedprice, 0, sel_idx_full);
    
    int64_t n_sel = sel_idx.numel();
    
    // Build per-part sum and count of quantity
    auto sum_qty = torch::zeros({n_parts}, l_quantity.options());
    auto cnt_qty = torch::zeros({n_parts}, l_quantity.options());
    
    int blocks_sel = (n_sel + BLOCK_SIZE - 1) / BLOCK_SIZE;
    q17_build_avg_kernel<<<blocks_sel, BLOCK_SIZE>>>(
        sel_idx.data_ptr<int64_t>(),
        sel_qty.data_ptr<double>(),
        sum_qty.data_ptr<double>(),
        cnt_qty.data_ptr<double>(),
        n_sel
    );
    cudaDeviceSynchronize();
    
    // Compute average qty per part (avoid division by zero)
    auto avg_qty = torch::where(
        cnt_qty > 0,
        sum_qty / cnt_qty,
        torch::zeros_like(sum_qty)
    );
    
    // Filter by l_quantity < 0.2 * avg and sum price
    auto out = torch::zeros({1}, l_extendedprice.options());
    
    q17_filter_agg_kernel<<<blocks_sel, BLOCK_SIZE>>>(
        sel_idx.data_ptr<int64_t>(),
        sel_qty.data_ptr<double>(),
        sel_price.data_ptr<double>(),
        avg_qty.data_ptr<double>(),
        out.data_ptr<double>(),
        n_sel
    );
    cudaDeviceSynchronize();
    
    double total = out.item<double>();
    return total / 7.0;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q17_launcher", &q17_launcher, "TPC-H Q17 (CUDA)");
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
    """Launch fused CUDA kernel for Q17."""
    res = _EXT.q17_launcher(l_partkey, l_quantity, l_extendedprice, part_keys)
    return torch.tensor(res, dtype=torch.float64, device=l_partkey.device)

def _query_core(
    l_partkey: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    part_keys: torch.Tensor,
) -> torch.Tensor:
    """
    Compute TPC-H Q17: sum(l_extendedprice)/7.0 where l_quantity < 0.2 * avg(l_quantity) over parts.
    Uses fused CUDA kernels for membership check, average computation, and filtering.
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
        given brand and container. Uses fused CUDA kernels for:
        1. Filtering part table on brand and container (cuDF).
        2. Building dense membership check via searchsorted.
        3. Computing per-part average quantity via block-atomic reductions.
        4. Filtering lineitems and aggregating revenue in one fused kernel.
        This reduces HBM traffic and kernel launch overhead vs. eager PyTorch.
    
    Params:
        brand_val (str): brand filter literal for p_brand.
        container_val (str): container filter literal for p_container.
    
    Returns:
        float: avg_yearly revenue.
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    # Filter the part table using cuDF
    part_mask = (df_part["p_brand"] == brand_val) & (df_part["p_container"] == container_val)
    df_part_f = df_part[part_mask]

    # Transfer to GPU as contiguous tensors
    part_keys_t = torch.as_tensor(df_part_f["p_partkey"].to_cupy(), dtype=torch.int64)
    l_partkey_t = torch.as_tensor(df_lineitem["l_partkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    l_extendedprice_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)

    res = _query_core(l_partkey_t, l_quantity_t, l_extendedprice_t, part_keys_t)
    return float(res.item())
