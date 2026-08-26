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
#define MAX_GROUP_KEY 65536  // 256 * 256 for rf * 256 + ls encoding

__global__ void q1_kernel(
    const int32_t* __restrict__ rf_ptr,
    const int32_t* __restrict__ ls_ptr,
    const double* __restrict__ qty_ptr,
    const double* __restrict__ price_ptr,
    const double* __restrict__ disc_ptr,
    const double* __restrict__ tax_ptr,
    const int32_t* __restrict__ shipdate_ptr,
    int32_t shipdate_hi,
    double* __restrict__ sum_qty,
    double* __restrict__ sum_base_price,
    double* __restrict__ sum_disc_price,
    double* __restrict__ sum_charge,
    double* __restrict__ sum_disc,
    unsigned long long* __restrict__ count_order,
    int64_t n_elements
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    
    for (int64_t i = idx; i < n_elements; i += stride) {
        // Filter by shipdate
        if (shipdate_ptr[i] <= shipdate_hi) {
            int32_t rf = rf_ptr[i];
            int32_t ls = ls_ptr[i];
            
            // Compute group key same as reference: rf * 256 + ls
            int group_key = rf * 256 + ls;
            
            if (group_key >= 0 && group_key < MAX_GROUP_KEY) {
                double qty = qty_ptr[i];
                double price = price_ptr[i];
                double disc = disc_ptr[i];
                double tax = tax_ptr[i];
                
                double disc_price = price * (1.0 - disc);
                double charge = disc_price * (1.0 + tax);
                
                // Atomic add directly to global memory (simpler, correct)
                atomicAdd(&sum_qty[group_key], qty);
                atomicAdd(&sum_base_price[group_key], price);
                atomicAdd(&sum_disc_price[group_key], disc_price);
                atomicAdd(&sum_charge[group_key], charge);
                atomicAdd(&sum_disc[group_key], disc);
                atomicAdd(&count_order[group_key], 1ULL);
            }
        }
    }
}

std::vector<torch::Tensor> q1_launcher(
    torch::Tensor rf_codes,
    torch::Tensor ls_codes,
    torch::Tensor qty,
    torch::Tensor price,
    torch::Tensor disc,
    torch::Tensor tax,
    torch::Tensor shipdate_days,
    int32_t shipdate_hi
) {
    // Ensure all tensors are on CUDA and contiguous
    TORCH_CHECK(rf_codes.scalar_type() == torch::kInt32, "rf_codes must be int32");
    TORCH_CHECK(ls_codes.scalar_type() == torch::kInt32, "ls_codes must be int32");
    TORCH_CHECK(qty.scalar_type() == torch::kFloat64, "qty must be float64");
    TORCH_CHECK(price.scalar_type() == torch::kFloat64, "price must be float64");
    TORCH_CHECK(disc.scalar_type() == torch::kFloat64, "disc must be float64");
    TORCH_CHECK(tax.scalar_type() == torch::kFloat64, "tax must be float64");
    TORCH_CHECK(shipdate_days.scalar_type() == torch::kInt32, "shipdate_days must be int32");
    
    if (!rf_codes.is_cuda()) rf_codes = rf_codes.cuda();
    if (!ls_codes.is_cuda()) ls_codes = ls_codes.cuda();
    if (!qty.is_cuda()) qty = qty.cuda();
    if (!price.is_cuda()) price = price.cuda();
    if (!disc.is_cuda()) disc = disc.cuda();
    if (!tax.is_cuda()) tax = tax.cuda();
    if (!shipdate_days.is_cuda()) shipdate_days = shipdate_days.cuda();
    
    rf_codes = rf_codes.contiguous();
    ls_codes = ls_codes.contiguous();
    qty = qty.contiguous();
    price = price.contiguous();
    disc = disc.contiguous();
    tax = tax.contiguous();
    shipdate_days = shipdate_days.contiguous();
    
    int64_t n = rf_codes.numel();
    TORCH_CHECK(ls_codes.numel() == n, "ls_codes must match rf_codes length");
    TORCH_CHECK(qty.numel() == n, "qty must match rf_codes length");
    TORCH_CHECK(price.numel() == n, "price must match rf_codes length");
    TORCH_CHECK(disc.numel() == n, "disc must match rf_codes length");
    TORCH_CHECK(tax.numel() == n, "tax must match rf_codes length");
    TORCH_CHECK(shipdate_days.numel() == n, "shipdate_days must match rf_codes length");
    
    // Output tensors: one per possible group key (65536 max)
    auto options = torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCUDA);
    auto count_options = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);
    
    torch::Tensor sum_qty = torch::zeros({MAX_GROUP_KEY}, options);
    torch::Tensor sum_base_price = torch::zeros({MAX_GROUP_KEY}, options);
    torch::Tensor sum_disc_price = torch::zeros({MAX_GROUP_KEY}, options);
    torch::Tensor sum_charge = torch::zeros({MAX_GROUP_KEY}, options);
    torch::Tensor sum_disc = torch::zeros({MAX_GROUP_KEY}, options);
    torch::Tensor count_order = torch::zeros({MAX_GROUP_KEY}, count_options);
    
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    blocks = std::min(blocks, 65535);
    blocks = std::max(blocks, 32);
    
    q1_kernel<<<blocks, BLOCK_SIZE>>>(
        rf_codes.data_ptr<int32_t>(),
        ls_codes.data_ptr<int32_t>(),
        qty.data_ptr<double>(),
        price.data_ptr<double>(),
        disc.data_ptr<double>(),
        tax.data_ptr<double>(),
        shipdate_days.data_ptr<int32_t>(),
        shipdate_hi,
        sum_qty.data_ptr<double>(),
        sum_base_price.data_ptr<double>(),
        sum_disc_price.data_ptr<double>(),
        sum_charge.data_ptr<double>(),
        sum_disc.data_ptr<double>(),
        (unsigned long long*)count_order.data_ptr<int64_t>(),
        n
    );
    
    // Check for kernel errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(err));
    }
    
    return {sum_qty, sum_base_price, sum_disc_price, sum_charge, sum_disc, count_order};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q1_launcher", &q1_launcher, "TPC-H Q1 pricing summary (CUDA fused kernel)");
}
'''

def _load_cuda():
    """Compile CUDA kernel at import time using torch.utils.cpp_extension.load()."""
    tmpdir = tempfile.mkdtemp(prefix="tpch_q1_cuda_")
    cu_path = os.path.join(tmpdir, "_q1_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    
    # H100 uses sm_90
    ext = load(
        name="tpch_q1_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )
    return ext

# Compile once at module import
_EXT = _load_cuda()


def _query_core(
    l_returnflag_code: torch.Tensor,
    l_linestatus_code: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_tax: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    shipdate_hi_days: int,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor,
]:
    """
    Fused CUDA kernel for TPC-H Q1: filter + project + group-by aggregation.
    
    GPU execution: Single fused kernel processes all rows with:
    - Date filter (l_shipdate <= shipdate_hi)
    - Group key computation (rf * 256 + ls) matching reference exactly
    - Direct atomic adds to global output buffers
    
    This is memory-bound optimization: one pass through HBM instead of multiple
    cuDF/PyTorch operations. Uses same group encoding as reference for correctness.
    
    Returns tuples of (rf_out, ls_out, sum_qty, sum_base_price, sum_disc_price,
    sum_charge, avg_qty, avg_price, avg_disc, count_order) sorted by (rf, ls).
    """
    # Launch fused CUDA kernel
    results = _EXT.q1_launcher(
        l_returnflag_code,
        l_linestatus_code,
        l_quantity,
        l_extendedprice,
        l_discount,
        l_tax,
        l_shipdate_days,
        shipdate_hi_days,
    )
    
    sum_qty, sum_base_price, sum_disc_price, sum_charge, sum_disc, count_order = results
    
    # Find groups with data (count > 0) - same as reference's torch.unique approach
    mask = count_order > 0
    group_keys = torch.nonzero(mask, as_tuple=True)[0]
    
    if group_keys.numel() == 0:
        # No data after filter - return empty tensors
        return (
            torch.empty(0, dtype=torch.int64, device=count_order.device),
            torch.empty(0, dtype=torch.int64, device=count_order.device),
            torch.empty(0, dtype=torch.float64, device=count_order.device),
            torch.empty(0, dtype=torch.float64, device=count_order.device),
            torch.empty(0, dtype=torch.float64, device=count_order.device),
            torch.empty(0, dtype=torch.float64, device=count_order.device),
            torch.empty(0, dtype=torch.float64, device=count_order.device),
            torch.empty(0, dtype=torch.float64, device=count_order.device),
            torch.empty(0, dtype=torch.float64, device=count_order.device),
            torch.empty(0, dtype=torch.int64, device=count_order.device),
        )
    
    # Extract data for active groups
    sum_qty = sum_qty[group_keys]
    sum_base_price = sum_base_price[group_keys]
    sum_disc_price = sum_disc_price[group_keys]
    sum_charge = sum_charge[group_keys]
    sum_disc = sum_disc[group_keys]
    count_order = count_order[group_keys]
    
    # Compute averages
    count_f = count_order.to(torch.float64)
    avg_qty = sum_qty / count_f
    avg_price = sum_base_price / count_f
    avg_disc = sum_disc / count_f
    
    # Decode group keys back to rf and ls (same as reference)
    rf_out = group_keys // 256
    ls_out = group_keys % 256
    
    # Sort by (rf, ls) - same as reference
    order = torch.argsort(group_keys)
    
    return (
        rf_out[order],
        ls_out[order],
        sum_qty[order],
        sum_base_price[order],
        sum_disc_price[order],
        sum_charge[order],
        avg_qty[order],
        avg_price[order],
        avg_disc[order],
        count_order[order],
    )


def run_query(tables: dict[str, cudf.DataFrame], shipdate_hi: str = "1998-09-02") -> cudf.DataFrame:
    """
    SQL: SELECT l_returnflag, l_linestatus, sum(l_quantity) AS sum_qty, 
         sum(l_extendedprice) AS sum_base_price,
         sum(l_extendedprice * (1 - l_discount)) AS sum_disc_price,
         sum(l_extendedprice * (1 - l_discount) * (1 + l_tax)) AS sum_charge,
         avg(l_quantity) AS avg_qty, avg(l_extendedprice) AS avg_price, 
         avg(l_discount) AS avg_disc, count(*) AS count_order 
         FROM lineitem WHERE l_shipdate <= CAST('1998-09-02' AS date)
         GROUP BY l_returnflag, l_linestatus ORDER BY l_returnflag, l_linestatus;
    
    Description: TPC-H Q1 pricing summary report. Uses fused CUDA kernel for 
    memory-bound optimization: single GPU pass for filter→project→aggregate 
    instead of multiple cuDF/PyTorch operations. Uses same group encoding 
    (rf * 256 + ls) as reference for exact correctness.
    
    Params:
        tables (dict[str, cudf.DataFrame]): Input tables, must include 'lineitem'.
        shipdate_hi (str): Upper-bound ship date filter (default: "1998-09-02").
    
    Returns:
        cudf.DataFrame: Aggregated results with 10 columns matching SELECT clause.
    """
    df_lineitem = tables["lineitem"]
    
    # Convert shipdate bound to int32 epoch days (matches reference)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)
    
    # Encode string columns as categorical codes (single-char strings → int32)
    rf_series = df_lineitem["l_returnflag"].astype("str")
    ls_series = df_lineitem["l_linestatus"].astype("str")
    
    # Use categorical encoding for efficient GPU processing
    rf_codes = rf_series.astype("category")
    ls_codes = ls_series.astype("category")
    rf_categories = rf_codes.cat.categories.to_pandas().tolist()
    ls_categories = ls_codes.cat.categories.to_pandas().tolist()
    
    # Convert to GPU tensors with correct dtypes
    l_returnflag_code_t = torch.as_tensor(
        rf_codes.cat.codes.astype("int32").to_cupy(), dtype=torch.int32
    )
    l_linestatus_code_t = torch.as_tensor(
        ls_codes.cat.codes.astype("int32").to_cupy(), dtype=torch.int32
    )
    l_quantity_t = torch.as_tensor(
        df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64
    )
    l_extendedprice_t = torch.as_tensor(
        df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64
    )
    l_discount_t = torch.as_tensor(
        df_lineitem["l_discount"].to_cupy(), dtype=torch.float64
    )
    l_tax_t = torch.as_tensor(
        df_lineitem["l_tax"].to_cupy(), dtype=torch.float64
    )
    l_shipdate_days_t = torch.as_tensor(
        ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy(),
        dtype=torch.int32,
    )
    
    # Execute fused CUDA kernel
    (
        rf_out, ls_out, sum_qty, sum_base_price, sum_disc_price,
        sum_charge, avg_qty, avg_price, avg_disc, count_order,
    ) = _query_core(
        l_returnflag_code_t,
        l_linestatus_code_t,
        l_quantity_t,
        l_extendedprice_t,
        l_discount_t,
        l_tax_t,
        l_shipdate_days_t,
        shipdate_hi_days,
    )
    
    # Decode category codes back to original strings
    rf_out_host = rf_out.cpu().tolist()
    ls_out_host = ls_out.cpu().tolist()
    rf_strs = [rf_categories[i] for i in rf_out_host]
    ls_strs = [ls_categories[i] for i in ls_out_host]
    
    # Build result DataFrame (matches reference column order and types)
    return cudf.DataFrame({
        "l_returnflag": cudf.Series(rf_strs),
        "l_linestatus": cudf.Series(ls_strs),
        "sum_qty": sum_qty.cpu(),
        "sum_base_price": sum_base_price.cpu(),
        "sum_disc_price": sum_disc_price.cpu(),
        "sum_charge": sum_charge.cpu(),
        "avg_qty": avg_qty.cpu(),
        "avg_price": avg_price.cpu(),
        "avg_disc": avg_disc.cpu(),
        "count_order": count_order.cpu(),
    })
