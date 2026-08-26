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
#define MAX_RF_CODES 3
#define MAX_LS_CODES 2
#define NUM_GROUPS (MAX_RF_CODES * MAX_LS_CODES)

// Fused TPC-H Q1 kernel: filter + project + groupby aggregate in single pass
// Group encoding: rf_code * MAX_LS_CODES + ls_code
// Memory-bound optimization: coalesced loads, shared-memory block reduce, one atomicAdd per block per group

__global__ void q1_kernel(
    const int32_t* __restrict__ rf_codes,
    const int32_t* __restrict__ ls_codes,
    const double* __restrict__ quantity,
    const double* __restrict__ extendedprice,
    const double* __restrict__ discount,
    const double* __restrict__ tax,
    const int32_t* __restrict__ shipdate_days,
    int32_t shipdate_hi_days,
    double* __restrict__ sum_qty,
    double* __restrict__ sum_base_price,
    double* __restrict__ sum_disc_price,
    double* __restrict__ sum_charge,
    double* __restrict__ sum_disc,
    double* __restrict__ count_order,
    int64_t n_elements
) {
    // Shared memory for block-level reduction (up to 6 groups)
    __shared__ double block_sum_qty[NUM_GROUPS];
    __shared__ double block_sum_base_price[NUM_GROUPS];
    __shared__ double block_sum_disc_price[NUM_GROUPS];
    __shared__ double block_sum_charge[NUM_GROUPS];
    __shared__ double block_sum_disc[NUM_GROUPS];
    __shared__ double block_count_order[NUM_GROUPS];
    
    // Initialize shared memory
    for (int g = threadIdx.x; g < NUM_GROUPS; g += blockDim.x) {
        block_sum_qty[g] = 0.0;
        block_sum_base_price[g] = 0.0;
        block_sum_disc_price[g] = 0.0;
        block_sum_charge[g] = 0.0;
        block_sum_disc[g] = 0.0;
        block_count_order[g] = 0.0;
    }
    __syncthreads();
    
    // Per-thread accumulators in registers
    double thread_sum_qty[NUM_GROUPS] = {0.0};
    double thread_sum_base_price[NUM_GROUPS] = {0.0};
    double thread_sum_disc_price[NUM_GROUPS] = {0.0};
    double thread_sum_charge[NUM_GROUPS] = {0.0};
    double thread_sum_disc[NUM_GROUPS] = {0.0};
    double thread_count_order[NUM_GROUPS] = {0.0};
    
    // Grid-stride loop for large tables
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)blockDim.x * gridDim.x;
    
    for (int64_t i = idx; i < n_elements; i += stride) {
        // Filter: shipdate <= shipdate_hi_days
        if (shipdate_days[i] > shipdate_hi_days) continue;
        
        // Get codes (already re-encoded to small integers in Python)
        int32_t rf = rf_codes[i];
        int32_t ls = ls_codes[i];
        
        // Bounds check
        if (rf < 0 || rf >= MAX_RF_CODES || ls < 0 || ls >= MAX_LS_CODES) continue;
        
        int group = rf * MAX_LS_CODES + ls;
        
        double qty = quantity[i];
        double price = extendedprice[i];
        double disc = discount[i];
        double t = tax[i];
        
        // Project computations in registers
        double disc_price = price * (1.0 - disc);
        double charge = disc_price * (1.0 + t);
        
        // Accumulate per-thread partials
        thread_sum_qty[group] += qty;
        thread_sum_base_price[group] += price;
        thread_sum_disc_price[group] += disc_price;
        thread_sum_charge[group] += charge;
        thread_sum_disc[group] += disc;
        thread_count_order[group] += 1.0;
    }
    
    // Reduce thread partials to shared memory
    for (int g = 0; g < NUM_GROUPS; g++) {
        if (thread_count_order[g] > 0.0) {
            atomicAdd(&block_sum_qty[g], thread_sum_qty[g]);
            atomicAdd(&block_sum_base_price[g], thread_sum_base_price[g]);
            atomicAdd(&block_sum_disc_price[g], thread_sum_disc_price[g]);
            atomicAdd(&block_sum_charge[g], thread_sum_charge[g]);
            atomicAdd(&block_sum_disc[g], thread_sum_disc[g]);
            atomicAdd(&block_count_order[g], thread_count_order[g]);
        }
    }
    __syncthreads();
    
    // EVERY block atomically adds its block sums to global memory
    // (not just block 0 - shared memory is per-block, not global)
    for (int g = threadIdx.x; g < NUM_GROUPS; g += blockDim.x) {
        if (block_count_order[g] > 0.0) {
            atomicAdd(&sum_qty[g], block_sum_qty[g]);
            atomicAdd(&sum_base_price[g], block_sum_base_price[g]);
            atomicAdd(&sum_disc_price[g], block_sum_disc_price[g]);
            atomicAdd(&sum_charge[g], block_sum_charge[g]);
            atomicAdd(&sum_disc[g], block_sum_disc[g]);
            atomicAdd(&count_order[g], block_count_order[g]);
        }
    }
}

std::vector<torch::Tensor> q1_launcher(
    torch::Tensor rf_codes,
    torch::Tensor ls_codes,
    torch::Tensor quantity,
    torch::Tensor extendedprice,
    torch::Tensor discount,
    torch::Tensor tax,
    torch::Tensor shipdate_days,
    int32_t shipdate_hi_days
) {
    TORCH_CHECK(rf_codes.scalar_type() == torch::kInt32, "rf_codes must be int32");
    TORCH_CHECK(ls_codes.scalar_type() == torch::kInt32, "ls_codes must be int32");
    TORCH_CHECK(quantity.scalar_type() == torch::kFloat64, "quantity must be float64");
    TORCH_CHECK(extendedprice.scalar_type() == torch::kFloat64, "extendedprice must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(tax.scalar_type() == torch::kFloat64, "tax must be float64");
    TORCH_CHECK(shipdate_days.scalar_type() == torch::kInt32, "shipdate_days must be int32");
    
    // Move to CUDA if not already
    if (!rf_codes.is_cuda()) rf_codes = rf_codes.cuda();
    if (!ls_codes.is_cuda()) ls_codes = ls_codes.cuda();
    if (!quantity.is_cuda()) quantity = quantity.cuda();
    if (!extendedprice.is_cuda()) extendedprice = extendedprice.cuda();
    if (!discount.is_cuda()) discount = discount.cuda();
    if (!tax.is_cuda()) tax = tax.cuda();
    if (!shipdate_days.is_cuda()) shipdate_days = shipdate_days.cuda();
    
    // Ensure contiguous
    rf_codes = rf_codes.contiguous();
    ls_codes = ls_codes.contiguous();
    quantity = quantity.contiguous();
    extendedprice = extendedprice.contiguous();
    discount = discount.contiguous();
    tax = tax.contiguous();
    shipdate_days = shipdate_days.contiguous();
    
    int64_t n = rf_codes.numel();
    if (n == 0) {
        // Empty table: return zero tensors
        auto options = torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCUDA);
        auto int64_options = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);
        return {
            torch::zeros({NUM_GROUPS}, options),
            torch::zeros({NUM_GROUPS}, options),
            torch::zeros({NUM_GROUPS}, options),
            torch::zeros({NUM_GROUPS}, options),
            torch::zeros({NUM_GROUPS}, options),
            torch::zeros({NUM_GROUPS}, int64_options)
        };
    }
    
    auto options = torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCUDA);
    auto int64_options = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);
    
    auto sum_qty = torch::zeros({NUM_GROUPS}, options);
    auto sum_base_price = torch::zeros({NUM_GROUPS}, options);
    auto sum_disc_price = torch::zeros({NUM_GROUPS}, options);
    auto sum_charge = torch::zeros({NUM_GROUPS}, options);
    auto sum_disc = torch::zeros({NUM_GROUPS}, options);
    auto count_order = torch::zeros({NUM_GROUPS}, options);  // Use float64 for atomics
    
    // Launch configuration for H100
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    if (blocks > 65535) blocks = 65535;  // CUDA grid limit
    
    q1_kernel<<<blocks, BLOCK_SIZE>>>(
        rf_codes.data_ptr<int32_t>(),
        ls_codes.data_ptr<int32_t>(),
        quantity.data_ptr<double>(),
        extendedprice.data_ptr<double>(),
        discount.data_ptr<double>(),
        tax.data_ptr<double>(),
        shipdate_days.data_ptr<int32_t>(),
        shipdate_hi_days,
        sum_qty.data_ptr<double>(),
        sum_base_price.data_ptr<double>(),
        sum_disc_price.data_ptr<double>(),
        sum_charge.data_ptr<double>(),
        sum_disc.data_ptr<double>(),
        count_order.data_ptr<double>(),
        n
    );
    
    cudaDeviceSynchronize();
    
    // Convert count_order from float64 to int64
    auto count_order_int64 = count_order.to(torch::kInt64);
    
    return {sum_qty, sum_base_price, sum_disc_price, sum_charge, sum_disc, count_order_int64};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q1_launcher", &q1_launcher, "TPC-H Q1 pricing summary (CUDA fused kernel)");
}
'''

def _load_cuda():
    """Compile CUDA kernel at import time via torch.utils.cpp_extension.load()."""
    tmpdir = tempfile.mkdtemp(prefix="q1_cuda_")
    cu_path = os.path.join(tmpdir, "_q1_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q1_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],  # H100 = sm_90
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()

MAX_RF_CODES = 3
MAX_LS_CODES = 2
NUM_GROUPS = MAX_RF_CODES * MAX_LS_CODES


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
    CUDA-accelerated TPC-H Q1 aggregation core.
    
    GPU: Single fused CUDA kernel performs filter (shipdate) + project (disc_price, charge)
         + groupby aggregate (up to 6 groups: 3 rf × 2 ls) with shared-memory block reduction.
         ALL blocks atomically add their block sums to global memory (not just block 0).
    CPU: Re-encodes category codes to 0,1,2, filters zero-count groups, sorts output.
    
    Why faster: Memory-bound column scan fused into one kernel pass reduces HBM traffic
                vs multiple cuDF/PyTorch operations. Block-level reduction minimizes
                global atomics (one per block per group vs one per thread).
    """
    # Get unique category values for decoding later
    rf_unique = torch.unique(l_returnflag_code)
    ls_unique = torch.unique(l_linestatus_code)
    
    # Store mappings for decode (preserve original codes)
    rf_categories = rf_unique.cpu().tolist()
    ls_categories = ls_unique.cpu().tolist()
    
    # Create reverse mapping: original code -> small index (0, 1, 2 for rf; 0, 1 for ls)
    rf_max = int(rf_unique.max().item()) if rf_unique.numel() > 0 else 0
    ls_max = int(ls_unique.max().item()) if ls_unique.numel() > 0 else 0
    
    rf_map = torch.zeros(rf_max + 1, dtype=torch.int32, device=l_returnflag_code.device)
    ls_map = torch.zeros(ls_max + 1, dtype=torch.int32, device=l_linestatus_code.device)
    
    # Fill mapping: for each unique value, assign a small index
    rf_to_idx = {v: i for i, v in enumerate(rf_categories)}
    ls_to_idx = {v: i for i, v in enumerate(ls_categories)}
    
    for v, i in rf_to_idx.items():
        rf_map[v] = i
    for v, i in ls_to_idx.items():
        ls_map[v] = i
    
    # Apply mapping to re-encode
    rf_reencoded = rf_map[l_returnflag_code]
    ls_reencoded = ls_map[l_linestatus_code]
    
    # Launch CUDA kernel
    results = _EXT.q1_launcher(
        rf_reencoded, ls_reencoded, l_quantity, l_extendedprice,
        l_discount, l_tax, l_shipdate_days, shipdate_hi_days
    )
    
    sum_qty, sum_base_price, sum_disc_price, sum_charge, sum_disc, count_order = results
    
    # Compute averages (float64)
    count_f = count_order.to(torch.float64)
    count_f_safe = torch.where(count_f > 0, count_f, torch.ones_like(count_f))
    avg_qty = sum_qty / count_f_safe
    avg_price = sum_base_price / count_f_safe
    avg_disc = sum_disc / count_f_safe
    
    # Filter out zero-count groups
    valid_mask = count_order > 0
    if not valid_mask.any():
        # No rows pass filter: return empty tensors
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
    
    # Decode group indices back to original category codes
    # group = rf_idx * MAX_LS_CODES + ls_idx
    rf_decoded = torch.zeros(NUM_GROUPS, dtype=torch.int64, device=count_order.device)
    ls_decoded = torch.zeros(NUM_GROUPS, dtype=torch.int64, device=count_order.device)
    
    for g in range(NUM_GROUPS):
        rf_idx = g // MAX_LS_CODES
        ls_idx = g % MAX_LS_CODES
        if rf_idx < len(rf_categories):
            rf_decoded[g] = rf_categories[rf_idx]
        if ls_idx < len(ls_categories):
            ls_decoded[g] = ls_categories[ls_idx]
    
    # Filter to valid groups
    rf_out = rf_decoded[valid_mask]
    ls_out = ls_decoded[valid_mask]
    sum_qty = sum_qty[valid_mask]
    sum_base_price = sum_base_price[valid_mask]
    sum_disc_price = sum_disc_price[valid_mask]
    sum_charge = sum_charge[valid_mask]
    avg_qty = avg_qty[valid_mask]
    avg_price = avg_price[valid_mask]
    avg_disc = avg_disc[valid_mask]
    count_order = count_order[valid_mask]
    
    # Sort by (rf, ls) to match reference ORDER BY
    sort_key = rf_out * 256 + ls_out
    order = torch.argsort(sort_key)
    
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
    SQL: SELECT l_returnflag, l_linestatus, sum(l_quantity) AS sum_qty, sum(l_extendedprice) AS sum_base_price,
         sum(l_extendedprice * (1 - l_discount)) AS sum_disc_price,
         sum(l_extendedprice * (1 - l_discount) * (1 + l_tax)) AS sum_charge,
         avg(l_quantity) AS avg_qty, avg(l_extendedprice) AS avg_price, avg(l_discount) AS avg_disc,
         count(*) AS count_order FROM lineitem WHERE l_shipdate <= CAST('1998-09-02' AS date)
         GROUP BY l_returnflag, l_linestatus ORDER BY l_returnflag, l_linestatus;
    
    Description: TPC-H Q1 pricing summary report aggregated by return flag and line status.
                 Uses fused CUDA kernel for filter + project + aggregate (memory-bound optimization).
                 Single kernel pass reduces HBM traffic vs multiple cuDF/PyTorch operations.
                 Block-level shared-memory reduction minimizes global atomics.
    
    Params: shipdate_hi (str): upper-bound ship date filter (format: YYYY-MM-DD).
    """
    df_lineitem = tables["lineitem"]

    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # Encode string columns l_returnflag, l_linestatus to integer codes (single-char strings).
    rf_series = df_lineitem["l_returnflag"].astype("str")
    ls_series = df_lineitem["l_linestatus"].astype("str")

    # Use categorical codes for encoding
    rf_codes = rf_series.astype("category")
    ls_codes = ls_series.astype("category")
    rf_categories = rf_codes.cat.categories.to_pandas().tolist()
    ls_categories = ls_codes.cat.categories.to_pandas().tolist()

    l_returnflag_code_t = torch.as_tensor(rf_codes.cat.codes.astype("int32").to_cupy())
    l_linestatus_code_t = torch.as_tensor(ls_codes.cat.codes.astype("int32").to_cupy())

    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    l_extendedprice_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_discount_t = torch.as_tensor(df_lineitem["l_discount"].to_cupy(), dtype=torch.float64)
    l_tax_t = torch.as_tensor(df_lineitem["l_tax"].to_cupy(), dtype=torch.float64)
    l_shipdate_days_t = torch.as_tensor(
        ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )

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

    # Decode category codes back to strings
    rf_out_host = rf_out.cpu().tolist()
    ls_out_host = ls_out.cpu().tolist()
    rf_strs = [rf_categories[i] for i in rf_out_host]
    ls_strs = [ls_categories[i] for i in ls_out_host]

    return cudf.DataFrame({
        "l_returnflag": cudf.Series(rf_strs),
        "l_linestatus": cudf.Series(ls_strs),
        "sum_qty": sum_qty,
        "sum_base_price": sum_base_price,
        "sum_disc_price": sum_disc_price,
        "sum_charge": sum_charge,
        "avg_qty": avg_qty,
        "avg_price": avg_price,
        "avg_disc": avg_disc,
        "count_order": count_order,
    })
