import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cstdint>

#define BLOCK_SIZE 1024

// Kernel that computes filter + all aggregates in one pass, returning sorted group results
__global__ void q1_kernel(
    const int32_t* __restrict__ rf_ptr,
    const int32_t* __restrict__ ls_ptr,
    const double* __restrict__ qty_ptr,
    const double* __restrict__ price_ptr,
    const double* __restrict__ disc_ptr,
    const double* __restrict__ tax_ptr,
    const int32_t* __restrict__ shipdate_ptr,
    int32_t shipdate_hi,
    int64_t* __restrict__ out_group_keys,
    double* __restrict__ out_sum_qty,
    double* __restrict__ out_sum_price,
    double* __restrict__ out_sum_disc_price,
    double* __restrict__ out_sum_charge,
    double* __restrict__ out_sum_disc,
    int64_t* __restrict__ out_count,
    int32_t* __restrict__ out_n_groups,
    int64_t n_elements
) {
    // Shared memory for block-level reduction per group
    // We use fixed-size arrays for the 6 possible (rf, ls) pairs (2 flags × 3 statuses)
    __shared__ double block_sum_qty[6];
    __shared__ double block_sum_price[6];
    __shared__ double block_sum_disc_price[6];
    __shared__ double block_sum_charge[6];
    __shared__ double block_sum_disc[6];
    __shared__ int64_t block_count[6];
    __shared__ int32_t block_groups[6];
    
    // Initialize shared memory
    if (threadIdx.x < 6) {
        block_sum_qty[threadIdx.x] = 0.0;
        block_sum_price[threadIdx.x] = 0.0;
        block_sum_disc_price[threadIdx.x] = 0.0;
        block_sum_charge[threadIdx.x] = 0.0;
        block_sum_disc[threadIdx.x] = 0.0;
        block_count[threadIdx.x] = 0;
        block_groups[threadIdx.x] = -1;
    }
    __syncthreads();
    
    int64_t idx = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    
    if (idx < n_elements) {
        int32_t sd = shipdate_ptr[idx];
        if (sd <= shipdate_hi) {
            int32_t rfc = rf_ptr[idx];
            int32_t lsc = ls_ptr[idx];
            double lq = qty_ptr[idx];
            double lp = price_ptr[idx];
            double ld = disc_ptr[idx];
            double lt = tax_ptr[idx];
            
            double dp = lp * (1.0 - ld);
            double ch = dp * (1.0 + lt);
            
            // Map (rf, ls) to group index 0-5
            int32_t g = rfc * 3 + lsc; // rf in {0,1}, ls in {0,1,2}
            
            // Atomic accumulate into shared memory for this block
            atomicAdd(&block_sum_qty[g], lq);
            atomicAdd(&block_sum_price[g], lp);
            atomicAdd(&block_sum_disc_price[g], dp);
            atomicAdd(&block_sum_charge[g], ch);
            atomicAdd(&block_sum_disc[g], ld);
            atomicAdd((unsigned long long*)&block_count[g], (unsigned long long)1);
            atomicMin(&block_groups[g], (int32_t)(rfc * 256 + lsc));
        }
    }
    __syncthreads();
    
    // Thread 0 writes block results to global memory
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        for (int i = 0; i < 6; i++) {
            if (block_groups[i] >= 0) {
                // Store group key and aggregates
                out_group_keys[i] = block_groups[i];
                out_sum_qty[i] = block_sum_qty[i];
                out_sum_price[i] = block_sum_price[i];
                out_sum_disc_price[i] = block_sum_disc_price[i];
                out_sum_charge[i] = block_sum_charge[i];
                out_sum_disc[i] = block_sum_disc[i];
                out_count[i] = block_count[i];
            }
        }
        *out_n_groups = 6;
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
    TORCH_CHECK(rf_codes.scalar_type() == torch::kInt32);
    TORCH_CHECK(ls_codes.scalar_type() == torch::kInt32);
    TORCH_CHECK(qty.scalar_type() == torch::kFloat64);
    TORCH_CHECK(price.scalar_type() == torch::kFloat64);
    TORCH_CHECK(disc.scalar_type() == torch::kFloat64);
    TORCH_CHECK(tax.scalar_type() == torch::kFloat64);
    TORCH_CHECK(shipdate_days.scalar_type() == torch::kInt32);

    rf_codes = rf_codes.contiguous().cuda();
    ls_codes = ls_codes.contiguous().cuda();
    qty = qty.contiguous().cuda();
    price = price.contiguous().cuda();
    disc = disc.contiguous().cuda();
    tax = tax.contiguous().cuda();
    shipdate_days = shipdate_days.contiguous().cuda();

    int64_t n = qty.numel();
    auto opts = torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCUDA);
    auto iopts = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);
    auto i32opts = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);

    auto out_group_keys = torch::zeros({6}, iopts);
    auto out_sum_qty = torch::zeros({6}, opts);
    auto out_sum_price = torch::zeros({6}, opts);
    auto out_sum_disc_price = torch::zeros({6}, opts);
    auto out_sum_charge = torch::zeros({6}, opts);
    auto out_sum_disc = torch::zeros({6}, opts);
    auto out_count = torch::zeros({6}, iopts);
    auto out_n_groups = torch::zeros({1}, i32opts);

    int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    q1_kernel<<<blocks, BLOCK_SIZE>>>(
        rf_codes.data_ptr<int32_t>(),
        ls_codes.data_ptr<int32_t>(),
        qty.data_ptr<double>(),
        price.data_ptr<double>(),
        disc.data_ptr<double>(),
        tax.data_ptr<double>(),
        shipdate_days.data_ptr<int32_t>(),
        shipdate_hi,
        out_group_keys.data_ptr<int64_t>(),
        out_sum_qty.data_ptr<double>(),
        out_sum_price.data_ptr<double>(),
        out_sum_disc_price.data_ptr<double>(),
        out_sum_charge.data_ptr<double>(),
        out_sum_disc.data_ptr<double>(),
        out_count.data_ptr<int64_t>(),
        out_n_groups.data_ptr<int32_t>(),
        n
    );

    return {out_group_keys, out_sum_qty, out_sum_price, out_sum_disc_price, out_sum_charge, out_sum_disc, out_count, out_n_groups};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q1_launcher", &q1_launcher, "TPC-H Q1 fused filter+groupby+aggregate (CUDA)");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q1_cuda_")
    cu_path = os.path.join(tmpdir, "_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q1_cuda_ext_v5",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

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
    # Launch fused CUDA kernel
    results = _EXT.q1_launcher(
        l_returnflag_code.int(),
        l_linestatus_code.int(),
        l_quantity,
        l_extendedprice,
        l_discount,
        l_tax,
        l_shipdate_days,
        shipdate_hi_days,
    )
    
    group_keys = results[0].cpu()
    sum_qty_all = results[1].cpu()
    sum_base_price_all = results[2].cpu()
    sum_disc_price_all = results[3].cpu()
    sum_charge_all = results[4].cpu()
    sum_disc_all = results[5].cpu()
    count_order_all = results[6].cpu()
    
    # Filter out empty groups (-1)
    valid_mask = group_keys >= 0
    valid_keys = group_keys[valid_mask]
    valid_sum_qty = sum_qty_all[valid_mask]
    valid_sum_price = sum_base_price_all[valid_mask]
    valid_sum_disc_price = sum_disc_price_all[valid_mask]
    valid_sum_charge = sum_charge_all[valid_mask]
    valid_sum_disc = sum_disc_all[valid_mask]
    valid_count = count_order_all[valid_mask]
    
    # Decode group keys
    rf_out = (valid_keys // 256).to(torch.int64)
    ls_out = (valid_keys % 256).to(torch.int64)
    
    # Sort by group key
    order = torch.argsort(valid_keys)
    
    # Compute averages
    count_f = valid_count.to(torch.float64)
    avg_qty = valid_sum_qty / count_f
    avg_price = valid_sum_price / count_f
    avg_disc = valid_sum_disc / count_f
    
    return (
        rf_out[order],
        ls_out[order],
        valid_sum_qty[order],
        valid_sum_price[order],
        valid_sum_disc_price[order],
        valid_sum_charge[order],
        avg_qty[order],
        avg_price[order],
        avg_disc[order],
        valid_count[order],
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
    Params: shipdate_hi (str): upper-bound ship date filter.
    """
    df_lineitem = tables["lineitem"]

    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    rf_series = df_lineitem["l_returnflag"].astype("str")
    ls_series = df_lineitem["l_linestatus"].astype("str")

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
