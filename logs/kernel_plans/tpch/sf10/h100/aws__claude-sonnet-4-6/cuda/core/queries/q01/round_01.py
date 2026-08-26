import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cstdint>

// TPC-H Q1: fused filter -> project -> group aggregate
// Groups: small fixed set (returnflag x linestatus), at most ~9 combinations
// Strategy: each thread processes one row, accumulates into shared memory per group,
//           then thread 0 does atomic adds to global accumulators.
// Uses shared memory block-level reduce per group to minimize atomics.

#define BLOCK_SIZE 1024
#define MAX_GROUPS 16  // upper bound for returnflag x linestatus combos

__global__ void q1_kernel(
    const double* __restrict__ qty_ptr,
    const double* __restrict__ price_ptr,
    const double* __restrict__ disc_ptr,
    const double* __restrict__ tax_ptr,
    const int32_t* __restrict__ shipdate_ptr,
    const int32_t* __restrict__ rf_ptr,
    const int32_t* __restrict__ ls_ptr,
    int32_t shipdate_hi,
    int32_t n_groups,
    double* __restrict__ out_sum_qty,
    double* __restrict__ out_sum_price,
    double* __restrict__ out_sum_disc_price,
    double* __restrict__ out_sum_charge,
    double* __restrict__ out_sum_disc,
    int64_t* __restrict__ out_count,
    int64_t n_elements
) {
    // Shared memory: each of 6 aggregates x MAX_GROUPS slots
    __shared__ double sh_sum_qty[MAX_GROUPS];
    __shared__ double sh_sum_price[MAX_GROUPS];
    __shared__ double sh_sum_disc_price[MAX_GROUPS];
    __shared__ double sh_sum_charge[MAX_GROUPS];
    __shared__ double sh_sum_disc[MAX_GROUPS];
    __shared__ int64_t sh_count[MAX_GROUPS];

    // Initialize shared memory
    if (threadIdx.x < MAX_GROUPS) {
        sh_sum_qty[threadIdx.x] = 0.0;
        sh_sum_price[threadIdx.x] = 0.0;
        sh_sum_disc_price[threadIdx.x] = 0.0;
        sh_sum_charge[threadIdx.x] = 0.0;
        sh_sum_disc[threadIdx.x] = 0.0;
        sh_count[threadIdx.x] = 0LL;
    }
    __syncthreads();

    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n_elements) {
        int32_t sd = shipdate_ptr[idx];
        if (sd <= shipdate_hi) {
            double qty   = qty_ptr[idx];
            double price = price_ptr[idx];
            double disc  = disc_ptr[idx];
            double tax   = tax_ptr[idx];

            double disc_price = price * (1.0 - disc);
            double charge     = disc_price * (1.0 + tax);

            int32_t rf = rf_ptr[idx];
            int32_t ls = ls_ptr[idx];
            int32_t g  = rf * 16 + ls;  // encode group; assume < MAX_GROUPS after remapping

            if (g >= 0 && g < MAX_GROUPS) {
                atomicAdd(&sh_sum_qty[g],        qty);
                atomicAdd(&sh_sum_price[g],      price);
                atomicAdd(&sh_sum_disc_price[g], disc_price);
                atomicAdd(&sh_sum_charge[g],     charge);
                atomicAdd(&sh_sum_disc[g],       disc);
                atomicAdd((unsigned long long*)&sh_count[g], 1ULL);
            }
        }
    }
    __syncthreads();

    // Thread 0 flushes shared accumulators to global memory
    if (threadIdx.x == 0) {
        for (int g = 0; g < MAX_GROUPS; g++) {
            if (sh_count[g] > 0) {
                atomicAdd(&out_sum_qty[g],        sh_sum_qty[g]);
                atomicAdd(&out_sum_price[g],      sh_sum_price[g]);
                atomicAdd(&out_sum_disc_price[g], sh_sum_disc_price[g]);
                atomicAdd(&out_sum_charge[g],     sh_sum_charge[g]);
                atomicAdd(&out_sum_disc[g],       sh_sum_disc[g]);
                atomicAdd((unsigned long long*)&out_count[g], (unsigned long long)sh_count[g]);
            }
        }
    }
}

std::vector<torch::Tensor> q1_launcher(
    torch::Tensor qty,
    torch::Tensor price,
    torch::Tensor disc,
    torch::Tensor tax,
    torch::Tensor shipdate_days,
    torch::Tensor rf_codes,
    torch::Tensor ls_codes,
    int32_t shipdate_hi,
    int32_t n_groups
) {
    TORCH_CHECK(qty.scalar_type()   == torch::kFloat64, "qty must be float64");
    TORCH_CHECK(price.scalar_type() == torch::kFloat64, "price must be float64");
    TORCH_CHECK(disc.scalar_type()  == torch::kFloat64, "disc must be float64");
    TORCH_CHECK(tax.scalar_type()   == torch::kFloat64, "tax must be float64");
    TORCH_CHECK(shipdate_days.scalar_type() == torch::kInt32, "shipdate must be int32");
    TORCH_CHECK(rf_codes.scalar_type() == torch::kInt32, "rf_codes must be int32");
    TORCH_CHECK(ls_codes.scalar_type() == torch::kInt32, "ls_codes must be int32");

    qty          = qty.contiguous().cuda();
    price        = price.contiguous().cuda();
    disc         = disc.contiguous().cuda();
    tax          = tax.contiguous().cuda();
    shipdate_days = shipdate_days.contiguous().cuda();
    rf_codes     = rf_codes.contiguous().cuda();
    ls_codes     = ls_codes.contiguous().cuda();

    int64_t n = qty.numel();

    auto opts_d = torch::TensorOptions().dtype(torch::kFloat64).device(qty.device());
    auto opts_i = torch::TensorOptions().dtype(torch::kInt64).device(qty.device());

    auto out_sum_qty        = torch::zeros({MAX_GROUPS}, opts_d);
    auto out_sum_price      = torch::zeros({MAX_GROUPS}, opts_d);
    auto out_sum_disc_price = torch::zeros({MAX_GROUPS}, opts_d);
    auto out_sum_charge     = torch::zeros({MAX_GROUPS}, opts_d);
    auto out_sum_disc       = torch::zeros({MAX_GROUPS}, opts_d);
    auto out_count          = torch::zeros({MAX_GROUPS}, opts_i);

    int64_t blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;

    q1_kernel<<<blocks, BLOCK_SIZE>>>(
        qty.data_ptr<double>(),
        price.data_ptr<double>(),
        disc.data_ptr<double>(),
        tax.data_ptr<double>(),
        shipdate_days.data_ptr<int32_t>(),
        rf_codes.data_ptr<int32_t>(),
        ls_codes.data_ptr<int32_t>(),
        shipdate_hi,
        n_groups,
        out_sum_qty.data_ptr<double>(),
        out_sum_price.data_ptr<double>(),
        out_sum_disc_price.data_ptr<double>(),
        out_sum_charge.data_ptr<double>(),
        out_sum_disc.data_ptr<double>(),
        out_count.data_ptr<int64_t>(),
        n
    );

    cudaDeviceSynchronize();

    return {out_sum_qty, out_sum_price, out_sum_disc_price, out_sum_charge, out_sum_disc, out_count};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q1_launcher", &q1_launcher, "TPC-H Q1 fused filter+agg (CUDA)");
}
'''


def _load_cuda():
    """Compile the CUDA extension once at import time."""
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
    """
    Fused CUDA kernel: filter (shipdate <= hi) -> project (disc_price, charge)
    -> group aggregate by (returnflag_code, linestatus_code).

    Hot path runs entirely on GPU in one kernel launch:
      - Memory-bound scan over ~60M rows fused with predicate, projection, scatter-add
      - Per-block shared-memory accumulators (MAX_GROUPS=16 slots) reduce global atomic pressure
      - One atomicAdd per block per group (not per thread)

    Returns 10 tensors matching the reference output layout (sorted by rf, ls codes).
    """
    # Remap rf/ls codes to dense 0-based if needed, build combined group key rf*16+ls
    # The CUDA kernel uses rf_code * 16 + ls_code as the group index (must be < 16)
    # Codes from cudf categorical are already 0-based and small (few distinct values)

    rf_i32 = l_returnflag_code.to(torch.int32).contiguous()
    ls_i32 = l_linestatus_code.to(torch.int32).contiguous()

    # Determine number of groups
    group_key = rf_i32.to(torch.int64) * 16 + ls_i32.to(torch.int64)
    unique_keys = torch.unique(group_key)
    n_groups = int(unique_keys.shape[0])

    results = _EXT.q1_launcher(
        l_quantity,
        l_extendedprice,
        l_discount,
        l_tax,
        l_shipdate_days,
        rf_i32,
        ls_i32,
        int(shipdate_hi_days),
        n_groups,
    )

    out_sum_qty        = results[0]  # shape [MAX_GROUPS=16]
    out_sum_price      = results[1]
    out_sum_disc_price = results[2]
    out_sum_charge     = results[3]
    out_sum_disc       = results[4]
    out_count          = results[5]

    # Keep only groups with count > 0
    active_mask = out_count > 0
    active_indices = torch.where(active_mask)[0]  # shape [n_active]

    # Recover rf and ls from the slot index (slot = rf*16 + ls)
    rf_out_raw = (active_indices // 16).to(torch.int64)
    ls_out_raw = (active_indices % 16).to(torch.int64)

    # Sort by (rf, ls) — already encoded so sort by active_indices is correct
    order = torch.argsort(active_indices)

    rf_out   = rf_out_raw[order]
    ls_out   = ls_out_raw[order]
    sum_qty        = out_sum_qty[active_indices][order]
    sum_base_price = out_sum_price[active_indices][order]
    sum_disc_price = out_sum_disc_price[active_indices][order]
    sum_charge     = out_sum_charge[active_indices][order]
    sum_disc       = out_sum_disc[active_indices][order]
    count_order    = out_count[active_indices][order]

    count_f    = count_order.to(torch.float64)
    avg_qty    = sum_qty / count_f
    avg_price  = sum_base_price / count_f
    avg_disc   = sum_disc / count_f

    return (
        rf_out,
        ls_out,
        sum_qty,
        sum_base_price,
        sum_disc_price,
        sum_charge,
        avg_qty,
        avg_price,
        avg_disc,
        count_order,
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
