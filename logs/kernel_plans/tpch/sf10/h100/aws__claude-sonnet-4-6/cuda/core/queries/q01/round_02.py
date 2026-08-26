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
// Groups encoded as rf_code * 256 + ls_code (matching reference encoding)
// MAX_GROUPS = 256*4 but we use a flat array indexed by the encoded key (capped at 1024)
// Strategy: each thread processes one row, uses atomicAdd into shared memory
// per group slot, then thread 0 flushes to global accumulators.

#define BLOCK_SIZE 512
#define MAX_GROUPS 64  // rf codes <= 8, ls codes <= 8, so rf*8+ls < 64 with remapped dense keys

__global__ void q1_kernel(
    const double* __restrict__ qty_ptr,
    const double* __restrict__ price_ptr,
    const double* __restrict__ disc_ptr,
    const double* __restrict__ tax_ptr,
    const int32_t* __restrict__ shipdate_ptr,
    const int32_t* __restrict__ rf_ptr,
    const int32_t* __restrict__ ls_ptr,
    const int32_t* __restrict__ group_key_ptr,   // rf*256+ls pre-computed (reference encoding)
    int32_t shipdate_hi,
    double* __restrict__ out_sum_qty,
    double* __restrict__ out_sum_price,
    double* __restrict__ out_sum_disc_price,
    double* __restrict__ out_sum_charge,
    double* __restrict__ out_sum_disc,
    int64_t* __restrict__ out_count,
    int64_t n_elements
) {
    __shared__ double sh_sum_qty[MAX_GROUPS];
    __shared__ double sh_sum_price[MAX_GROUPS];
    __shared__ double sh_sum_disc_price[MAX_GROUPS];
    __shared__ double sh_sum_charge[MAX_GROUPS];
    __shared__ double sh_sum_disc[MAX_GROUPS];
    __shared__ int64_t sh_count[MAX_GROUPS];

    // Initialize shared memory (all threads participate)
    for (int i = threadIdx.x; i < MAX_GROUPS; i += blockDim.x) {
        sh_sum_qty[i]        = 0.0;
        sh_sum_price[i]      = 0.0;
        sh_sum_disc_price[i] = 0.0;
        sh_sum_charge[i]     = 0.0;
        sh_sum_disc[i]       = 0.0;
        sh_count[i]          = 0LL;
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

            // group_key is dense index [0, MAX_GROUPS)
            int32_t g = group_key_ptr[idx];

            atomicAdd(&sh_sum_qty[g],        qty);
            atomicAdd(&sh_sum_price[g],      price);
            atomicAdd(&sh_sum_disc_price[g], disc_price);
            atomicAdd(&sh_sum_charge[g],     charge);
            atomicAdd(&sh_sum_disc[g],       disc);
            atomicAdd((unsigned long long*)&sh_count[g], 1ULL);
        }
    }
    __syncthreads();

    // All threads flush shared -> global (distribute work)
    for (int g = threadIdx.x; g < MAX_GROUPS; g += blockDim.x) {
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

std::vector<torch::Tensor> q1_launcher(
    torch::Tensor qty,
    torch::Tensor price,
    torch::Tensor disc,
    torch::Tensor tax,
    torch::Tensor shipdate_days,
    torch::Tensor group_key,      // dense group index [0, MAX_GROUPS), int32
    int32_t shipdate_hi
) {
    TORCH_CHECK(qty.scalar_type()   == torch::kFloat64, "qty must be float64");
    TORCH_CHECK(price.scalar_type() == torch::kFloat64, "price must be float64");
    TORCH_CHECK(disc.scalar_type()  == torch::kFloat64, "disc must be float64");
    TORCH_CHECK(tax.scalar_type()   == torch::kFloat64, "tax must be float64");
    TORCH_CHECK(shipdate_days.scalar_type() == torch::kInt32, "shipdate must be int32");
    TORCH_CHECK(group_key.scalar_type() == torch::kInt32, "group_key must be int32");

    qty           = qty.contiguous().cuda();
    price         = price.contiguous().cuda();
    disc          = disc.contiguous().cuda();
    tax           = tax.contiguous().cuda();
    shipdate_days = shipdate_days.contiguous().cuda();
    group_key     = group_key.contiguous().cuda();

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

    // Pass null for rf/ls (unused in kernel directly)
    q1_kernel<<<blocks, BLOCK_SIZE>>>(
        qty.data_ptr<double>(),
        price.data_ptr<double>(),
        disc.data_ptr<double>(),
        tax.data_ptr<double>(),
        shipdate_days.data_ptr<int32_t>(),
        nullptr,  // rf not used directly
        nullptr,  // ls not used directly
        group_key.data_ptr<int32_t>(),
        shipdate_hi,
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

    Hot path: one CUDA kernel launch over ~60M rows.
    - Coalesced memory reads
    - Per-block shared-memory accumulators reduce global atomic pressure
    - Dense group index computed on host from categorical codes

    Returns 10 tensors matching the reference output layout, sorted by (rf, ls).
    """
    rf_i32 = l_returnflag_code.to(torch.int32)
    ls_i32 = l_linestatus_code.to(torch.int32)

    # Build dense group mapping: enumerate unique (rf, ls) pairs
    # Reference uses rf*256+ls as group_key for uniqueness
    combined = rf_i32.to(torch.int64) * 256 + ls_i32.to(torch.int64)
    unique_combined, inverse = torch.unique(combined, return_inverse=True)
    # inverse is the dense group index [0, n_unique_groups)
    n_unique = int(unique_combined.shape[0])

    # Ensure dense index fits in MAX_GROUPS (should be <= 9 for TPC-H Q1)
    assert n_unique <= 64, f"Too many groups: {n_unique}"

    # dense group key as int32
    group_key = inverse.to(torch.int32).contiguous()

    results = _EXT.q1_launcher(
        l_quantity,
        l_extendedprice,
        l_discount,
        l_tax,
        l_shipdate_days,
        group_key,
        int(shipdate_hi_days),
    )

    out_sum_qty        = results[0]  # shape [MAX_GROUPS=64]
    out_sum_price      = results[1]
    out_sum_disc_price = results[2]
    out_sum_charge     = results[3]
    out_sum_disc       = results[4]
    out_count          = results[5]

    # Slice to [n_unique] (dense groups 0..n_unique-1)
    out_sum_qty        = out_sum_qty[:n_unique]
    out_sum_price      = out_sum_price[:n_unique]
    out_sum_disc_price = out_sum_disc_price[:n_unique]
    out_sum_charge     = out_sum_charge[:n_unique]
    out_sum_disc       = out_sum_disc[:n_unique]
    out_count          = out_count[:n_unique]

    # Recover rf and ls from unique_combined (rf*256+ls)
    rf_out_raw = (unique_combined // 256).to(torch.int64)
    ls_out_raw = (unique_combined % 256).to(torch.int64)

    # Sort by (rf, ls) — unique_combined already encodes the sort order
    order = torch.argsort(unique_combined)

    rf_out   = rf_out_raw[order]
    ls_out   = ls_out_raw[order]
    sum_qty        = out_sum_qty[order]
    sum_base_price = out_sum_price[order]
    sum_disc_price = out_sum_disc_price[order]
    sum_charge     = out_sum_charge[order]
    sum_disc       = out_sum_disc[order]
    count_order    = out_count[order]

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
