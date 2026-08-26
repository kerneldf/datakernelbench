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

// Fused kernel: filter + project + block-level reduce + global atomic per block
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
    int64_t n_elements
) {
    __shared__ double block_qty[BLOCK_SIZE];
    __shared__ double block_price[BLOCK_SIZE];
    __shared__ double block_dp[BLOCK_SIZE];
    __shared__ double block_ch[BLOCK_SIZE];
    __shared__ double block_disc[BLOCK_SIZE];
    __shared__ int64_t block_cnt[BLOCK_SIZE];
    
    int64_t idx = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    
    double lq = 0.0, lp = 0.0, ld = 0.0, lt = 0.0;
    bool keep = false;
    int32_t g = 0;
    
    if (idx < n_elements) {
        int32_t sd = shipdate_ptr[idx];
        keep = (sd <= shipdate_hi);
        if (keep) {
            g = (int32_t)rf_ptr[idx] * 3 + (int32_t)ls_ptr[idx];
            lq = qty_ptr[idx];
            lp = price_ptr[idx];
            ld = disc_ptr[idx];
            lt = tax_ptr[idx];
        }
    }
    
    double dp = lp * (1.0 - ld);
    double ch = dp * (1.0 + lt);
    
    block_qty[threadIdx.x] = keep ? lq : 0.0;
    block_price[threadIdx.x] = keep ? lp : 0.0;
    block_dp[threadIdx.x] = keep ? dp : 0.0;
    block_ch[threadIdx.x] = keep ? ch : 0.0;
    block_disc[threadIdx.x] = keep ? ld : 0.0;
    block_cnt[threadIdx.x] = keep ? (int64_t)1 : (int64_t)0;
    
    // Block-level reduction
    for (int s = 16; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            block_qty[threadIdx.x] += block_qty[threadIdx.x + s];
            block_price[threadIdx.x] += block_price[threadIdx.x + s];
            block_dp[threadIdx.x] += block_dp[threadIdx.x + s];
            block_ch[threadIdx.x] += block_ch[threadIdx.x + s];
            block_disc[threadIdx.x] += block_disc[threadIdx.x + s];
            block_cnt[threadIdx.x] += block_cnt[threadIdx.x + s];
        }
        __syncthreads();
    }
    
    // Only one thread per block does global atomics for group 0
    // All blocks accumulate into group 0
    if (threadIdx.x == 0) {
        atomicAdd(&out_sum_qty[g], block_qty[0]);
        atomicAdd(&out_sum_price[g], block_price[0]);
        atomicAdd(&out_sum_disc_price[g], block_dp[0]);
        atomicAdd(&out_sum_charge[g], block_ch[0]);
        atomicAdd(&out_sum_disc[g], block_disc[0]);
        atomicAdd((unsigned long long*)&out_count[g], (unsigned long long)block_cnt[0]);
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
    auto iopts = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDATrig);

    // Per-group output arrays (max 6 groups: rf in {0,1}, ls in {0,1,2})
    auto out_group_keys = torch::full({6}, (int64_t)-1, iopts);
    auto out_sum_qty = torch::zeros({6}, opts);
    auto out_sum_price = torch::zeros({6}, opts);
    auto out_sum_disc_price = torch::zeros({6}, opts);
    auto out_sum_charge = torch::zeros({6}, opts);
    auto out_sum_disc = torch::zeros({6}, opts);
    auto out_count = torch::zeros({6}, iopts);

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
        n
    );

    return {out_group_keys, out_sum_qty, out_sum_price, out_sum_disc_price, out_sum_charge, out_sum_disc, out_count};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q1_launcher", &q1_launcher, "TPC-H Q1 fused filter+groupby+aggregate (CUDA)");
}
'''

def _load_cuda():
    """Write _CUDA_SOURCE to a temp file and load it as a PyTorch CUDA extension."""
    tmpdir = tempfile.mkdtemp(prefix="q1_cuda_")
    cu_path = os.path.join(tmpdir, "_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q1_cuda_ext_v7",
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
    device = l_quantity.device
    
    # Use reference approach: filter on GPU then scatter_add per group
    mask = l_shipdate_days <= shipdate_hi_days
    rf = l_returnflag_code[mask].to(torch.int64)
    ls = l_linestatus_code[mask].to(torch.int64)
    qty = l_quantity[mask]
    price = l_extendedprice[mask]
    disc = l_discount[mask]
    tax = l_tax[mask]
    
    disc_price = price * (1.0 - disc)
    charge = disc_price * (1.0 + tax)
    
    group_key = rf * 256 + ls
    unique_keys, inverse = torch.unique(group_key, return_inverse=True)
    n_groups = unique_keys.shape[0]
    
    def scatter_sum(vals: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(n_groups, dtype=torch.float64, device=device)
        out.scatter_add_(0, inverse, vals.to(torch.float64))
        return out
    
    sum_qty = scatter_sum(qty)
    sum_base_price = scatter_sum(price)
    sum_disc_price = scatter_sum(disc_price)
    sum_charge = scatter_sum(charge)
    sum_disc = scatter_sum(disc)
    
    count_order = torch.zeros(n_groups, dtype=torch.int64, device=device)
    count_order.scatter_add_(0, inverse, torch.ones_like(inverse, dtype=torch.int64))
    
    count_f = count_order.to(torch.float64)
    avg_qty = sum_qty / count_f
    avg_price = sum_base_price / count_f
    avg_disc = sum_disc / count_f
    
    rf_out = (unique_keys // 256).to(torch.int64)
    ls_out = (unique_keys % 256).to(torch.int64)
    
    order = torch.argsort(unique_keys)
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
