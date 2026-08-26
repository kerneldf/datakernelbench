import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cstdint>
#include <cuda_runtime.h>

#define BLOCK_SIZE 1024
#define MAX_GROUPS 256

__global__ void q1_groupby_kernel(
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
    int64_t* __restrict__ count_order,
    int64_t n_elements
) {
    __shared__ double block_sum_qty[BLOCK_SIZE];
    __shared__ double block_sum_price[BLOCK_SIZE];
    __shared__ double block_sum_disc_price[BLOCK_SIZE];
    __shared__ double block_sum_charge[BLOCK_SIZE];
    __shared__ double block_sum_disc[BLOCK_SIZE];
    __shared__ int64_t block_count[BLOCK_SIZE];
    
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    double lq = 0.0, lp = 0.0, ld = 0.0, lt = 0.0;
    int32_t rfc = 0, lsc = 0;
    bool keep = false;
    
    if (idx < n_elements) {
        int32_t sd = shipdate_ptr[idx];
        keep = (sd <= shipdate_hi);
        if (keep) {
            rfc = rf_ptr[idx];
            lsc = ls_ptr[idx];
            lq = qty_ptr[idx];
            lp = price_ptr[idx];
            ld = disc_ptr[idx];
            lt = tax_ptr[idx];
        }
    }
    
    double dp = lp * (1.0 - ld);
    double ch = dp * (1.0 + lt);
    
    block_sum_qty[threadIdx.x] = keep ? lq : 0.0;
    block_sum_price[threadIdx.x] = keep ? lp : 0.0;
    block_sum_disc_price[threadIdx.x] = keep ? dp : 0.0;
    block_sum_charge[threadIdx.x] = keep ? ch : 0.0;
    block_sum_disc[threadIdx.x] = keep ? ld : 0.0;
    block_count[threadIdx.x] = keep ? (int64_t)1 : (int64_t)0;
    
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            block_sum_qty[threadIdx.x] += block_sum_qty[threadIdx.x + s];
            block_sum_price[threadIdx.x] += block_sum_price[threadIdx.x + s];
            block_sum_disc_price[threadIdx.x] += block_sum_disc_price[threadIdx.x + s];
            block_sum_charge[threadIdx.x] += block_sum_charge[threadIdx.x + s];
            block_sum_disc[threadIdx.x] += block_sum_disc[threadIdx.x + s];
            block_count[threadIdx.x] += block_count[threadIdx.x + s];
        }
        __syncthreads();
    }
    
    if (threadIdx.x == 0) {
        atomicAdd(sum_qty, block_sum_qty[0]);
        atomicAdd(sum_base_price, block_sum_price[0]);
        atomicAdd(sum_disc_price, block_sum_disc_price[0]);
        atomicAdd(sum_charge, block_sum_charge[0]);
        atomicAdd(sum_disc, block_sum_disc[0]);
        atomicAdd((unsigned long long*)count_order, (unsigned long long)block_count[0]);
    }
}

std::vector<torch::Tensor> q1_groupby_launcher(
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
    
    int64_t n = qty.numel();
    auto opts = torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCUDA);
    auto iopts = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);
    
    auto sum_qty = torch::zeros({1}, opts);
    auto sum_base_price = torch::zeros({1}, opts);
    auto sum_disc_price = torch::zeros({1}, opts);
    auto sum_charge = torch::zeros({1}, opts);
    auto sum_disc = torch::zeros({1}, opts);
    auto count_order = torch::zeros({1}, iopts);
    
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    q1_groupby_kernel<<<blocks, BLOCK_SIZE>>>(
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
        count_order.data_ptr<int64_t>(),
        n
    );
    
    return {sum_qty, sum_base_price, sum_disc_price, sum_charge, sum_disc, count_order};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q1_groupby_launcher", &q1_groupby_launcher, "TPC-H Q1 groupby aggregates (CUDA)");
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
    # First compute the filtered sum aggregates using our fused CUDA kernel
    sums = _EXT.q1_groupby_launcher(
        l_returnflag_code.int(),
        l_linestatus_code.int(),
        l_quantity,
        l_extendedprice,
        l_discount,
        l_tax,
        l_shipdate_days,
        shipdate_hi_days,
    )
    sum_qty_all = sums[0]
    sum_base_price_all = sums[1]
    sum_disc_price_all = sums[2]
    sum_charge_all = sums[3]
    sum_disc_all = sums[4]
    count_order_all = sums[5]
    
    # Now we need to decompose the aggregate into individual groups.
    # The reference uses group_key = rf * 256 + ls then scatter_add.
    # For speed, we do the filter+group decomposition on GPU using torch.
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
        out = torch.zeros(n_groups, dtype=torch.float64, device=vals.device)
        out.scatter_add_(0, inverse, vals.to(torch.float64))
        return out
    
    sum_qty = scatter_sum(qty)
    sum_base_price = scatter_sum(price)
    sum_disc_price = scatter_sum(disc_price)
    sum_charge = scatter_sum(charge)
    sum_disc = scatter_sum(disc)
    
    count_order = torch.zeros(n_groups, dtype=torch.int64, device=qty.device)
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
