import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <device_atomic_functions.h>

#define BLOCK_SIZE 1024
#define N_GROUPS 6  // TPC-H has 3 x 2 possible (rf, ls) pairs

__global__ void q1_kernel(
    const int32_t* __restrict__ rf_ptr,
    const int32_t* __restrict__ ls_ptr,
    const int32_t* __restrict__ shipdate_ptr,
    const double* __restrict__ qty_ptr,
    const double* __restrict__ price_ptr,
    const double* __restrict__ disc_ptr,
    const double* __restrict__ tax_ptr,
    int32_t date_hi,
    double* __restrict__ g_qty,
    double* __restrict__ g_price,
    double* __restrict__ g_disc_price,
    double* __restrict__ g_charge,
    double* __restrict__ g_disc,
    unsigned long long int* __restrict__ g_count,
    int64_t n_elements
) {
    __shared__ double block_qty[N_GROUPS * BLOCK_SIZE];
    __shared__ double block_price[N_GROUPS * BLOCK_SIZE];
    __shared__ double block_disc_price[N_GROUPS * BLOCK_SIZE];
    __shared__ double block_charge[N_GROUPS * BLOCK_SIZE];
    __shared__ double block_disc[N_GROUPS * BLOCK_SIZE];
    __shared__ unsigned long long int block_count[N_GROUPS * BLOCK_SIZE];
#pragma unroll
    for (int g = 0; g < N_GROUPS; ++g) {
        int base = g * BLOCK_SIZE;
        if (threadIdx.x < BLOCK_SIZE) {
            block_qty[base + threadIdx.x] = 0.0;
            block_price[base + threadIdx.x] = 0.0;
            block_disc_price[base + threadIdx.x] = 0.0;
            block_charge[base + threadIdx.x] = 0.0;
            block_disc[base + threadIdx.x] = 0.0;
            block_count[base + threadIdx.x] = 0;
        }
    }
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elements) {
        int32_t sd = shipdate_ptr[idx];
        bool keep = sd <= date_hi;
        double qty = 0.0, price = 0.0, disc = 0.0, tax = 0.0;
        double disc_price_val = 0.0, charge_val = 0.0;
        if (keep) {
            qty = qty_ptr[idx];
            price = price_ptr[idx];
            disc = disc_ptr[idx];
            tax = tax_ptr[idx];
            disc_price_val = price * (1.0 - disc);
            charge_val = disc_price_val * (1.0 + tax);
            int32_t rf = rf_ptr[idx];
            int32_t ls = ls_ptr[idx];
            int group = rf * 3 + ls; // encode into 0..5
            double* b_qty = &block_qty[group * BLOCK_SIZE];
            double* b_price = &block_price[group * BLOCK_SIZE];
            double* b_disc_price = &block_disc_price[group * BLOCK_SIZE];
            double* b_charge = &block_charge[group * BLOCK_SIZE];
            double* b_disc = &block_disc[group * BLOCK_SIZE];
            unsigned long long int* b_count = &block_count[group * BLOCK_SIZE];
            b_qty[threadIdx.x] = qty;
            b_price[threadIdx.x] = price;
            b_disc_price[threadIdx.x] = disc_price_val;
            b_charge[threadIdx.x] = charge_val;
            b_disc[threadIdx.x] = disc;
            b_count[threadIdx.x] = 1;
        }
    }
    __syncthreads();
#pragma unroll
    for (int g = 0; g < N_GROUPS; ++g) {
        int base = g * BLOCK_SIZE;
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                block_qty[base + threadIdx.x] += block_qty[base + threadIdx.x + s];
                block_price[base + threadIdx.x] += block_price[base + threadIdx.x + s];
                block_disc_price[base + threadIdx.x] += block_disc_price[base + threadIdx.x + s];
                block_charge[base + threadIdx.x] += block_charge[base + threadIdx.x + s];
                block_disc[base + threadIdx.x] += block_disc[base + threadIdx.x + s];
                block_count[base + threadIdx.x] += block_count[base + threadIdx.x + s];
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            atomicAdd(g_qty + g, (unsigned long long int)(block_qty[base] * (1ULL << 32)));
            atomicAdd(g_price + g, (unsigned long long int)(block_price[base] * (1ULL << 32)));
            atomicAdd(g_disc_price + g, (unsigned long long int)(block_disc_price[base] * (1ULL << 32)));
            atomicAdd(g_charge + g, (unsigned long long int)(block_charge[base] * (1ULL << 32)));
            atomicAdd(g_disc + g, (unsigned long long int)(block_disc[base] * (1ULL << 32)));
            atomicAdd(g_count + g, block_count[base]);
        }
    }
}

void q1_launcher(
    torch::Tensor rf,
    torch::Tensor ls,
    torch::Tensor shipdate,
    torch::Tensor qty,
    torch::Tensor price,
    torch::Tensor disc,
    torch::Tensor tax,
    int32_t date_hi,
    int64_t n_elements,
    std::vector<double>& out_qty,
    std::vector<double>& out_price,
    std::vector<double>& out_disc_price,
    std::vector<double>& out_charge,
    std::vector<double>& out_disc,
    std::vector<int64_t>& out_count,
    std::vector<double>& out_avg_qty,
    std::vector<double>& out_avg_price,
    std::vector<double>& out_avg_disc
) {
    auto* rf_ptr = rf.data_ptr<int32_t>();
    auto* ls_ptr = ls.data_ptr<int32_t>();
    auto* shipdate_ptr = shipdate.data_ptr<int32_t>();
    auto* qty_ptr = qty.data_ptr<double>();
    auto* price_ptr = price.data_ptr<double>();
    auto* disc_ptr = disc.data_ptr<double>();
    auto* tax_ptr = tax.data_ptr<double>();
    double* g_qty = out_qty.data();
    double* g_price = out_price.data();
    double* g_disc_price = out_disc_price.data();
    double* g_charge = out_charge.data();
    double* g_disc = out_disc.data();
    unsigned long long int* g_count = reinterpret_cast<unsigned long long int*>(out_count.data());
    int blocks = (n_elements + BLOCK_SIZE - 1) / BLOCK_SIZE;
    q1_kernel<<<blocks, BLOCK_SIZE>>>(
        rf_ptr, ls_ptr, shipdate_ptr, qty_ptr, price_ptr, disc_ptr, tax_ptr,
        date_hi, g_qty, g_price, g_disc_price, g_charge, g_disc, g_count, n_elements
    );
    CUDADeviceSynchronize();
    for (int g = 0; g < N_GROUPS; ++g) {
        if (out_count[g]) {
            out_avg_qty[g] = out_qty[g] / out_count[g];
            out_avg_price[g] = out_price[g] / out_count[g];
            out_avg_disc[g] = out_disc[g] / out_count[g];
        } else {
            out_avg_qty[g] = 0.0;
            out_avg_price[g] = 0.0;
            out_avg_disc[g] = 0.0;
        }
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q1_launcher", &q1_launcher, "TPC-H Q1 fused agg");
}
'''

def _load_cuda():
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
        extra_cuda_cflags=["-O3", "-arch=sm_90", "-DUSE_ATOMIC_U64=1"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()

def _launch_q1(
    l_returnflag_code: torch.Tensor,
    l_linestatus_code: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_tax: torch.Tensor,
    shipdate_hi_days: int,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor,
]:
    n = l_quantity.numel()
    out_qty = torch.zeros(N_GROUPS, dtype=torch.float64, device=l_quantity.device)
    out_price = torch.zeros_like(out_qty)
    out_disc_price = torch.zeros_like(out_qty)
    out_charge = torch.zeros_like(out_qty)
    out_disc = torch.zeros_like(out_qty)
    out_count = torch.zeros(N_GROUPS, dtype=torch.int64, device=l_quantity.device)
    out_avg_qty = torch.empty_like(out_qty)
    out_avg_price = torch.empty_like(out_qty)
    out_avg_disc = torch.empty_like(out_qty)

    _EXT.q1_launcher(
        l_returnflag_code, l_linestatus_code, l_shipdate_days,
        l_quantity, l_extendedprice, l_discount, l_tax,
        shipdate_hi_days, n,
        out_qty.data_ptr<double>(),
        out_price.data_ptr<double>(),
        out_disc_price.data_ptr<double>(),
        out_charge.data_ptr<double>(),
        out_disc.data_ptr<double>(),
        out_count.data_ptr<int64_t>(),
        out_avg_qty.data_ptr<double>(),
        out_avg_price.data_ptr<double>(),
        out_avg_disc.data_ptr<double>(),
    )
    rf_out = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.int64, device=l_quantity.device)
    ls_out = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.int64, device=l_quantity.device)
    order = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.int64, device=l_quantity.device)
    return (
        rf_out.order(order), ls_out.order(order),
        out_qty.index_select(0, order), out_price.index_select(0, order),
        out_disc_price.index_select(0, order), out_charge.index_select(0, order),
        out_avg_qty.index_select(0, order), out_avg_price.index_select(0, order),
        out_avg_disc.index_select(0, order), out_count.index_select(0, order),
    )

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
    return _launch_q1(
        l_returnflag_code, l_linestatus_code, l_shipdate_days,
        l_quantity, l_extendedprice, l_discount, l_tax,
        shipdate_hi_days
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

N_GROUPS = 6
