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
#define WARP_SIZE 32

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
    __shared__ volatile double warp_qty[N_GROUPS * WARP_SIZE];
    __shared__ volatile double warp_price[N_GROUPS * WARP_SIZE];
    __shared__ volatile double warp_disc_price[N_GROUPS * WARP_SIZE];
    __shared__ volatile double warp_charge[N_GROUPS * WARP_SIZE];
    __shared__ volatile double warp_disc[N_GROUPS * WARP_SIZE];
    __shared__ volatile unsigned long long int warp_count[N_GROUPS * WARP_SIZE];
    int warp_id = threadIdx.x / WARP_SIZE;
    int lane = threadIdx.x % WARP_SIZE;
    int n_warps = blockDim.x / WARP_SIZE;
    int64_t global_idx = blockIdx.x * (blockDim.x * n_warps) + warp_id * WARP_SIZE + lane;
    double qty_val = 0.0, price_val = 0.0, disc_val = 0.0, tax_val = 0.0;
    double disc_price_val = 0.0, charge_val = 0.0;
    bool active = false;
    int group = -1;
    if (global_idx < n_elements) {
        int32_t sd = shipdate_ptr[global_idx];
        if (sd <= date_hi) {
            qty_val = qty_ptr[global_idx];
            price_val = price_ptr[global_idx];
            disc_val = disc_ptr[global_idx];
            tax_val = tax_ptr[global_idx];
            disc_price_val = price_val * (1.0 - disc_val);
            charge_val = disc_price_val * (1.0 + tax_val);
            int32_t rf = rf_ptr[global_idx];
            int32_t ls = ls_ptr[global_idx];
            group = rf * 3 + ls;
            active = true;
        }
    }
    if (active) {
        #pragma unroll
        for (int g = 0; g < N_GROUPS; ++g) {
            if (g == group) {
                warp_qty[g * WARP_SIZE + lane] = qty_val;
                warp_price[g * WARP_SIZE + lane] = price_val;
                warp_disc_price[g * WARP_SIZE + lane] = disc_price_val;
                warp_charge[g * WARP_SIZE + lane] = charge_val;
                warp_disc[g * WARP_SIZE + lane] = disc_val;
                warp_count[g * WARP_SIZE + lane] = 1;
            } else {
                warp_qty[g * WARP_SIZE + lane] = 0.0;
                warp_price[g * WARP_SIZE + lane] = 0.0;
                warp_disc_price[g * WARP_SIZE + lane] = 0.0;
                warp_charge[g * WARP_SIZE + lane] = 0.0;
                warp_disc[g * WARP_SIZE + lane] = 0.0;
                warp_count[g * WARP_SIZE + lane] = 0;
            }
        }
    } else {
        #pragma unroll
        for (int g = 0; g < N_GROUPS; ++g) {
            warp_qty[g * WARP_SIZE + lane] = 0.0;
            warp_price[g * WARP_SIZE + lane] = 0.0;
            warp_disc_price[g * WARP_SIZE + lane] = 0.0;
            warp_charge[g * WARP_SIZE + lane] = 0.0;
            warp_disc[g * WARP_SIZE + lane] = 0.0;
            warp_count[g * WARP_SIZE + lane] = 0;
        }
    }
    #pragma unroll
    for (int g = 0; g < N_GROUPS; ++g) {
        for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
            if (lane < offset) {
                warp_qty[g * WARP_SIZE + lane] += warp_qty[g * WARP_SIZE + lane + offset];
                warp_price[g * WARP_SIZE + lane] += warp_price[g * WARP_SIZE + lane + offset];
                warp_disc_price[g * WARP_SIZE + lane] += warp_disc_price[g * WARP_SIZE + lane + offset];
                warp_charge[g * WARP_SIZE + lane] += warp_charge[g * WARP_SIZE + lane + offset];
                warp_disc[g * WARP_SIZE + lane] += warp_disc[g * WARP_SIZE + lane + offset];
                warp_count[g * WARP_SIZE + lane] += warp_count[g * WARP_SIZE + lane + offset];
            }
        }
        if (lane == 0) {
            atomicAdd(g_qty + g, (unsigned long long int)(warp_qty[g * WARP_SIZE] * (1ULL << 32)));
            atomicAdd(g_price + g, (unsigned long long int)(warp_price[g * WARP_SIZE] * (1ULL << 32)));
            atomicAdd(g_disc_price + g, (unsigned long long int)(warp_disc_price[g * WARP_SIZE] * (1ULL << 32)));
            atomicAdd(g_charge + g, (unsigned long long int)(warp_charge[g * WARP_SIZE] * (1ULL << 32)));
            atomicAdd(g_disc + g, (unsigned long long int)(warp_disc[g * WARP_SIZE] * (1ULL << 32)));
            atomicAdd(g_count + g, warp_count[g * WARP_SIZE]);
        }
    }
}

std::vector<torch::Tensor> q1_nullary() {
    std::vector<double> init(6, 0.0);
    std::vector<int64_t> counter(6, 0);
    return {
        torch::zeros({6}, torch::kFloat64),
        torch::zeros({6}, torch::kFloat64),
        torch::zeros({6}, torch::kFloat64),
        torch::zeros({6}, torch::kFloat64),
        torch::zeros({6}, torch::kFloat64),
        torch::from_blob(counter.data(), {6}, torch::kLong).clone(),
        torch::zeros({6}, torch::kFloat64),
        torch::zeros({6}, torch::kFloat64),
        torch::zeros({6}, torch::kFloat64)
    };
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
    int blocks = (n_elements + (BLOCK_SIZE * (BLOCK_SIZE / WARP_SIZE)) - 1) / (BLOCK_SIZE * (BLOCK_SIZE / WARP_SIZE));
    q1_kernel<<<blocks, BLOCK_SIZE>>>(
        rf_ptr, ls_ptr, shipdate_ptr, qty_ptr, price_ptr, disc_ptr, tax_ptr,
        date_hi, g_qty, g_price, g_disc_price, g_charge, g_disc, g_count, n_elements
    );
    cudaDeviceSynchronize();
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
    m.def("q1_nullary", &q1_nullary, "Nullary initializer");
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
    out_qty, out_price, out_disc_price, out_charge, out_disc, out_count, out_avg_qty, out_avg_price, out_avg_disc = _EXT.q1_nullary()
    out_qty = out_qty.to(l_quantity.device)
    out_price = out_price.to(l_quantity.device)
    out_disc_price = out_disc_price.to(l_quantity.device)
    out_charge = out_charge.to(l_quantity.device)
    out_disc = out_disc.to(l_quantity.device)
    out_count = out_count.to(l_quantity.device)
    out_avg_qty = out_avg_qty.to(l_quantity.device)
    out_avg_price = out_avg_price.to(l_quantity.device)
    out_avg_disc = out_avg_disc.to(l_quantity.device)

    _EXT.q1_launcher(
        l_returnflag_code, l_linestatus_code, l_shipdate_days,
        l_quantity, l_extendedprice, l_discount, l_tax,
        shipdate_hi_days, n,
        out_qty,
        out_price,
        out_disc_price,
        out_charge,
        out_disc,
        out_count,
        out_avg_qty,
        out_avg_price,
        out_avg_disc,
    )
    rf_out = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.int64, device=l_quantity.device)
    ls_out = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.int64, device=l_quantity.device)
    order = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.int64, device=l_quantity.device)
    return (
        rf_out.index_select(0, order), ls_out.index_select(0, order),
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
