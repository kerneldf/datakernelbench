import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 1024
#define GROUP_MAX 256

__global__ void q1_kernel(
    const int32_t* __restrict__ rf, 
    const int32_t* __restrict__ ls,
    const double* __restrict__ qty, 
    const double* __restrict__ price,
    const double* __restrict__ disc, 
    const double* __restrict__ tax,
    const int32_t* __restrict__ shipdate, 
    int32_t shipdate_hi,
    int64_t n, 
    double* sum_q, 
    double* sum_bp, 
    double* sum_dp,
    double* sum_ch, 
    double* sum_d, 
    unsigned long long* cnt) {
    
    __shared__ double sm_q[BLOCK_SIZE];
    __shared__ double sm_bp[BLOCK_SIZE];
    __shared__ double sm_dp[BLOCK_SIZE];
    __shared__ double sm_ch[BLOCK_SIZE];
    __shared__ double sm_d[BLOCK_SIZE];
    __shared__ unsigned long long sm_cnt[BLOCK_SIZE];
    
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int lid = threadIdx.x;
    
    sm_q[lid] = sm_bp[lid] = sm_dp[lid] = sm_ch[lid] = sm_d[lid] = 0.0;
    sm_cnt[lid] = 0ULL;
    
    if (idx < n && shipdate[idx] <= shipdate_hi) {
        int g = rf[idx] * 256 + ls[idx];
        if (g >= 0 && g < GROUP_MAX) {
            double p = price[idx];
            double d = disc[idx];
            double t = tax[idx];
            double dp = p * (1.0 - d);
            double ch = dp * (1.0 + t);
            sm_q[lid] = qty[idx];
            sm_bp[lid] = p;
            sm_dp[lid] = dp;
            sm_ch[lid] = ch;
            sm_d[lid] = d;
            sm_cnt[lid] = 1ULL;
        }
    }
    
    for (int s = BLOCK_SIZE / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (lid < s) {
            sm_q[lid] += sm_q[lid + s];
            sm_bp[lid] += sm_bp[lid + s];
            sm_dp[lid] += sm_dp[lid + s];
            sm_ch[lid] += sm_ch[lid + s];
            sm_d[lid] += sm_d[lid + s];
            sm_cnt[lid] += sm_cnt[lid + s];
        }
    }
    
    __syncthreads();
    
    if (lid == 0) {
        int g = rf[blockIdx.x * blockDim.x] * 256 + ls[blockIdx.x * blockDim.x];
        if (g >= 0 && g < GROUP_MAX) {
            atomicAdd(&sum_q[g], sm_q[0]);
            atomicAdd(&sum_bp[g], sm_bp[0]);
            atomicAdd(&sum_dp[g], sm_dp[0]);
            atomicAdd(&sum_ch[g], sm_ch[0]);
            atomicAdd(&sum_d[g], sm_d[0]);
            atomicAdd(&cnt[g], sm_cnt[0]);
        }
    }
}

void q1_launcher(
    torch::Tensor rf,
    torch::Tensor ls,
    torch::Tensor qty,
    torch::Tensor price,
    torch::Tensor disc,
    torch::Tensor tax,
    torch::Tensor shipdate,
    int32_t shipdate_hi,
    torch::Tensor sum_q,
    torch::Tensor sum_bp,
    torch::Tensor sum_dp,
    torch::Tensor sum_ch,
    torch::Tensor sum_d,
    torch::Tensor cnt) {
    
    TORCH_CHECK(rf.is_cuda() && ls.is_cuda() && qty.is_cuda());
    TORCH_CHECK(price.is_cuda() && disc.is_cuda() && tax.is_cuda());
    TORCH_CHECK(shipdate.is_cuda());
    
    int64_t n = qty.size(0);
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    q1_kernel<<<blocks, BLOCK_SIZE>>>(
        rf.data_ptr<int32_t>(),
        ls.data_ptr<int32_t>(),
        qty.data_ptr<double>(),
        price.data_ptr<double>(),
        disc.data_ptr<double>(),
        tax.data_ptr<double>(),
        shipdate.data_ptr<int32_t>(),
        shipdate_hi,
        n,
        sum_q.data_ptr<double>(),
        sum_bp.data_ptr<double>(),
        sum_dp.data_ptr<double>(),
        sum_ch.data_ptr<double>(),
        sum_d.data_ptr<double>(),
        cnt.data_ptr<unsigned long long>()
    );
    
    cudaDeviceSynchronize();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q1_launcher", &q1_launcher, "TPC-H Q1 aggregate CUDA launcher");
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
    device = l_quantity.device
    
    rf = l_returnflag_code.to(torch.int32).contiguous()
    ls = l_linestatus_code.to(torch.int32).contiguous()
    qty = l_quantity.to(torch.float64).contiguous()
    price = l_extendedprice.to(torch.float64).contiguous()
    disc = l_discount.to(torch.float64).contiguous()
    tax = l_tax.to(torch.float64).contiguous()
    sd = l_shipdate_days.to(torch.int32).contiguous()
    
    sum_q = torch.zeros(256, dtype=torch.float64, device=device)
    sum_bp = torch.zeros(256, dtype=torch.float64, device=device)
    sum_dp = torch.zeros(256, dtype=torch.float64, device=device)
    sum_ch = torch.zeros(256, dtype=torch.float64, device=device)
    sum_d = torch.zeros(256, dtype=torch.float64, device=device)
    cnt = torch.zeros(256, dtype=torch.uint64, device=device)
    
    _EXT.q1_launcher(rf, ls, qty, price, disc, tax, sd, shipdate_hi_days,
                     sum_q, sum_bp, sum_dp, sum_ch, sum_d, cnt)
    
    valid_mask = cnt > 0
    n_groups = valid_mask.sum().item()
    
    g_indices = torch.arange(256, dtype=torch.int64, device=device)
    rf_out = g_indices // 256
    ls_out = g_indices % 256
    
    rf_out = rf_out[valid_mask]
    ls_out = ls_out[valid_mask]
    sum_q = sum_q[valid_mask]
    sum_bp = sum_bp[valid_mask]
    sum_dp = sum_dp[valid_mask]
    sum_ch = sum_ch[valid_mask]
    sum_d = sum_d[valid_mask]
    cnt_valid = cnt[valid_mask]
    
    cnt_f = cnt_valid.to(torch.float64)
    avg_qty = sum_q / cnt_f
    avg_price = sum_bp / cnt_f
    avg_disc = sum_d / cnt_f
    
    order = torch.argsort(g_indices[valid_mask])
    
    return (
        rf_out[order],
        ls_out[order],
        sum_q[order],
        sum_bp[order],
        sum_dp[order],
        sum_ch[order],
        avg_qty[order],
        avg_price[order],
        avg_disc[order],
        cnt_valid[order],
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
    l_shipdate_days_t = torch.as_tensor(((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy())
    (rf_out, ls_out, sum_qty, sum_base_price, sum_disc_price, sum_charge, avg_qty, avg_price, avg_disc, count_order) = _query_core(l_returnflag_code_t, l_linestatus_code_t, l_quantity_t, l_extendedprice_t, l_discount_t, l_tax_t, l_shipdate_days_t, shipdate_hi_days)
    rf_out_host = rf_out.cpu().tolist()
    ls_out_host = ls_out.cpu().tolist()
    rf_strs = [rf_categories[i] for i in rf_out_host]
    ls_strs = [ls_categories[i] for i in ls_out_host]
    return cudf.DataFrame({"l_returnflag": cudf.Series(rf_strs), "l_linestatus": cudf.Series(ls_strs), "sum_qty": sum_qty, "sum_base_price": sum_base_price, "sum_disc_price": sum_disc_price, "sum_charge": sum_charge, "avg_qty": avg_qty, "avg_price": avg_price, "avg_disc": avg_disc, "count_order": count_order})
