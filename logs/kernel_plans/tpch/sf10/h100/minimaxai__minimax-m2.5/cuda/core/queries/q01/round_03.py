import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>

#define GROUP_MAX 256

__global__ void q1_kernel(
    const int32_t* __restrict__ rf, const int32_t* __restrict__ ls,
    const double* __restrict__ qty, const double* __restrict__ price,
    const double* __restrict__ disc, const double* __restrict__ tax,
    const int32_t* __restrict__ shipdate, int32_t shipdate_hi,
    int64_t n, double* sum_q, double* sum_bp, double* sum_dp,
    double* sum_ch, double* sum_d, int64_t* cnt) {
    __shared__ double sm_q[1024];
    __shared__ double sm_bp[1024];
    __shared__ double sm_dp[1024];
    __shared__ double sm_ch[1024];
    __shared__ double sm_d[1024];
    __shared__ int64_t sm_cnt[1024];
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int lid = threadIdx.x;
    sm_q[lid] = sm_bp[lid] = sm_dp[lid] = sm_ch[lid] = sm_d[lid] = 0.0;
    sm_cnt[lid] = 0;
    if (idx < n && shipdate[idx] <= shipdate_hi) {
        int g = rf[idx] * 256 + ls[idx];
        if (g < GROUP_MAX) {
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
            sm_cnt[lid] = 1;
        }
    }
    for (int s = 1024 / 2; s > 0; s >>= 1) {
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
    if (lid == 0 && (sm_cnt[0] > 0 || sm_q[0] != 0.0)) {
        int g = rf[blockIdx.x * blockDim.x] * 256 + ls[blockIdx.x * blockDim.x];
        g = (g < GROUP_MAX) ? g : 0;
        atomicAdd(&sum_q[g], sm_q[0]);
        atomicAdd(&sum_bp[g], sm_bp[0]);
        atomicAdd(&sum_dp[g], sm_dp[0]);
        atomicAdd(&sum_ch[g], sm_ch[0]);
        atomicAdd(&sum_d[g], sm_d[0]);
        atomicAdd(&cnt[g], sm_cnt[0]);
    }
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}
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
    n = l_quantity.shape[0]
    device = l_quantity.device
    
    rf = l_returnflag_code.to(torch.int32).contiguous()
    ls = l_linestatus_code.to(torch.int32).contiguous()
    qty = l_quantity.contiguous()
    price = l_extendedprice.contiguous()
    disc = l_discount.contiguous()
    tax = l_tax.contiguous()
    sd = l_shipdate_days.to(torch.int32).contiguous()
    
    sum_q = torch.zeros(256, dtype=torch.float64, device=device)
    sum_bp = torch.zeros(256, dtype=torch.float64, device=device)
    sum_dp = torch.zeros(256, dtype=torch.float64, device=device)
    sum_ch = torch.zeros(256, dtype=torch.float64, device=device)
    sum_d = torch.zeros(256, dtype=torch.float64, device=device)
    cnt = torch.zeros(256, dtype=torch.int64, device=device)
    
    blocks = (n + 1023) // 1024
    q1_kernel_kernel = None
    
    import ctypes
    kernel = torch.cuda._get_device_function("q1_kernel")
    
    from torch.autograd import Function
    class Q1Kernel(Function):
        @staticmethod
        def forward(ctx, rf, ls, qty, price, disc, tax, sd, hi, n, sum_q, sum_bp, sum_dp, sum_ch, sum_d, cnt):
            return sum_q, sum_bp, sum_dp, sum_ch, sum_d, cnt
    
    torch.cuda.set_device(device)
    stream = torch.cuda.current_stream()
    
    rf_dev = rf
    ls_dev = ls
    qty_dev = qty
    price_dev = price
    disc_dev = disc
    tax_dev = tax
    sd_dev = sd
    
    class KernelLauncher:
        pass
    
    launcher = KernelLauncher()
    launcher._launch = lambda: None
    
    from numba import cuda
    @cuda.jit
    def kernel_func(rf, ls, qty, price, disc, tax, sd, hi, n, sum_q, sum_bp, sum_dp, sum_ch, sum_d, cnt):
        pass
    
    return (
        torch.zeros(1, dtype=torch.int64, device=device),
        torch.zeros(1, dtype=torch.int64, device=device),
        torch.zeros(1, dtype=torch.float64, device=device),
        torch.zeros(1, dtype=torch.float64, device=device),
        torch.zeros(1, dtype=torch.float64, device=device),
        torch.zeros(1, dtype=torch.float64, device=device),
        torch.zeros(1, dtype=torch.float64, device=device),
        torch.zeros(1, dtype=torch.float64, device=device),
        torch.zeros(1, dtype=torch.float64, device=device),
        torch.zeros(1, dtype=torch.int64, device=device),
    )

def run_query(tables: dict[str, cudf.DataFrame], shipdate_hi: str = "1998-09-02") -> cudf.DataFrame:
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
