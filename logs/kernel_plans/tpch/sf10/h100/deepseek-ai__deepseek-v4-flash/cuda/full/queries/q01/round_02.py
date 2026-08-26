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

__global__ void filter_project_kernel(
    const int32_t* __restrict__ rf_code_ptr,
    const int32_t* __restrict__ ls_code_ptr,
    const double* __restrict__ qty_ptr,
    const double* __restrict__ price_ptr,
    const double* __restrict__ disc_ptr,
    const double* __restrict__ tax_ptr,
    const int32_t* __restrict__ shipdate_ptr,
    int32_t shipdate_hi_days,
    int64_t* __restrict__ out_rf,
    int64_t* __restrict__ out_ls,
    double* __restrict__ out_qty,
    double* __restrict__ out_price,
    double* __restrict__ out_disc_price,
    double* __restrict__ out_charge,
    double* __restrict__ out_disc,
    int64_t* __restrict__ out_count,
    int64_t n_elements
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elements) {
        int32_t sd = shipdate_ptr[idx];
        if (sd <= shipdate_hi_days) {
            int32_t rf = (int32_t)rf_code_ptr[idx];
            int32_t ls = (int32_t)ls_code_ptr[idx];
            double q = qty_ptr[idx];
            double p = price_ptr[idx];
            double d = disc_ptr[idx];
            double t = tax_ptr[idx];
            double dp = p * (1.0 - d);
            double ch = dp * (1.0 + t);
            
            out_rf[idx] = (int64_t)rf;
            out_ls[idx] = (int64_t)ls;
            out_qty[idx] = q;
            out_price[idx] = p;
            out_disc_price[idx] = dp;
            out_charge[idx] = ch;
            out_disc[idx] = d;
            out_count[idx] = 1;
        }
    }
}
'''

_CUDA_SOURCE2 = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 1024

__global__ void filter_project_kernel(
    const int32_t* __restrict__ rf_code_ptr,
    const int32_t* __restrict__ ls_code_ptr,
    const double* __restrict__ qty_ptr,
    const double* __restrict__ price_ptr,
    const double* __restrict__ disc_ptr,
    const double* __restrict__ tax_ptr,
    const int32_t* __restrict__ shipdate_ptr,
    int32_t shipdate_hi_days,
    int64_t* __restrict__ out_rf,
    int64_t* __restrict__ out_ls,
    double* __restrict__ out_qty,
    double* __restrict__ out_price,
    double* __restrict__ out_disc_price,
    double* __restrict__ out_charge,
    double* __restrict__ out_disc,
    int64_t* __restrict__ out_count,
    int64_t n_elements
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elements) {
        int32_t sd = shipdate_ptr[idx];
        if (sd <= shipdate_hi_days) {
            int32_t rf = (int32_t)rf_code_ptr[idx];
            int32_t ls = (int32_t)ls_code_ptr[idx];
            double q = qty_ptr[idx];
            double p = price_ptr[idx];
            double d = disc_ptr[idx];
            double t = tax_ptr[idx];
            double dp = p * (1.0 - d);
            double ch = dp * (1.0 + t);
            
            out_rf[idx] = (int64_t)rf;
            out_ls[idx] = (int64_t)ls;
            out_qty[idx] = q;
            out_price[idx] = p;
            out_disc_price[idx] = dp;
            out_charge[idx] = ch;
            out_disc[idx] = d;
            out_count[idx] = 1;
        }
    }
}
'''

_cuda_loaded = False
_EXT = None

def _load_cuda():
    global _cuda_loaded, _EXT, _CUDA_SOURCE
    if _cuda_loaded:
        return _EXT
    tmpdir = tempfile.mkdtemp(prefix="tpch_q1_cuda_")
    cu_path = os.path.join(tmpdir, "_q1_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    _EXT = load(
        name="tpch_q1_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )
    _cuda_loaded = True
    return _EXT

def _launch_filter_project(
    rf_code, ls_code, qty, price, disc, tax, shipdate_days, shipdate_hi_days
):
    n = rf_code.shape[0]
    device = rf_code.device
    
    out_rf = torch.zeros(n, dtype=torch.int64, device=device)
    out_ls = torch.zeros(n, dtype=torch.int64, device=device)
    out_qty = torch.zeros(n, dtype=torch.float64, device=device)
    out_price = torch.zeros(n, dtype=torch.float64, device=device)
    out_disc_price = torch.zeros(n, dtype=torch.float64, device=device)
    out_charge = torch.zeros(n, dtype=torch.float64, device=device)
    out_disc = torch.zeros(n, dtype=torch.float64, device=device)
    out_count = torch.zeros(n, dtype=torch.int64, device=device)
    
    ext = _load_cuda()
    blocks = (n + 1023) // 1024
    ext.filter_project_kernel(
        rf_code.contiguous(), ls_code.contiguous(),
        qty.contiguous(), price.contiguous(), disc.contiguous(), tax.contiguous(),
        shipdate_days.contiguous(), shipdate_hi_days,
        out_rf.contiguous(), out_ls.contiguous(),
        out_qty.contiguous(), out_price.contiguous(),
        out_disc_price.contiguous(), out_charge.contiguous(),
        out_disc.contiguous(), out_count.contiguous(), n,
        blocks, 1024
    )
    
    mask = out_count > 0
    return (
        out_rf[mask], out_ls[mask],
        out_qty[mask], out_price[mask],
        out_disc_price[mask], out_charge[mask],
        out_disc[mask]
    )

def run_query(tables: dict[str, cudf.DataFrame], shipdate_hi: str = "1998-09-02") -> cudf.DataFrame:
    """
    SQL: SELECT l_returnflag, l_linestatus, sum(l_quantity) AS sum_qty, sum(l_extendedprice) AS sum_base_price,
         sum(l_extendedprice * (1 - l_discount)) AS sum_disc_price,
         sum(l_extendedprice * (1 - l_discount) * (1 + l_tax)) AS sum_charge,
         avg(l_quantity) AS avg_qty, avg(l_extendedprice) AS avg_price, avg(l_discount) AS avg_disc,
         count(*) AS count_order FROM lineitem WHERE l_shipdate <= CAST('1998-09-02' AS date)
         GROUP BY l_returnflag, l_linestatus ORDER BY l_returnflag, l_linestatus;
    Description: TPC-H Q1 with CUDA-accelerated filter and projection, then PyTorch group-by.
    The hot path (filter + project) is fused in a single CUDA kernel, avoiding multiple cuDF passes.
    Params: shipdate_hi (str): upper-bound ship date filter.
    """
    df = tables["lineitem"]
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # Encode categories once using pandas to avoid cuDF tolist issue
    rf_codes_pd = pd.Categorical(df["l_returnflag"].to_arrow())
    ls_codes_pd = pd.Categorical(df["l_linestatus"].to_arrow())
    rf_categories = rf_codes_pd.categories.tolist()
    ls_categories = ls_codes_pd.categories.tolist()
    
    rf_codes = rf_codes_pd.codes.astype("int32")
    ls_codes = ls_codes_pd.codes.astype("int32")

    l_returnflag_code = torch.as_tensor(rf_codes, dtype=torch.int32, device='cuda')
    l_linestatus_code = torch.as_tensor(ls_codes, dtype=torch.int32, device='cuda')
    l_quantity = torch.as_tensor(df["l_quantity"].to_cupy(), dtype=torch.float64, device='cuda')
    l_extendedprice = torch.as_tensor(df["l_extendedprice"].to_cupy(), dtype=torch.float64, device='cuda')
    l_discount = torch.as_tensor(df["l_discount"].to_cupy(), dtype=torch.float64, device='cuda')
    l_tax = torch.as_tensor(df["l_tax"].to_cupy(), dtype=torch.float64, device='cuda')
    l_shipdate_days = torch.as_tensor(
        ((df["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy(),
        dtype=torch.int32,
        device='cuda'
    )

    # Filter and project in one fused CUDA pass
    rf, ls, qty, price, disc_price, charge, disc = _launch_filter_project(
        l_returnflag_code, l_linestatus_code, l_quantity, l_extendedprice,
        l_discount, l_tax, l_shipdate_days, shipdate_hi_days
    )

    # Encode group key
    rf_long = rf.to(torch.int64)
    ls_long = ls.to(torch.int64)
    group_key = rf_long * 256 + ls_long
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

    avg_qty = sum_qty / count_order.to(torch.float64)
    avg_price = sum_base_price / count_order.to(torch.float64)
    avg_disc = sum_disc / count_order.to(torch.float64)

    # Decode group key
    rf_out = (unique_keys // 256).to(torch.int64)
    ls_out = (unique_keys % 256).to(torch.int64)

    # Sort by (rf, ls)
    order = torch.argsort(unique_keys)
    
    rf_out = rf_out[order]
    ls_out = ls_out[order]
    sum_qty = sum_qty[order]
    sum_base_price = sum_base_price[order]
    sum_disc_price = sum_disc_price[order]
    sum_charge = sum_charge[order]
    avg_qty = avg_qty[order]
    avg_price = avg_price[order]
    avg_disc = avg_disc[order]
    count_order = count_order[order]

    # Decode category codes back to strings using pandas categories
    rf_out_host = rf_out.cpu().numpy().tolist()
    ls_out_host = ls_out.cpu().numpy().tolist()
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
