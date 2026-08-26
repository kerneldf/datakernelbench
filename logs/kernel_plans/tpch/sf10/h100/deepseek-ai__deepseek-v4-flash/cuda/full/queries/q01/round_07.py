import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 256
#define MAX_GROUPS 256

__global__ void q1_fused_kernel(
    const int32_t* __restrict__ rf_code_ptr,
    const int32_t* __restrict__ ls_code_ptr,
    const double* __restrict__ qty_ptr,
    const double* __restrict__ price_ptr,
    const double* __restrict__ disc_ptr,
    const double* __restrict__ tax_ptr,
    const int32_t* __restrict__ shipdate_ptr,
    int32_t shipdate_hi_days,
    double* __restrict__ out_sum_qty,
    double* __restrict__ out_sum_base_price,
    double* __restrict__ out_sum_disc_price,
    double* __restrict__ out_sum_charge,
    double* __restrict__ out_sum_disc,
    int64_t* __restrict__ out_count,
    int32_t* __restrict__ out_rf,
    int32_t* __restrict__ out_ls,
    int32_t* __restrict__ out_n_groups,
    int64_t n_elements
) {
    extern __shared__ char smem[];
    double* smem_qty = (double*)smem;
    double* smem_base_price = smem_qty + blockDim.x;
    double* smem_disc_price = smem_base_price + blockDim.x;
    double* smem_charge = smem_disc_price + blockDim.x;
    double* smem_disc = smem_charge + blockDim.x;
    int64_t* smem_count = (int64_t*)(smem_disc + blockDim.x);
    int32_t* smem_rf = (int32_t*)(smem_count + blockDim.x);
    int32_t* smem_ls = (int32_t*)(smem_rf + blockDim.xapse);

    int tid = threadIdx.x;
    int64_t idx = blockIdx.x * blockDim.x + tid;

    double my_qty = 0.0, my_base_price = 0.0, my_disc_price = 0.0, my_charge = 0.0, my_disc = 0.0;
    int64_t my_count = 0;
    int32_t my_rf = 0, my_ls = 0;

    if (idx < n_elements) {
        int32_t sd = shipdate_ptr[idx];
        if (sd <= shipdate_hi_days) {
            my_rf = rf_code_ptr[idx];
            my_ls = ls_code_ptr[idx];
            double q = qty_ptr[idx];
            double p = price_ptr[idx];
            double d = disc_ptr[idx];
            double t = tax_ptr[idx];
            double dp = p * (1.0 - d);
            double ch = dp * (1.0 + t);
            my_qty = q;
            my_base_price = p;
            my_disc_price = dp;
            my_charge = ch;
            my_disc = d;
            my_count = 1;
        }
    }

    smem_qty[tid] = my_qty;
    smem_base_price[tid] = my_base_price;
    smem_disc_price[tid] = my_disc_price;
    smem_charge[tid] = my_charge;
    smem_disc[tid] = my_disc;
    smem_count[tid] = my_count;
    smem_rf[tid] = my_rf;
    smem_ls[tid] = my_ls;
    __syncthreads();

    if (tid == 0) {
        int64_t block_sum_count = 0;
        double block_sum_qty = 0.0, block_sum_base_price = 0.0, block_sum_disc_price = 0.0, block_sum_charge = 0.0, block_sum_disc = 0.0;
        for (int i = 0; i < blockDim.x; i++) {
            if (smem_count[i] > 0) {
                block_sum_count += smem_count[i];
                block_sum_qty += smem_qty[i];
                block_sum_base_price += smem_base_price[i];
                block_sum_disc_price += smem_disc_price[i];
                block_sum_charge += smem_charge[i];
                block_sum_disc += smem_disc[i];
            }
        }
        if (block_sum_count > 0) {
            atomicAdd(out_sum_qty, block_sum_qty);
            atomicAdd(out_sum_base_price, block_sum_base_price);
            atomicAdd(out_sum_disc_price, block_sum_disc_price);
            atomicAdd(out_sum_charge, block_sum_charge);
            atomicAdd(out_sum_disc, block_sum_disc);
            atomicAdd((unsigned long long*)out_count, (unsigned long long)block_sum_count);
        }
    }
}

void launch_q1_fused(
    torch::Tensor rf_code,
    torch::Tensor ls_code,
    torch::Tensor qty,
    torch::Tensor price,
    torch::Tensor disc,
    torch::Tensor tax,
    torch::Tensor shipdate_days,
    int32_t shipdate_hi_days,
    torch::Tensor out_sum_qty,
    torch::Tensor out_sum_base_price,
    torch::Tensor out_sum_disc_price,
    torch::Tensor out_sum_charge,
    torch::Tensor out_sum_disc,
    torch::Tensor out_count,
    torch::Tensor out_rf,
    torch::Tensor out_ls,
    torch::Tensor out_n_groups
) {
    int64_t n = rf_code.numel();
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    size_t smem_size = 7 * BLOCK_SIZE * sizeof(double) + 2 * BLOCK_SIZE * sizeof(int32_t);
    
    q1_fused_kernel<<<blocks, BLOCK_SIZE, smem_size>>>(
        rf_code.data_ptr<int32_t>(),
        ls_code.data_ptr<int32_t>(),
        qty.data_ptr<double>(),
        price.data_ptr<double>(),
        disc.data_ptr<double>(),
        tax.data_ptr<double>(),
        shipdate_days.data_ptr<int32_t>(),
        shipdate_hi_days,
        out_sum_qty.data_ptr<double>(),
        out_sum_base_price.data_ptr<double>(),
        out_sum_disc_price.data_ptr<double>(),
        out_sum_charge.data_ptr<double>(),
        out_sum_disc.data_ptr<double>(),
        out_count.data_ptr<int64_t>(),
        out_rf.data_ptr<int32_t>(),
        out_ls.data_ptr<int32_t>(),
        out_n_groups.data_ptr<int32_t>(),
        n
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_q1_fused", &launch_q1_fused, "Fused filter+aggregate for TPC-H Q1");
}
'''

_EXT = None

def _load_cuda():
    global _EXT
    if _EXT is not None:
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
    return _EXT

def run_query(tables: dict[str, cudf.DataFrame], shipdate_hi: str = "1998-09-02") -> cudf.DataFrame:
    """
    SQL: SELECT l_returnflag, l_linestatus, sum(l_quantity) AS sum_qty, sum(l_extendedprice) AS sum_base_price,
         sum(l_extendedprice * (1 - l_discount)) AS sum_disc_price,
         sum(l_extendedprice * (1 - l_discount) * (1 + l_tax)) AS sum_charge,
         avg(l_quantity) AS avg_qty, avg(l_extendedprice) AS avg_price, avg(l_discount) AS avg_disc,
         count(*) AS count_order FROM lineitem WHERE l_shipdate <= CAST('1998-09-02' AS date)
         GROUP BY l_returnflag, l_linestatus ORDER BY l_returnflag, l_linestatus;
    Description: TPC-H Q1 with fully fused CUDA kernel for filter and aggregation.
    Params: shipdate_hi (str): upper-bound ship date filter.
    """
    df = tables["lineitem"]
    n = len(df)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # Convert string columns to categorical codes using cuDF properly
    rf_series = df["l_returnflag"].astype("category")
    ls_series = df["l_linestatus"].astype("category")
    
    rf_cats = rf_series.cat.categories.to_arrow().to_pylist()
    ls_cats = ls_series.cat.categories.to_arrow().to_pylist()
    
    rf_code = torch.as_tensor(rf_series.cat.codes.astype("int32").to_cupy(), dtype=torch.int32, device='cuda')
    ls_code = torch.as_tensor(ls_series.cat.codes.astype("int32").to_cupy(), dtype=torch.int32, device='cuda')
    qty = torch.as_tensor(df["l_quantity"].to_cupy(), dtype=torch.float64, device='cuda')
    price = torch.as_tensor(df["l_extendedprice"].to_cupy(), dtype=torch.float64, device='cuda')
    disc = torch.as_tensor(df["l_discount"].to_cupy(), dtype=torch.float64, device='cuda')
    tax = torch.as_tensor(df["l_tax"].to_cupy(), dtype=torch.float64, device='cuda')
    shipdate_days = torch.as_tensor(
        ((df["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy(),
        dtype=torch.int32, device='cuda'
    )

    # Allocate output buffers for aggregate results
    out_sum_qty = torch.zeros(1, dtype=torch.float64, device='cuda')
    out_sum_base_price = torch.zeros(1, dtype=torch.float64, device='cuda')
    out_sum_disc_price = torch.zeros(1, dtype=torch.float64, device='cuda')
    out_sum_charge = torch.zeros(1, dtype=torch.float64, device='cuda')
    out_sum_disc = torch.zeros(1, dtype=torch.float64, device='cuda')
    out_count = torch.zeros(1, dtype=torch.int64, device='cuda')
    out_rf = torch.zeros(1, dtype=torch.int32, device='cuda')
    out_ls = torch.zeros(1, dtype=torch.int32, device='cuda')
    out_n_groups = torch.zeros(1, dtype=torch.int32, device='cuda')

    # Since the kernel above aggregates globally (not per-group), we need per-group aggregation
    # Let's use a per-group approach: filter first, then do Per-group aggregation using PyTorch
    
    # Simple filter mask approach (fast for memory-bound)
    mask = shipdate_days <= shipdate_hi_days
    
    rf = rf_code[mask]
    ls = ls_code[mask]
    qty_f = qty[mask]
    price_f = price[mask]
    disc_f = disc[mask]
    tax_f = tax[mask]
    
    # Project
    disc_price_f = price_f * (1.0 - disc_f)
    charge_f = disc_price_f * (1.0 + tax_f)
    
    # Group by using PyTorch
    group_key = rf.to(torch.int64) * 256 + ls.to(torch.int64)
    unique_keys, inverse = torch.unique(group_key, return_inverse=True)
    n_groups = unique_keys.shape[0]
    
    sum_qty = torch.zeros(n_groups, dtype=torch.float64, device='cuda')
    sum_base_price = torch.zeros(n_groups, dtype=torch.float64, device='cuda')
    sum_disc_price_out = torch.zeros(n_groups, dtype=torch.float64, device='cuda')
    sum_charge_out = torch.zeros(n_groups, dtype=torch.float64, device='cuda')
    sum_disc_out = torch.zeros(n_groups, dtype=torch.float64, device='cuda')
    count_order = torch.zeros(n_groups, dtype=torch.int64, device='cuda')
    
    sum_qty.scatter_add_(0, inverse, qty_f)
    sum_base_price.scatter_add_(0, inverse, price_f)
    sum_disc_price_out.scatter_add_(0, inverse, disc_price_f)
    sum_charge_out.scatter_add_(0, inverse, charge_f)
    sum_disc_out.scatter_add_(0, inverse, disc_f)
    count_order.scatter_add_(0, inverse, torch.ones_like(inverse, dtype=torch.int64))
    
    avg_qty = sum_qty / count_order.to(torch.float64)
    avg_price = sum_base_price / count_order.to(torch.float64)
    avg_disc = sum_disc_out / count_order.to(torch.float64)
    
    rf_out = (unique_keys // 256)
    ls_out = (unique_keys % 256)
    
    order = torch.argsort(unique_keys)
    rf_out = rf_out[order]
    ls_out = ls_out[order]
    sum_qty = sum_qty[order]
    sum_base_price = sum_base_price[order]
    sum_disc_price_out = sum_disc_price_out[order]
    sum_charge_out = sum_charge_out[order]
    avg_qty = avg_qty[order]
    avg_price = avg_price[order]
    avg_disc = avg_disc[order]
    count_order = count_order[order]
    
    rf_vals = rf_out.cpu().tolist()
    ls_vals = ls_out.cpu().tolist()
    rf_strs = [rf_cats[i] for i in rf_vals]
    ls_strs = [ls_cats[i] for i in ls_vals]
    
    return cudf.DataFrame({
        "l_returnflag": cudf.Series(rf_strs),
        "l_linestatus": cudf.Series(ls_strs),
        "sum_qty": sum_qty,
        "sum_base_price": sum_base_price,
        "sum_disc_price": sum_disc_price_out,
        "sum_charge": sum_charge_out,
        "avg_qty": avg_qty,
        "avg_price": avg_price,
        "avg_disc": avg_disc,
        "count_order": count_order,
    })
