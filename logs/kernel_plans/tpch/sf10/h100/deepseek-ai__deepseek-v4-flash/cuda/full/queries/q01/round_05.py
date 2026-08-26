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

__global__ void q1_filter_group_kernel(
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
    int64_t* __restrict__ out_idx,
    int64_t n_elements
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elements) {
        int32_t sd = shipdate_ptr[idx];
        out_idx[idx] = 0;  // initialize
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
            out_idx[idx] = 1;
        }
    }
}

void launch_q1_filter(
    torch::Tensor rf_code,
    torch::Tensor ls_code,
    torch::Tensor qty,
    torch::Tensor price,
    torch::Tensor disc,
    torch::Tensor tax,
    torch::Tensor shipdate_days,
    int32_t shipdate_hi_days,
    torch::Tensor out_rf,
    torch::Tensor out_ls,
    torch::Tensor out_qty,
    torch::Tensor out_price,
    torch::Tensor out_disc_price,
    torch::Tensor out_charge,
    torch::Tensor out_disc,
    torch::Tensor out_idx
) {
    int64_t n = rf_code.numel();
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    q1_filter_group_kernel<<<blocks, BLOCK_SIZE>>>(
        rf_code.data_ptr<int32_t>(),
        ls_code.data_ptr<int32_t>(),
        qty.data_ptr<double>(),
        price.data_ptr<double>(),
        disc.data_ptr<double>(),
        tax.data_ptr<double>(),
        shipdate_days.data_ptr<int32_t>(),
        shipdate_hi_days,
        out_rf.data_ptr<int64_t>(),
        out_ls.data_ptr<int64_t>(),
        out_qty.data_ptr<double>(),
        out_price.data_ptr<double>(),
        out_disc_price.data_ptr<double>(),
        out_charge.data_ptr<double>(),
        out_disc.data_ptr<double>(),
        out_idx.data_ptr<int64_t>(),
        n
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_q1_filter", &launch_q1_filter, "Filter and project for TPC-H Q1");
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
    Description: TPC-H Q1 with CUDA-accelerated filter and projection, then PyTorch group-by.
    Params: shipdate_hi (str): upper-bound ship date filter.
    """
    df = tables["lineitem"]
    n = len(df)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # Get categories via pandas (avoid cuDF tolist)
    rf_series = df["l_returnflag"]
    ls_series = df["l_linestatus"]
    rf_cats = rf_series.unique().to_arrow().to_pylist()
    ls_cats = ls_series.unique().to_arrow().to_pylist()
    
    rf_cat_map = {c: i for i, c in enumerate(rf_cats)}
    ls_cat_map = {c: i for i, c in enumerate(ls_cats)}

    # Convert to GPU tensors directly
    rf_code = torch.as_tensor(rf_series.cat.codes.to_cupy(), dtype=torch.int32, device='cuda')
    ls_code = torch.as_tensor(ls_series.cat.codes.to_cupy(), dtype=torch.int32, device='cuda')
    qty = torch.as_tensor(df["l_quantity"].to_cupy(), dtype=torch.float64, device='cuda')
    price = torch.as_tensor(df["l_extendedprice"].to_cupy(), dtype=torch.float64, device='cuda')
    disc = torch.as_tensor(df["l_discount"].to_cupy(), dtype=torch.float64, device='cuda')
    tax = torch.as_tensor(df["l_tax"].to_cupy(), dtype=torch.float64, device='cuda')
    shipdate_days = torch.as_tensor(
        ((df["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy(),
        dtype=torch.int32, device='cuda'
    )

    # Allocate output buffers
    out_rf = torch.empty(n, dtype=torch.int64, device='cuda')
    out_ls = torch.empty(n, dtype=torch.int64, device='cuda')
    out_qty = torch.empty(n, dtype=torch.float64, device='cuda')
    out_price = torch.empty(n, dtype=torch.float64, device='cuda')
    out_disc_price = torch.empty(n, dtype=torch.float64, device='cuda')
    out_charge = torch.empty(n, dtype=torch.float64, device='cuda')
    out_disc = torch.empty(n, dtype=torch.float64, device='cuda')
    out_idx = torch.empty(n, dtype=torch.int64, device='cuda')

    # Launch CUDA filter kernel
    ext = _load_cuda()
    ext.launch_q1_filter(
        rf_code, ls_code, qty, price, disc, tax, shipdate_days,
        shipdate_hi_days, out_rf, out_ls, out_qty, out_price,
        out_disc_price, out_charge, out_disc, out_idx
    )

    # Use PyTorch to extract non-zero indices and gather
    mask = out_idx.bool()
    rf = out_rf[mask]
    ls = out_ls[mask]
    qty_f = out_qty[mask]
    price_f = out_price[mask]
    disc_price_f = out_disc_price[mask]
    charge_f = out_charge[mask]
    disc_f = out_disc[mask]

    # Group-by with PyTorch scatter_add
    group_key = rf * 256 + ls
    unique_keys, inverse = torch.unique(group_key, return_inverse=True)
    n_groups = unique_keys.shape[0]

    sum_qty = torch.zeros(n_groups, dtype=torch.float64, device='cuda')
    sum_base_price = torch.zeros(n_groups, dtype=torch.float64, device='cuda')
    sum_disc_price = torch.zeros(n_groups, dtype=torch.float64, device='cuda')
    sum_charge = torch.zeros(n_groups, dtype=torch.float64, device='cuda')
    sum_disc = torch.zeros(n_groups, dtype=torch.float64, device='cuda')
    count_order = torch.zeros(n_groups, dtype=torch.int64, device='cuda')

    sum_qty.scatter_add_(0, inverse, qty_f)
    sum_base_price.scatter_add_(0, inverse, price_f)
    sum_disc_price.scatter_add_(0, inverse, disc_price_f)
    sum_charge.scatter_add_(0, inverse, charge_f)
    sum_disc.scatter_add_(0, inverse, disc_f)
    count_order.scatter_add_(0, inverse, torch.ones_like(inverse, dtype=torch.int64))

    avg_qty = sum_qty / count_order.to(torch.float64)
    avg_price = sum_base_price / count_order.to(torch.float64)
    avg_disc = sum_disc / count_order.to(torch.float64)

    rf_out = (unique_keys // 256)
    ls_out = (unique_keys % 256)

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

    # Convert back to strings using unique lists
    rf_vals = rf_out.cpu().tolist()
    ls_vals = ls_out.cpu().tolist()
    rf_strs = [rf_cats[i] for i in rf_vals]
    ls_strs = [ls_cats[i] for i in ls_vals]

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
