import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

MAX_GROUPS = 256 * 256

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <stdint.h>

#define BLOCK_SIZE 1024

__global__ void q1_kernel(
    const int32_t* __restrict__ rf,
    const int32_t* __restrict__ ls,
    const double* __restrict__ qty,
    const double* __restrict__ price,
    const double* __restrict__ discount,
    const double* __restrict__ tax,
    const int32_t* __restrict__ shipdate,
    int32_t shipdate_hi,
    int64_t n,
    double* __restrict__ sum_qty,
    double* __restrict__ sum_base_price,
    double* __restrict__ sum_disc_price,
    double* __restrict__ sum_charge,
    double* __restrict__ sum_disc,
    int64_t* __restrict__ count
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    if (shipdate[idx] > shipdate_hi) return;

    int group = rf[idx] * 256 + ls[idx];

    double q = qty[idx];
    double p = price[idx];
    double d = discount[idx];
    double t = tax[idx];
    double disc_price = p * (1.0 - d);
    double charge = disc_price * (1.0 + t);

    atomicAdd(&sum_qty[group], q);
    atomicAdd(&sum_base_price[group], p);
    atomicAdd(&sum_disc_price[group], disc_price);
    atomicAdd(&sum_charge[group], charge);
    atomicAdd(&sum_disc[group], d);
    atomicAdd(count + group, (int64_t)1);
}

void q1_launcher(
    torch::Tensor rf,
    torch::Tensor ls,
    torch::Tensor qty,
    torch::Tensor price,
    torch::Tensor discount,
    torch::Tensor tax,
    torch::Tensor shipdate,
    int32_t shipdate_hi,
    torch::Tensor sum_qty,
    torch::Tensor sum_base_price,
    torch::Tensor sum_disc_price,
    torch::Tensor sum_charge,
    torch::Tensor sum_disc,
    torch::Tensor count
) {
    TORCH_CHECK(rf.scalar_type() == torch::kInt32, "rf must be int32");
    TORCH_CHECK(ls.scalar_type() == torch::kInt32, "ls must be int32");
    TORCH_CHECK(qty.scalar_type() == torch::kFloat64, "qty must be float64");
    TORCH_CHECK(price.scalar_type() == torch::kFloat64, "price must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(tax.scalar_type() == torch::kFloat64, "tax must be float64");
    TORCH_CHECK(shipdate.scalar_type() == torch::kInt32, "shipdate must be int32");
    TORCH_CHECK(sum_qty.scalar_type() == torch::kFloat64);
    TORCH_CHECK(sum_base_price.scalar_type() == torch::kFloat64);
    TORCH_CHECK(sum_disc_price.scalar_type() == torch::kFloat64);
    TORCH_CHECK(sum_charge.scalar_type() == torch::kFloat64);
    TORCH_CHECK(sum_disc.scalar_type() == torch::kFloat64);
    TORCH_CHECK(count.scalar_type() == torch::kInt64);

    rf = rf.contiguous().cuda();
    ls = ls.contiguous().cuda();
    qty = qty.contiguous().cuda();
    price = price.contiguous().cuda();
    discount = discount.contiguous().cuda();
    tax = tax.contiguous().cuda();
    shipdate = shipdate.contiguous().cuda();
    sum_qty = sum_qty.contiguous().cuda();
    sum_base_price = sum_base_price.contiguous().cuda();
    sum_disc_price = sum_disc_price.contiguous().cuda();
    sum_charge = sum_charge.contiguous().cuda();
    sum_disc = sum_disc.contiguous().cuda();
    count = count.contiguous().cuda();

    int64_t n = rf.numel();
    int grid_size = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;

    q1_kernel<<<grid_size, BLOCK_SIZE>>>(
        rf.data_ptr<int32_t>(),
        ls.data_ptr<int32_t>(),
        qty.data_ptr<double>(),
        price.data_ptr<double>(),
        discount.data_ptr<double>(),
        tax.data_ptr<double>(),
        shipdate.data_ptr<int32_t>(),
        shipdate_hi,
        n,
        sum_qty.data_ptr<double>(),
        sum_base_price.data_ptr<double>(),
        sum_disc_price.data_ptr<double>(),
        sum_charge.data_ptr<double>(),
        sum_disc.data_ptr<double>(),
        count.data_ptr<int64_t>()
    );

    cudaDeviceSynchronize();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q1_launcher", &q1_launcher, "TPC-H Q1 fused CUDA kernel");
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
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()


def run_query(tables: dict[str, cudf.DataFrame], shipdate_hi: str = "1998-09-02") -> cudf.DataFrame:
    """
    SQL: SELECT l_returnflag, l_linestatus, sum(l_quantity) AS sum_qty,
         sum(l_extendedprice) AS sum_base_price,
         sum(l_extendedprice * (1 - l_discount)) AS sum_disc_price,
         sum(l_extendedprice * (1 - l_discount) * (1 + l_tax)) AS sum_charge,
         avg(l_quantity) AS avg_qty, avg(l_extendedprice) AS avg_price,
         avg(l_discount) AS avg_disc, count(*) AS count_order
         FROM lineitem WHERE l_shipdate <= CAST('1998-09-02' AS date)
         GROUP BY l_returnflag, l_linestatus ORDER BY l_returnflag, l_linestatus;
    Description: TPC-H Q1 pricing summary report. Uses fused CUDA kernel for
        filter + project + aggregate in a single pass, then CPU for final averages.
    Params: shipdate_hi (str): upper-bound ship date filter.
    """
    df_lineitem = tables["lineitem"]
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # Get category codes - use -1 for missing to detect issues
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

    sum_qty = torch.zeros(MAX_GROUPS, dtype=torch.float64)
    sum_base_price = torch.zeros(MAX_GROUPS, dtype=torch.float64)
    sum_disc_price = torch.zeros(MAX_GROUPS, dtype=torch.float64)
    sum_charge = torch.zeros(MAX_GROUPS, dtype=torch.float64)
    sum_disc = torch.zeros(MAX_GROUPS, dtype=torch.float64)
    count_order = torch.zeros(MAX_GROUPS, dtype=torch.int64)

    _EXT.q1_launcher(
        l_returnflag_code_t,
        l_linestatus_code_t,
        l_quantity_t,
        l_extendedprice_t,
        l_discount_t,
        l_tax_t,
        l_shipdate_days_t,
        shipdate_hi_days,
        sum_qty,
        sum_base_price,
        sum_disc_price,
        sum_charge,
        sum_disc,
        count_order,
    )

    # Move results back to CPU for processing
    sum_qty_cpu = sum_qty.cpu()
    sum_base_price_cpu = sum_base_price.cpu()
    sum_disc_price_cpu = sum_disc_price.cpu()
    sum_charge_cpu = sum_charge.cpu()
    sum_disc_cpu = sum_disc.cpu()
    count_order_cpu = count_order.cpu()

    mask = count_order_cpu > 0
    indices = torch.nonzero(mask, as_tuple=False).squeeze()
    
    if indices.numel() == 0:
        return cudf.DataFrame({
            "l_returnflag": cudf.Series([], dtype="object"),
            "l_linestatus": cudf.Series([], dtype="object"),
            "sum_qty": cudf.Series([], dtype=np.float64),
            "sum_base_price": cudf.Series([], dtype=np.float64),
            "sum_disc_price": cudf.Series([], dtype=np.float64),
            "sum_charge": cudf.Series([], dtype=np.float64),
            "avg_qty": cudf.Series([], dtype=np.float64),
            "avg_price": cudf.Series([], dtype=np.float64),
            "avg_disc": cudf.Series([], dtype=np.float64),
            "count_order": cudf.Series([], dtype=np.int64),
        })
    
    if indices.dim() == 0:
        indices = indices.unsqueeze(0)
    
    rf_out = (indices // 256).long()
    ls_out = (indices % 256).long()
    sum_qty_out = sum_qty_cpu[indices]
    sum_base_price_out = sum_base_price_cpu[indices]
    sum_disc_price_out = sum_disc_price_cpu[indices]
    sum_charge_out = sum_charge_cpu[indices]
    sum_disc_out = sum_disc_cpu[indices]
    count_order_out = count_order_cpu[indices]
    count_f = count_order_out.to(torch.float64)
    avg_qty_out = sum_qty_out / count_f
    avg_price_out = sum_base_price_out / count_f
    avg_disc_out = sum_disc_out / count_f

    order = torch.argsort(rf_out * 256 + ls_out)

    rf_out_host = rf_out[order].tolist()
    ls_out_host = ls_out[order].tolist()
    rf_strs = [rf_categories[i] for i in rf_out_host]
    ls_strs = [ls_categories[i] for i in ls_out_host]

    return cudf.DataFrame({
        "l_returnflag": cudf.Series(rf_strs),
        "l_linestatus": cudf.Series(ls_strs),
        "sum_qty": sum_qty_out[order],
        "sum_base_price": sum_base_price_out[order],
        "sum_disc_price": sum_disc_price_out[order],
        "sum_charge": sum_charge_out[order],
        "avg_qty": avg_qty_out[order],
        "avg_price": avg_price_out[order],
        "avg_disc": avg_disc_out[order],
        "count_order": count_order_out[order],
    })
