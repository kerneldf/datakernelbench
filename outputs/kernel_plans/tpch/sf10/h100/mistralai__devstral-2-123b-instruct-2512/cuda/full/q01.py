import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda/atomic>

#define BLOCK_SIZE 1024
#define MAX_GROUPS 256

__global__ void q1_kernel(
    const int32_t* __restrict__ rf,
    const int32_t* __restrict__ ls,
    const double* __restrict__ qty,
    const double* __restrict__ price,
    const double* __restrict__ disc,
    const double* __restrict__ tax,
    const int32_t* __restrict__ shipdate,
    int32_t date_hi,
    double* __restrict__ sum_qty_out,
    double* __restrict__ sum_base_price_out,
    double* __restrict__ sum_disc_price_out,
    double* __restrict__ sum_charge_out,
    double* __restrict__ sum_disc_out,
    int64_t* __restrict__ count_out,
    int64_t n_elements
) {
    __shared__ double sum_qty_shared[MAX_GROUPS];
    __shared__ double sum_base_price_shared[MAX_GROUPS];
    __shared__ double sum_disc_price_shared[MAX_GROUPS];
    __shared__ double sum_charge_shared[MAX_GROUPS];
    __shared__ double sum_disc_shared[MAX_GROUPS];
    __shared__ int64_t count_shared[MAX_GROUPS];
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (threadIdx.x < MAX_GROUPS) {
        sum_qty_shared[threadIdx.x] = 0.0;
        sum_base_price_shared[threadIdx.x] = 0.0;
        sum_disc_price_shared[threadIdx.x] = 0.0;
        sum_charge_shared[threadIdx.x] = 0.0;
        sum_disc_shared[threadIdx.x] = 0.0;
        count_shared[threadIdx.x] = 0;
    }
    __syncthreads();

    if (idx < n_elements) {
        bool keep = shipdate[idx] <= date_hi;
        if (keep) {
            int32_t g = rf[idx] * 256 + ls[idx];
            double q = qty[idx];
            double p = price[idx];
            double d = disc[idx];
            double t = tax[idx];
            double disc_price = p * (1.0 - d);
            double charge = disc_price * (1.0 + t);

            cuda::atomic_ref<double, cuda::thread_scope_block> sum_qty_ref(sum_qty_shared[g]);
            cuda::atomic_ref<double, cuda::thread_scope_block> sum_base_price_ref(sum_base_price_shared[g]);
            cuda::atomic_ref<double, cuda::thread_scope_block> sum_disc_price_ref(sum_disc_price_shared[g]);
            cuda::atomic_ref<double, cuda::thread_scope_block> sum_charge_ref(sum_charge_shared[g]);
            cuda::atomic_ref<double, cuda::thread_scope_block> sum_disc_ref(sum_disc_shared[g]);
            cuda::atomic_ref<int64_t, cuda::thread_scope_block> count_ref(count_shared[g]);

            sum_qty_ref.fetch_add(q);
            sum_base_price_ref.fetch_add(p);
            sum_disc_price_ref.fetch_add(disc_price);
            sum_charge_ref.fetch_add(charge);
            sum_disc_ref.fetch_add(d);
            count_ref.fetch_add(1);
        }
    }
    __syncthreads();

    if (threadIdx.x < MAX_GROUPS) {
        int64_t g = threadIdx.x;
        if (count_shared[g] > 0) {
            cuda::atomic_ref<double, cuda::thread_scope_device> sum_qty_global(sum_qty_out[g]);
            cuda::atomic_ref<double, cuda::thread_scope_device> sum_base_price_global(sum_base_price_out[g]);
            cuda::atomic_ref<double, cuda::thread_scope_device> sum_disc_price_global(sum_disc_price_out[g]);
            cuda::atomic_ref<double, cuda::thread_scope_device> sum_charge_global(sum_charge_out[g]);
            cuda::atomic_ref<double, cuda::thread_scope_device> sum_disc_global(sum_disc_out[g]);
            cuda::atomic_ref<int64_t, cuda::thread_scope_device> count_global(count_out[g]);

            sum_qty_global.fetch_add(sum_qty_shared[g]);
            sum_base_price_global.fetch_add(sum_base_price_shared[g]);
            sum_disc_price_global.fetch_add(sum_disc_price_shared[g]);
            sum_charge_global.fetch_add(sum_charge_shared[g]);
            sum_disc_global.fetch_add(sum_disc_shared[g]);
            count_global.fetch_add(count_shared[g]);
        }
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q1_launcher", [](
        torch::Tensor rf,
        torch::Tensor ls,
        torch::Tensor qty,
        torch::Tensor price,
        torch::Tensor disc,
        torch::Tensor tax,
        torch::Tensor shipdate,
        int32_t date_hi
    ) {
        TORCH_CHECK(rf.scalar_type() == torch::kInt32);
        TORCH_CHECK(ls.scalar_type() == torch::kInt32);
        TORCH_CHECK(qty.scalar_type() == torch::kFloat64);
        TORCH_CHECK(price.scalar_type() == torch::kFloat64);
        TORCH_CHECK(disc.scalar_type() == torch::kFloat64);
        TORCH_CHECK(tax.scalar_type() == torch::kFloat64);
        TORCH_CHECK(shipdate.scalar_type() == torch::kInt32);
        rf = rf.to(torch::kCUDA).contiguous();
        ls = ls.to(torch::kCUDA).contiguous();
        qty = qty.to(torch::kCUDA).contiguous();
        price = price.to(torch::kCUDA).contiguous();
        disc = disc.to(torch::kCUDA).contiguous();
        tax = tax.to(torch::kCUDA).contiguous();
        shipdate = shipdate.to(torch::kCUDA).contiguous();
        int64_t n = rf.numel();

        auto sum_qty_out = torch::zeros({MAX_GROUPS}, rf.options().dtype(torch::kFloat64));
        auto sum_base_price_out = torch::zeros({MAX_GROUPS}, rf.options().dtype(torch::kFloat64));
        auto sum_disc_price_out = torch::zeros({MAX_GROUPS}, rf.options().dtype(torch::kFloat64));
        auto sum_charge_out = torch::zeros({MAX_GROUPS}, rf.options().dtype(torch::kFloat64));
        auto sum_disc_out = torch::zeros({MAX_GROUPS}, rf.options().dtype(torch::kFloat64));
        auto count_out = torch::zeros({MAX_GROUPS}, rf.options().dtype(torch::kInt64));

        int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
        q1_kernel<<<blocks, BLOCK_SIZE>>>(
            rf.data_ptr<int32_t>(),
            ls.data_ptr<int32_t>(),
            qty.data_ptr<double>(),
            price.data_ptr<double>(),
            disc.data_ptr<double>(),
            tax.data_ptr<double>(),
            shipdate.data_ptr<int32_t>(),
            date_hi,
            sum_qty_out.data_ptr<double>(),
            sum_base_price_out.data_ptr<double>(),
            sum_disc_price_out.data_ptr<double>(),
            sum_charge_out.data_ptr<double>(),
            sum_disc_out.data_ptr<double>(),
            count_out.data_ptr<int64_t>(),
            n
        );
        return std::vector<torch::Tensor>{
            sum_qty_out,
            sum_base_price_out,
            sum_disc_price_out,
            sum_charge_out,
            sum_disc_out,
            count_out
        };
    });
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
        extra_cuda_cflags=["-O3", "-arch=sm_90", "--expt-relaxed-constexpr"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()

def _launch_q1(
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
    results = _EXT.q1_launcher(
        l_returnflag_code,
        l_linestatus_code,
        l_quantity,
        l_extendedprice,
        l_discount,
        l_tax,
        l_shipdate_days,
        shipdate_hi_days,
    )
    sum_qty, sum_base_price, sum_disc_price, sum_charge, sum_disc, count = results
    with torch.no_grad():
        valid = count > 0
        avg_qty = torch.zeros_like(sum_qty)
        avg_price = torch.zeros_like(sum_base_price)
        avg_disc = torch.zeros_like(sum_disc)
        avg_qty[valid] = sum_qty[valid] / count[valid].to(torch.float64)
        avg_price[valid] = sum_base_price[valid] / count[valid].to(torch.float64)
        avg_disc[valid] = sum_disc[valid] / count[valid].to(torch.float64)
        keys = (l_returnflag_code[0] * 256 + l_linestatus_code[0]).to(torch.int32)
        unique_keys, order = torch.sort(torch.unique(keys))
        return (
            (unique_keys // 256).to(torch.int64)[order],
            (unique_keys % 256).to(torch.int64)[order],
            sum_qty[order],
            sum_base_price[order],
            sum_disc_price[order],
            sum_charge[order],
            avg_qty[order],
            avg_price[order],
            avg_disc[order],
            count[order],
        )

def run_query(tables: dict[str, cudf.DataFrame], shipdate_hi: str = "1998-09-02") -> cudf.DataFrame:
    """
    SQL: SELECT l_returnflag, l_linestatus, sum(l_quantity) AS sum_qty, sum(l_extendedprice) AS sum_base_price,
         sum(l_extendedprice * (1 - l_discount)) AS sum_disc_price,
         sum(l_extendedprice * (1 - l_discount) * (1 + l_tax)) AS sum_charge,
         avg(l_quantity) AS avg_qty, avg(l_extendedprice) AS avg_price, avg(l_discount) AS avg_disc,
         count(*) AS count_order FROM lineitem WHERE l_shipdate <= CAST('1998-09-02' AS date)
         GROUP BY l_returnflag, l_linestatus ORDER BY l_returnflag, l_linestatus;
    Description: TPC-H Q1 pricing summary report aggregated by return flag and line status (GPU-accelerated).
     - Filter, project, and reduce in a single fused CUDA kernel for memory-efficient performance.
     - Per-block shared-memory reduction followed by global atomic lets avoid slow per-thread atomics.
     - cuDF remains used for string decoding and result assembly.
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
    ) = _launch_q1(
        l_returnflag_code_t,
        l_linestatus_code_t,
        l_quantity_t,
        l_extendedprice_t,
        l_discount_t,
        l_tax_t,
        l_shipdate_days_t,
        shipdate_hi_days,
    )
    rf_out_host = rf_out.cpu().int().tolist()
    ls_out_host = ls_out.cpu().int().tolist()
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
