import os
import tempfile
from typing import Any

import cudf
import pandas as pd
import torch
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

#include <algorithm>
#include <cstdint>
#include <vector>

#define BLOCK_SIZE 256
#define MAX_GROUPS 1024

__global__ void q1_aggregate_kernel(
    const int32_t* __restrict__ returnflag,
    const int32_t* __restrict__ linestatus,
    const double* __restrict__ quantity,
    const double* __restrict__ extendedprice,
    const double* __restrict__ discount,
    const double* __restrict__ tax,
    const int32_t* __restrict__ shipdate_days,
    const int32_t shipdate_hi_days,
    const int32_t group_limit,
    double* __restrict__ out_sum_qty,
    double* __restrict__ out_sum_base_price,
    double* __restrict__ out_sum_disc_price,
    double* __restrict__ out_sum_charge,
    double* __restrict__ out_sum_disc,
    unsigned long long* __restrict__ out_count,
    const int64_t n
) {
    __shared__ double sh_sum_qty[MAX_GROUPS];
    __shared__ double sh_sum_base_price[MAX_GROUPS];
    __shared__ double sh_sum_disc_price[MAX_GROUPS];
    __shared__ double sh_sum_charge[MAX_GROUPS];
    __shared__ double sh_sum_disc[MAX_GROUPS];
    __shared__ unsigned long long sh_count[MAX_GROUPS];

    const int tid = threadIdx.x;

    for (int k = tid; k < group_limit; k += blockDim.x) {
        sh_sum_qty[k] = 0.0;
        sh_sum_base_price[k] = 0.0;
        sh_sum_disc_price[k] = 0.0;
        sh_sum_charge[k] = 0.0;
        sh_sum_disc[k] = 0.0;
        sh_count[k] = 0ULL;
    }
    __syncthreads();

    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;
    if (idx < n) {
        const int32_t sd = shipdate_days[idx];
        if (sd <= shipdate_hi_days) {
            const int32_t rf = returnflag[idx];
            const int32_t ls = linestatus[idx];
            const int32_t key = rf * 256 + ls;

            if (key >= 0 && key < group_limit) {
                const double qty = quantity[idx];
                const double price = extendedprice[idx];
                const double disc = discount[idx];
                const double tx = tax[idx];
                const double disc_price = price * (1.0 - disc);
                const double charge = disc_price * (1.0 + tx);

                atomicAdd(&sh_sum_qty[key], qty);
                atomicAdd(&sh_sum_base_price[key], price);
                atomicAdd(&sh_sum_disc_price[key], disc_price);
                atomicAdd(&sh_sum_charge[key], charge);
                atomicAdd(&sh_sum_disc[key], disc);
                atomicAdd(&sh_count[key], 1ULL);
            }
        }
    }
    __syncthreads();

    for (int k = tid; k < group_limit; k += blockDim.x) {
        const unsigned long long c = sh_count[k];
        if (c != 0ULL) {
            atomicAdd(&out_sum_qty[k], sh_sum_qty[k]);
            atomicAdd(&out_sum_base_price[k], sh_sum_base_price[k]);
            atomicAdd(&out_sum_disc_price[k], sh_sum_disc_price[k]);
            atomicAdd(&out_sum_charge[k], sh_sum_charge[k]);
            atomicAdd(&out_sum_disc[k], sh_sum_disc[k]);
            atomicAdd(&out_count[k], c);
        }
    }
}

std::vector<torch::Tensor> q1_launcher(
    torch::Tensor returnflag,
    torch::Tensor linestatus,
    torch::Tensor quantity,
    torch::Tensor extendedprice,
    torch::Tensor discount,
    torch::Tensor tax,
    torch::Tensor shipdate_days,
    int32_t shipdate_hi_days,
    int32_t group_limit
) {
    TORCH_CHECK(returnflag.is_cuda(), "returnflag must be a CUDA tensor");
    TORCH_CHECK(linestatus.is_cuda(), "linestatus must be a CUDA tensor");
    TORCH_CHECK(quantity.is_cuda(), "quantity must be a CUDA tensor");
    TORCH_CHECK(extendedprice.is_cuda(), "extendedprice must be a CUDA tensor");
    TORCH_CHECK(discount.is_cuda(), "discount must be a CUDA tensor");
    TORCH_CHECK(tax.is_cuda(), "tax must be a CUDA tensor");
    TORCH_CHECK(shipdate_days.is_cuda(), "shipdate_days must be a CUDA tensor");

    TORCH_CHECK(returnflag.scalar_type() == torch::kInt32, "returnflag must be int32");
    TORCH_CHECK(linestatus.scalar_type() == torch::kInt32, "linestatus must be int32");
    TORCH_CHECK(shipdate_days.scalar_type() == torch::kInt32, "shipdate_days must be int32");
    TORCH_CHECK(quantity.scalar_type() == torch::kFloat64, "quantity must be float64");
    TORCH_CHECK(extendedprice.scalar_type() == torch::kFloat64, "extendedprice must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(tax.scalar_type() == torch::kFloat64, "tax must be float64");

    returnflag = returnflag.contiguous();
    linestatus = linestatus.contiguous();
    quantity = quantity.contiguous();
    extendedprice = extendedprice.contiguous();
    discount = discount.contiguous();
    tax = tax.contiguous();
    shipdate_days = shipdate_days.contiguous();

    const int64_t n = quantity.numel();
    TORCH_CHECK(returnflag.numel() == n, "returnflag length mismatch");
    TORCH_CHECK(linestatus.numel() == n, "linestatus length mismatch");
    TORCH_CHECK(extendedprice.numel() == n, "extendedprice length mismatch");
    TORCH_CHECK(discount.numel() == n, "discount length mismatch");
    TORCH_CHECK(tax.numel() == n, "tax length mismatch");
    TORCH_CHECK(shipdate_days.numel() == n, "shipdate_days length mismatch");

    group_limit = std::max<int32_t>(1, std::min<int32_t>(group_limit, MAX_GROUPS));

    auto dopt = quantity.options().dtype(torch::kFloat64);
    auto iopt = returnflag.options().dtype(torch::kInt64);

    torch::Tensor sum_qty = torch::zeros({MAX_GROUPS}, dopt);
    torch::Tensor sum_base_price = torch::zeros({MAX_GROUPS}, dopt);
    torch::Tensor sum_disc_price = torch::zeros({MAX_GROUPS}, dopt);
    torch::Tensor sum_charge = torch::zeros({MAX_GROUPS}, dopt);
    torch::Tensor sum_disc = torch::zeros({MAX_GROUPS}, dopt);
    torch::Tensor count = torch::zeros({MAX_GROUPS}, iopt);

    if (n > 0) {
        const int blocks = static_cast<int>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
        q1_aggregate_kernel<<<blocks, BLOCK_SIZE, 0, at::cuda::getCurrentCUDAStream()>>>(
            returnflag.data_ptr<int32_t>(),
            linestatus.data_ptr<int32_t>(),
            quantity.data_ptr<double>(),
            extendedprice.data_ptr<double>(),
            discount.data_ptr<double>(),
            tax.data_ptr<double>(),
            shipdate_days.data_ptr<int32_t>(),
            shipdate_hi_days,
            group_limit,
            sum_qty.data_ptr<double>(),
            sum_base_price.data_ptr<double>(),
            sum_disc_price.data_ptr<double>(),
            sum_charge.data_ptr<double>(),
            sum_disc.data_ptr<double>(),
            reinterpret_cast<unsigned long long*>(count.data_ptr<int64_t>()),
            n
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return {sum_qty, sum_base_price, sum_disc_price, sum_charge, sum_disc, count};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q1_launcher", &q1_launcher, "TPC-H Q1 fused filter/project/group aggregate (CUDA)");
}
'''


def _load_cuda() -> Any:
    """Compile the CUDA extension from the in-module source string.

    The hot aggregation kernel is hand-written CUDA and is JIT-compiled once via
    torch.utils.cpp_extension.load.  Keeping all device work in a fused CUDA
    kernel avoids the reference plan's large filtered temporaries, unique, and
    scatter-add passes.
    """
    tmpdir = tempfile.mkdtemp(prefix="q1_cuda_")
    cu_path = os.path.join(tmpdir, "_q1_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)

    return load(
        name="q1_pricing_summary_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


_EXT: Any = _load_cuda()


def _query_core(
    l_returnflag_code: torch.Tensor,
    l_linestatus_code: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_tax: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    shipdate_hi_days: int,
    group_limit: int = 1024,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Run the Q1 numeric hot path on GPU with a fused CUDA aggregation kernel.

    CUDA performs the bulk scan, date predicate, expression projection, and
    per-group sums/counts in one pass over lineitem.  Python/PyTorch only
    compacts the tiny fixed group output, computes averages, and decodes sorted
    category-code keys.  This is faster for the memory-bound Q1 scan because it
    avoids materializing filtered columns and avoids multiple eager scatter
    passes over tens of millions of rows.
    """
    (
        sum_qty_full,
        sum_base_price_full,
        sum_disc_price_full,
        sum_charge_full,
        sum_disc_full,
        count_full,
    ) = _EXT.q1_launcher(
        l_returnflag_code,
        l_linestatus_code,
        l_quantity,
        l_extendedprice,
        l_discount,
        l_tax,
        l_shipdate_days,
        int(shipdate_hi_days),
        int(group_limit),
    )

    keys = torch.nonzero(count_full > 0, as_tuple=False).flatten().to(torch.int64)

    sum_qty = sum_qty_full[keys]
    sum_base_price = sum_base_price_full[keys]
    sum_disc_price = sum_disc_price_full[keys]
    sum_charge = sum_charge_full[keys]
    sum_disc = sum_disc_full[keys]
    count_order = count_full[keys].to(torch.int64)

    count_f = count_order.to(torch.float64)
    avg_qty = sum_qty / count_f
    avg_price = sum_base_price / count_f
    avg_disc = sum_disc / count_f

    rf_out = torch.div(keys, 256, rounding_mode="floor").to(torch.int64)
    ls_out = (keys % 256).to(torch.int64)

    return (
        rf_out,
        ls_out,
        sum_qty,
        sum_base_price,
        sum_disc_price,
        sum_charge,
        avg_qty,
        avg_price,
        avg_disc,
        count_order,
    )


def run_query(tables: dict[str, cudf.DataFrame], shipdate_hi: str = "1998-09-02") -> cudf.DataFrame:
    """
    SQL:
        SELECT
            l_returnflag,
            l_linestatus,
            sum(l_quantity) AS sum_qty,
            sum(l_extendedprice) AS sum_base_price,
            sum(l_extendedprice * (1 - l_discount)) AS sum_disc_price,
            sum(l_extendedprice * (1 - l_discount) * (1 + l_tax)) AS sum_charge,
            avg(l_quantity) AS avg_qty,
            avg(l_extendedprice) AS avg_price,
            avg(l_discount) AS avg_disc,
            count(*) AS count_order
        FROM lineitem
        WHERE l_shipdate <= CAST('1998-09-02' AS date)
        GROUP BY l_returnflag, l_linestatus
        ORDER BY l_returnflag, l_linestatus;

    Description:
        TPC-H Q1 pricing summary report.  cuDF prepares string category codes
        and converts ship dates to int32 epoch days.  The bulk numeric hot path
        runs in a fused hand-written CUDA kernel: coalesced scan, date filter,
        expression projection, and small fixed-key aggregation happen in one GPU
        pass with shared-memory per-block accumulators and one global atomic per
        populated group per block.  This reduces HBM traffic and temporary
        tensors versus the reference PyTorch mask/unique/scatter pipeline.

    Params:
        tables: Mapping containing the cuDF DataFrame "lineitem".
        shipdate_hi: Inclusive upper-bound ship date string.
    """
    df_lineitem = tables["lineitem"]
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    rf_series = df_lineitem["l_returnflag"].astype("str")
    ls_series = df_lineitem["l_linestatus"].astype("str")

    rf_codes = rf_series.astype("category")
    ls_codes = ls_series.astype("category")
    rf_categories = rf_codes.cat.categories.to_pandas().tolist()
    ls_categories = ls_codes.cat.categories.to_pandas().tolist()

    l_returnflag_code_t = torch.as_tensor(rf_codes.cat.codes.astype("int32").to_cupy(), dtype=torch.int32)
    l_linestatus_code_t = torch.as_tensor(ls_codes.cat.codes.astype("int32").to_cupy(), dtype=torch.int32)

    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    l_extendedprice_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_discount_t = torch.as_tensor(df_lineitem["l_discount"].to_cupy(), dtype=torch.float64)
    l_tax_t = torch.as_tensor(df_lineitem["l_tax"].to_cupy(), dtype=torch.float64)
    l_shipdate_days_t = torch.as_tensor(
        ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy(),
        dtype=torch.int32,
    )

    group_limit = min(1024, max(1, (len(rf_categories) - 1) * 256 + len(ls_categories)))

    (
        rf_out,
        ls_out,
        sum_qty,
        sum_base_price,
        sum_disc_price,
        sum_charge,
        avg_qty,
        avg_price,
        avg_disc,
        count_order,
    ) = _query_core(
        l_returnflag_code_t,
        l_linestatus_code_t,
        l_quantity_t,
        l_extendedprice_t,
        l_discount_t,
        l_tax_t,
        l_shipdate_days_t,
        shipdate_hi_days,
        group_limit,
    )

    rf_out_host = rf_out.cpu().tolist()
    ls_out_host = ls_out.cpu().tolist()
    rf_strs = [rf_categories[int(i)] for i in rf_out_host]
    ls_strs = [ls_categories[int(i)] for i in ls_out_host]

    return cudf.DataFrame(
        {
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
        }
    )
