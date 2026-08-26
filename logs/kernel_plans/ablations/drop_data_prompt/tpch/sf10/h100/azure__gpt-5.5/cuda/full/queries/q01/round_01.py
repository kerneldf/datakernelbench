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
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <cstdint>
#include <vector>

#define BLOCK_SIZE 1024

__global__ void q1_group_kernel(
    const int32_t* __restrict__ rf_ptr,
    const int32_t* __restrict__ ls_ptr,
    const double* __restrict__ qty_ptr,
    const double* __restrict__ price_ptr,
    const double* __restrict__ disc_ptr,
    const double* __restrict__ tax_ptr,
    const int32_t* __restrict__ shipdate_ptr,
    int32_t shipdate_hi_days,
    int32_t n_ls,
    int32_t n_groups,
    double* __restrict__ sum_qty_out,
    double* __restrict__ sum_base_price_out,
    double* __restrict__ sum_disc_price_out,
    double* __restrict__ sum_charge_out,
    double* __restrict__ sum_disc_out,
    int64_t* __restrict__ count_out,
    int64_t n_elements
) {
    __shared__ double sh_qty[BLOCK_SIZE];
    __shared__ double sh_base[BLOCK_SIZE];
    __shared__ double sh_disc_price[BLOCK_SIZE];
    __shared__ double sh_charge[BLOCK_SIZE];
    __shared__ double sh_disc[BLOCK_SIZE];
    __shared__ int64_t sh_count[BLOCK_SIZE];

    const int tid = threadIdx.x;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;

    int my_group = -1;
    double my_qty = 0.0;
    double my_base = 0.0;
    double my_disc_price = 0.0;
    double my_charge = 0.0;
    double my_disc = 0.0;

    if (idx < n_elements) {
        const int32_t sd = shipdate_ptr[idx];
        if (sd <= shipdate_hi_days) {
            const int32_t rf = rf_ptr[idx];
            const int32_t ls = ls_ptr[idx];
            const int32_t g = rf * n_ls + ls;
            if (rf >= 0 && ls >= 0 && g >= 0 && g < n_groups) {
                const double qty = qty_ptr[idx];
                const double price = price_ptr[idx];
                const double disc = disc_ptr[idx];
                const double tax = tax_ptr[idx];
                const double disc_price = price * (1.0 - disc);
                const double charge = disc_price * (1.0 + tax);

                my_group = g;
                my_qty = qty;
                my_base = price;
                my_disc_price = disc_price;
                my_charge = charge;
                my_disc = disc;
            }
        }
    }

    for (int g = 0; g < n_groups; ++g) {
        const bool match = (my_group == g);

        sh_qty[tid] = match ? my_qty : 0.0;
        sh_base[tid] = match ? my_base : 0.0;
        sh_disc_price[tid] = match ? my_disc_price : 0.0;
        sh_charge[tid] = match ? my_charge : 0.0;
        sh_disc[tid] = match ? my_disc : 0.0;
        sh_count[tid] = match ? static_cast<int64_t>(1) : static_cast<int64_t>(0);

        __syncthreads();

        for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) {
                sh_qty[tid] += sh_qty[tid + stride];
                sh_base[tid] += sh_base[tid + stride];
                sh_disc_price[tid] += sh_disc_price[tid + stride];
                sh_charge[tid] += sh_charge[tid + stride];
                sh_disc[tid] += sh_disc[tid + stride];
                sh_count[tid] += sh_count[tid + stride];
            }
            __syncthreads();
        }

        if (tid == 0 && sh_count[0] != 0) {
            atomicAdd(sum_qty_out + g, sh_qty[0]);
            atomicAdd(sum_base_price_out + g, sh_base[0]);
            atomicAdd(sum_disc_price_out + g, sh_disc_price[0]);
            atomicAdd(sum_charge_out + g, sh_charge[0]);
            atomicAdd(sum_disc_out + g, sh_disc[0]);
            atomicAdd(reinterpret_cast<unsigned long long*>(count_out + g),
                      static_cast<unsigned long long>(sh_count[0]));
        }

        __syncthreads();
    }
}

std::vector<torch::Tensor> q1_launcher(
    torch::Tensor rf,
    torch::Tensor ls,
    torch::Tensor quantity,
    torch::Tensor extendedprice,
    torch::Tensor discount,
    torch::Tensor tax,
    torch::Tensor shipdate_days,
    int32_t shipdate_hi_days,
    int32_t n_rf,
    int32_t n_ls
) {
    TORCH_CHECK(rf.is_cuda(), "l_returnflag codes must be CUDA");
    TORCH_CHECK(ls.is_cuda(), "l_linestatus codes must be CUDA");
    TORCH_CHECK(quantity.is_cuda(), "l_quantity must be CUDA");
    TORCH_CHECK(extendedprice.is_cuda(), "l_extendedprice must be CUDA");
    TORCH_CHECK(discount.is_cuda(), "l_discount must be CUDA");
    TORCH_CHECK(tax.is_cuda(), "l_tax must be CUDA");
    TORCH_CHECK(shipdate_days.is_cuda(), "l_shipdate days must be CUDA");

    TORCH_CHECK(rf.scalar_type() == torch::kInt32, "l_returnflag codes must be int32");
    TORCH_CHECK(ls.scalar_type() == torch::kInt32, "l_linestatus codes must be int32");
    TORCH_CHECK(shipdate_days.scalar_type() == torch::kInt32, "l_shipdate days must be int32");
    TORCH_CHECK(quantity.scalar_type() == torch::kFloat64, "l_quantity must be float64");
    TORCH_CHECK(extendedprice.scalar_type() == torch::kFloat64, "l_extendedprice must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "l_discount must be float64");
    TORCH_CHECK(tax.scalar_type() == torch::kFloat64, "l_tax must be float64");

    const int64_t n = quantity.numel();
    TORCH_CHECK(rf.numel() == n, "rf length mismatch");
    TORCH_CHECK(ls.numel() == n, "ls length mismatch");
    TORCH_CHECK(extendedprice.numel() == n, "extendedprice length mismatch");
    TORCH_CHECK(discount.numel() == n, "discount length mismatch");
    TORCH_CHECK(tax.numel() == n, "tax length mismatch");
    TORCH_CHECK(shipdate_days.numel() == n, "shipdate length mismatch");
    TORCH_CHECK(n_rf >= 0 && n_ls >= 0, "category counts must be non-negative");

    const int32_t n_groups = n_rf * n_ls;
    TORCH_CHECK(n_groups >= 0, "invalid group count");

    const at::cuda::CUDAGuard device_guard(quantity.device());

    rf = rf.contiguous();
    ls = ls.contiguous();
    quantity = quantity.contiguous();
    extendedprice = extendedprice.contiguous();
    discount = discount.contiguous();
    tax = tax.contiguous();
    shipdate_days = shipdate_days.contiguous();

    auto double_opts = quantity.options().dtype(torch::kFloat64);
    auto count_opts = quantity.options().dtype(torch::kInt64);

    torch::Tensor sum_qty = torch::zeros({n_groups}, double_opts);
    torch::Tensor sum_base_price = torch::zeros({n_groups}, double_opts);
    torch::Tensor sum_disc_price = torch::zeros({n_groups}, double_opts);
    torch::Tensor sum_charge = torch::zeros({n_groups}, double_opts);
    torch::Tensor sum_disc = torch::zeros({n_groups}, double_opts);
    torch::Tensor count_order = torch::zeros({n_groups}, count_opts);

    if (n > 0 && n_groups > 0) {
        const int blocks = static_cast<int>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
        q1_group_kernel<<<blocks, BLOCK_SIZE, 0, at::cuda::getCurrentCUDAStream()>>>(
            rf.data_ptr<int32_t>(),
            ls.data_ptr<int32_t>(),
            quantity.data_ptr<double>(),
            extendedprice.data_ptr<double>(),
            discount.data_ptr<double>(),
            tax.data_ptr<double>(),
            shipdate_days.data_ptr<int32_t>(),
            shipdate_hi_days,
            n_ls,
            n_groups,
            sum_qty.data_ptr<double>(),
            sum_base_price.data_ptr<double>(),
            sum_disc_price.data_ptr<double>(),
            sum_charge.data_ptr<double>(),
            sum_disc.data_ptr<double>(),
            count_order.data_ptr<int64_t>(),
            n
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return {sum_qty, sum_base_price, sum_disc_price, sum_charge, sum_disc, count_order};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q1_launcher", &q1_launcher, "TPC-H Q1 fused filter/project/group aggregate (CUDA)");
}
'''


def _load_cuda() -> Any:
    """
    Compile the CUDA extension from the embedded .cu source.

    The compiled device code performs the GPU hot path for TPC-H Q1: a single
    coalesced scan over lineitem columns, filter by ship date, compute projected
    price expressions in registers, and aggregate by the small fixed categorical
    group space. This avoids the reference plan's materialized boolean mask,
    filtered temporary tensors, torch.unique, and multiple scatter_add passes.
    """
    tmpdir = tempfile.mkdtemp(prefix="q1_cuda_")
    cu_path = os.path.join(tmpdir, "_q1_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q1_cuda_ext_h100",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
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
    n_returnflag: int,
    n_linestatus: int,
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
    """
    Run the numeric Q1 hot path on GPU with a hand-written CUDA kernel.

    cuDF/Python prepare category codes and device tensors. CUDA then fuses the
    memory-bound filter, projection, and grouped reductions into one table scan.
    Only tiny post-processing tensors are handled with PyTorch to compact
    non-empty groups and compute averages.
    """
    (
        sum_qty_all,
        sum_base_price_all,
        sum_disc_price_all,
        sum_charge_all,
        sum_disc_all,
        count_order_all,
    ) = _EXT.q1_launcher(
        l_returnflag_code,
        l_linestatus_code,
        l_quantity,
        l_extendedprice,
        l_discount,
        l_tax,
        l_shipdate_days,
        int(shipdate_hi_days),
        int(n_returnflag),
        int(n_linestatus),
    )

    group_idx = torch.nonzero(count_order_all > 0, as_tuple=False).flatten()
    count_order = count_order_all[group_idx]
    count_f = count_order.to(torch.float64)

    sum_qty = sum_qty_all[group_idx]
    sum_base_price = sum_base_price_all[group_idx]
    sum_disc_price = sum_disc_price_all[group_idx]
    sum_charge = sum_charge_all[group_idx]
    sum_disc = sum_disc_all[group_idx]

    avg_qty = sum_qty / count_f
    avg_price = sum_base_price / count_f
    avg_disc = sum_disc / count_f

    rf_out = (group_idx // int(n_linestatus)).to(torch.int64)
    ls_out = (group_idx % int(n_linestatus)).to(torch.int64)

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
        TPC-H Q1 pricing summary report. cuDF is used for table access, date-day
        conversion, and categorical string encoding/decoding. The bulk numeric
        work runs in a fused CUDA kernel: one coalesced pass filters rows,
        computes discounted price and charge in registers, and performs
        per-block grouped reductions before global atomics. This is faster for
        the memory-bound scan than the reference PyTorch plan because it avoids
        filtered column temporaries, torch.unique, and several scatter_add
        passes over the data.

    Params:
        tables: Mapping containing the cuDF DataFrame "lineitem".
        shipdate_hi: Inclusive upper-bound ship date, interpreted as epoch days.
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
        len(rf_categories),
        len(ls_categories),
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
