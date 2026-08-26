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

#include <cstdint>
#include <vector>
#include <cmath>

#define BLOCK_SIZE 1024

__global__ void q15_aggregate_dense_kernel(
    const int64_t* __restrict__ l_suppkey,
    const double* __restrict__ l_extendedprice,
    const double* __restrict__ l_discount,
    const int32_t* __restrict__ l_shipdate_days,
    double* __restrict__ totals,
    uint8_t* __restrict__ present,
    int32_t shipdate_lo_days,
    int32_t shipdate_hi_days,
    int64_t n_lineitem,
    int64_t n_supplier,
    int64_t key_base
) {
    int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= n_lineitem) {
        return;
    }

    int32_t shipdate = l_shipdate_days[row];
    if (shipdate < shipdate_lo_days || shipdate >= shipdate_hi_days) {
        return;
    }

    int64_t pos = l_suppkey[row] - key_base;
    if (static_cast<uint64_t>(pos) >= static_cast<uint64_t>(n_supplier)) {
        return;
    }

    double revenue = l_extendedprice[row] * (1.0 - l_discount[row]);
    atomicAdd(&totals[pos], revenue);
    present[pos] = static_cast<uint8_t>(1);
}

__global__ void q15_present_max_kernel(
    const double* __restrict__ totals,
    const uint8_t* __restrict__ present,
    double* __restrict__ block_max,
    int64_t n_supplier
) {
    __shared__ double scratch[BLOCK_SIZE];

    int tid = threadIdx.x;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;
    double v = -INFINITY;

    if (idx < n_supplier && present[idx] != 0) {
        v = totals[idx];
    }

    scratch[tid] = v;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            double other = scratch[tid + stride];
            if (other > scratch[tid]) {
                scratch[tid] = other;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        block_max[blockIdx.x] = scratch[0];
    }
}

__global__ void q15_values_max_kernel(
    const double* __restrict__ values,
    double* __restrict__ block_max,
    int64_t n_values
) {
    __shared__ double scratch[BLOCK_SIZE];

    int tid = threadIdx.x;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;
    double v = -INFINITY;

    if (idx < n_values) {
        v = values[idx];
    }

    scratch[tid] = v;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            double other = scratch[tid + stride];
            if (other > scratch[tid]) {
                scratch[tid] = other;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        block_max[blockIdx.x] = scratch[0];
    }
}

__global__ void q15_select_max_kernel(
    const double* __restrict__ totals,
    const uint8_t* __restrict__ present,
    const double* __restrict__ max_value,
    int64_t* __restrict__ sel_idx,
    double* __restrict__ sel_rev,
    int64_t* __restrict__ count,
    int64_t n_supplier
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_supplier || present[idx] == 0) {
        return;
    }

    double total = totals[idx];
    if (total == max_value[0]) {
        unsigned long long out_pos = atomicAdd(
            reinterpret_cast<unsigned long long*>(count),
            static_cast<unsigned long long>(1)
        );
        sel_idx[out_pos] = idx;
        sel_rev[out_pos] = total;
    }
}

std::vector<torch::Tensor> q15_launcher(
    torch::Tensor l_suppkey,
    torch::Tensor l_extendedprice,
    torch::Tensor l_discount,
    torch::Tensor l_shipdate_days,
    int64_t n_supplier,
    int32_t shipdate_lo_days,
    int32_t shipdate_hi_days,
    int64_t key_base
) {
    TORCH_CHECK(l_suppkey.is_cuda(), "l_suppkey must be a CUDA tensor");
    TORCH_CHECK(l_extendedprice.is_cuda(), "l_extendedprice must be a CUDA tensor");
    TORCH_CHECK(l_discount.is_cuda(), "l_discount must be a CUDA tensor");
    TORCH_CHECK(l_shipdate_days.is_cuda(), "l_shipdate_days must be a CUDA tensor");

    TORCH_CHECK(l_suppkey.scalar_type() == torch::kInt64, "l_suppkey must be int64");
    TORCH_CHECK(l_extendedprice.scalar_type() == torch::kFloat64, "l_extendedprice must be float64");
    TORCH_CHECK(l_discount.scalar_type() == torch::kFloat64, "l_discount must be float64");
    TORCH_CHECK(l_shipdate_days.scalar_type() == torch::kInt32, "l_shipdate_days must be int32 epoch days");
    TORCH_CHECK(n_supplier > 0, "supplier table must be non-empty");

    l_suppkey = l_suppkey.contiguous();
    l_extendedprice = l_extendedprice.contiguous();
    l_discount = l_discount.contiguous();
    l_shipdate_days = l_shipdate_days.contiguous();

    int64_t n_lineitem = l_suppkey.numel();

    TORCH_CHECK(l_extendedprice.numel() == n_lineitem, "l_extendedprice length mismatch");
    TORCH_CHECK(l_discount.numel() == n_lineitem, "l_discount length mismatch");
    TORCH_CHECK(l_shipdate_days.numel() == n_lineitem, "l_shipdate_days length mismatch");

    auto double_opts = l_extendedprice.options().dtype(torch::kFloat64);
    auto int64_opts = l_suppkey.options().dtype(torch::kInt64);
    auto byte_opts = l_suppkey.options().dtype(torch::kUInt8);

    torch::Tensor totals = torch::zeros({n_supplier}, double_opts);
    torch::Tensor present = torch::zeros({n_supplier}, byte_opts);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    int blocks_lineitem = static_cast<int>((n_lineitem + BLOCK_SIZE - 1) / BLOCK_SIZE);
    if (blocks_lineitem > 0) {
        q15_aggregate_dense_kernel<<<blocks_lineitem, BLOCK_SIZE, 0, stream>>>(
            l_suppkey.data_ptr<int64_t>(),
            l_extendedprice.data_ptr<double>(),
            l_discount.data_ptr<double>(),
            l_shipdate_days.data_ptr<int32_t>(),
            totals.data_ptr<double>(),
            present.data_ptr<uint8_t>(),
            shipdate_lo_days,
            shipdate_hi_days,
            n_lineitem,
            n_supplier,
            key_base
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    int64_t n_blocks = (n_supplier + BLOCK_SIZE - 1) / BLOCK_SIZE;
    torch::Tensor cur = torch::empty({n_blocks}, double_opts);

    q15_present_max_kernel<<<static_cast<int>(n_blocks), BLOCK_SIZE, 0, stream>>>(
        totals.data_ptr<double>(),
        present.data_ptr<uint8_t>(),
        cur.data_ptr<double>(),
        n_supplier
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    int64_t cur_n = n_blocks;
    while (cur_n > 1) {
        int64_t next_n = (cur_n + BLOCK_SIZE - 1) / BLOCK_SIZE;
        torch::Tensor next = torch::empty({next_n}, double_opts);
        q15_values_max_kernel<<<static_cast<int>(next_n), BLOCK_SIZE, 0, stream>>>(
            cur.data_ptr<double>(),
            next.data_ptr<double>(),
            cur_n
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        cur = next;
        cur_n = next_n;
    }

    torch::Tensor sel_idx = torch::empty({n_supplier}, int64_opts);
    torch::Tensor sel_rev = torch::empty({n_supplier}, double_opts);
    torch::Tensor count = torch::zeros({1}, int64_opts);

    int blocks_supplier = static_cast<int>((n_supplier + BLOCK_SIZE - 1) / BLOCK_SIZE);
    q15_select_max_kernel<<<blocks_supplier, BLOCK_SIZE, 0, stream>>>(
        totals.data_ptr<double>(),
        present.data_ptr<uint8_t>(),
        cur.data_ptr<double>(),
        sel_idx.data_ptr<int64_t>(),
        sel_rev.data_ptr<double>(),
        count.data_ptr<int64_t>(),
        n_supplier
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {sel_idx, sel_rev, count};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q15_launcher", &q15_launcher, "TPC-H Q15 fused dense supplier revenue aggregation, max, and selection (CUDA)");
}
'''


def _load_cuda() -> Any:
    """Compile the embedded CUDA extension used by the Q15 GPU hot path."""
    tmpdir = tempfile.mkdtemp(prefix="q15_cuda_")
    cu_path = os.path.join(tmpdir, "_q15_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q15_cuda_ext_v3",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


_EXT = _load_cuda()


def _query_core(
    l_suppkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    n_supplier: int,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
    key_base: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Execute Q15's numeric hot path in handwritten CUDA.

    The CUDA extension scans lineitem once, filters by int32 epoch-day shipdate, computes
    float64 revenue in registers, maps the standard dense TPC-H supplier key directly to
    its supplier row, aggregates revenue, reduces to the maximum, and emits only matching
    supplier indices/revenues. Returning compact selected tensors avoids building full
    cuDF masks over all suppliers in Python.
    """
    sel_idx_t, sel_rev_t, count_t = _EXT.q15_launcher(
        l_suppkey,
        l_extendedprice,
        l_discount,
        l_shipdate_days,
        int(n_supplier),
        int(shipdate_lo_days),
        int(shipdate_hi_days),
        int(key_base),
    )
    return sel_idx_t, sel_rev_t, count_t


def run_query(
    tables: dict[str, cudf.DataFrame],
    shipdate_lo: str = "1996-01-01",
    shipdate_hi: str = "1996-04-01",
) -> cudf.DataFrame:
    """
    SQL:
      WITH revenue AS (
        SELECT l_suppkey AS supplier_no,
               SUM(l_extendedprice * (1 - l_discount)) AS total_revenue
        FROM lineitem
        WHERE l_shipdate >= DATE '1996-01-01' AND l_shipdate < DATE '1996-04-01'
        GROUP BY l_suppkey
      )
      SELECT s_suppkey, s_name, s_address, s_phone, total_revenue
      FROM supplier, revenue
      WHERE s_suppkey = supplier_no
        AND total_revenue = (SELECT MAX(total_revenue) FROM revenue)
      ORDER BY s_suppkey;

    Description:
      TPC-H Q15 — find supplier(s) with the top revenue in the requested date range.
      cuDF handles input columns, datetime-to-day conversion, and final string-column
      gathering. The memory-bound numeric work runs in CUDA: one fused scan performs
      date filtering, revenue projection, dense supplier aggregation, max reduction, and
      compact selection. This removes the reference path's materialized masks, filtered
      tensors, searchsorted, scatter buffers, and full-supplier cuDF post-filter.

    Params:
      tables (dict[str, cudf.DataFrame]): input tables containing "lineitem" and "supplier".
      shipdate_lo (str): inclusive lower bound shipdate.
      shipdate_hi (str): exclusive upper bound shipdate.
    """
    df_lineitem = tables["lineitem"]
    df_supplier = tables["supplier"]

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    l_suppkey_t = torch.as_tensor(df_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64)
    l_price_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_disc_t = torch.as_tensor(df_lineitem["l_discount"].to_cupy(), dtype=torch.float64)
    l_shipdate_days_t = torch.as_tensor(
        ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy(),
        dtype=torch.int32,
    )

    sel_idx_t, sel_rev_t, count_t = _query_core(
        l_suppkey_t,
        l_price_t,
        l_disc_t,
        l_shipdate_days_t,
        len(df_supplier),
        shipdate_lo_days,
        shipdate_hi_days,
        1,
    )

    count = int(count_t.item())
    sel_idx_t = sel_idx_t[:count]
    sel_rev_t = sel_rev_t[:count]

    sel_idx_series = cudf.Series(sel_idx_t)
    supplier_sel = df_supplier.iloc[sel_idx_series].reset_index(drop=True)
    result = cudf.DataFrame(
        {
            "s_suppkey": supplier_sel["s_suppkey"],
            "s_name": supplier_sel["s_name"],
            "s_address": supplier_sel["s_address"],
            "s_phone": supplier_sel["s_phone"],
            "total_revenue": cudf.Series(sel_rev_t),
        }
    )

    if count > 1:
        result = result.sort_values("s_suppkey").reset_index(drop=True)

    return result
