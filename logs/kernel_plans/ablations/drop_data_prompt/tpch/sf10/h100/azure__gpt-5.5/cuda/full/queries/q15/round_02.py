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

__global__ void q15_aggregate_kernel(
    const int64_t* __restrict__ l_suppkey,
    const double* __restrict__ l_extendedprice,
    const double* __restrict__ l_discount,
    const int32_t* __restrict__ l_shipdate_days,
    const int64_t* __restrict__ s_suppkey_sorted,
    double* __restrict__ totals,
    bool* __restrict__ present,
    int32_t shipdate_lo_days,
    int32_t shipdate_hi_days,
    int64_t n_lineitem,
    int64_t n_supplier,
    int64_t key_base,
    bool direct_dense
) {
    int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= n_lineitem) {
        return;
    }

    int32_t shipdate = l_shipdate_days[row];
    if (shipdate < shipdate_lo_days || shipdate >= shipdate_hi_days) {
        return;
    }

    int64_t key = l_suppkey[row];
    int64_t found = -1;

    if (direct_dense) {
        int64_t pos = key - key_base;
        if (static_cast<uint64_t>(pos) < static_cast<uint64_t>(n_supplier)) {
            found = pos;
        }
    } else {
        int64_t lo = 0;
        int64_t hi = n_supplier - 1;
        while (lo <= hi) {
            int64_t mid = lo + ((hi - lo) >> 1);
            int64_t probe = s_suppkey_sorted[mid];
            if (probe < key) {
                lo = mid + 1;
            } else if (probe > key) {
                hi = mid - 1;
            } else {
                found = mid;
                break;
            }
        }
    }

    if (found >= 0) {
        double revenue = l_extendedprice[row] * (1.0 - l_discount[row]);
        atomicAdd(&totals[found], revenue);
        present[found] = true;
    }
}

__global__ void q15_present_max_kernel(
    const double* __restrict__ totals,
    const bool* __restrict__ present,
    double* __restrict__ block_max,
    int64_t n_supplier
) {
    __shared__ double scratch[BLOCK_SIZE];

    int tid = threadIdx.x;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;
    double v = -INFINITY;

    if (idx < n_supplier && present[idx]) {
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

std::vector<torch::Tensor> q15_launcher(
    torch::Tensor l_suppkey,
    torch::Tensor l_extendedprice,
    torch::Tensor l_discount,
    torch::Tensor l_shipdate_days,
    torch::Tensor s_suppkey_sorted,
    int32_t shipdate_lo_days,
    int32_t shipdate_hi_days,
    int64_t key_base,
    bool direct_dense
) {
    TORCH_CHECK(l_suppkey.is_cuda(), "l_suppkey must be a CUDA tensor");
    TORCH_CHECK(l_extendedprice.is_cuda(), "l_extendedprice must be a CUDA tensor");
    TORCH_CHECK(l_discount.is_cuda(), "l_discount must be a CUDA tensor");
    TORCH_CHECK(l_shipdate_days.is_cuda(), "l_shipdate_days must be a CUDA tensor");
    TORCH_CHECK(s_suppkey_sorted.is_cuda(), "s_suppkey_sorted must be a CUDA tensor");

    TORCH_CHECK(l_suppkey.scalar_type() == torch::kInt64, "l_suppkey must be int64");
    TORCH_CHECK(l_extendedprice.scalar_type() == torch::kFloat64, "l_extendedprice must be float64");
    TORCH_CHECK(l_discount.scalar_type() == torch::kFloat64, "l_discount must be float64");
    TORCH_CHECK(l_shipdate_days.scalar_type() == torch::kInt32, "l_shipdate_days must be int32 epoch days");
    TORCH_CHECK(s_suppkey_sorted.scalar_type() == torch::kInt64, "s_suppkey_sorted must be int64");

    l_suppkey = l_suppkey.contiguous();
    l_extendedprice = l_extendedprice.contiguous();
    l_discount = l_discount.contiguous();
    l_shipdate_days = l_shipdate_days.contiguous();
    s_suppkey_sorted = s_suppkey_sorted.contiguous();

    int64_t n_lineitem = l_suppkey.numel();
    int64_t n_supplier = s_suppkey_sorted.numel();

    TORCH_CHECK(l_extendedprice.numel() == n_lineitem, "l_extendedprice length mismatch");
    TORCH_CHECK(l_discount.numel() == n_lineitem, "l_discount length mismatch");
    TORCH_CHECK(l_shipdate_days.numel() == n_lineitem, "l_shipdate_days length mismatch");
    TORCH_CHECK(n_supplier > 0, "supplier table must be non-empty");

    auto double_opts = l_extendedprice.options().dtype(torch::kFloat64);
    auto bool_opts = s_suppkey_sorted.options().dtype(torch::kBool);

    torch::Tensor totals = torch::zeros({n_supplier}, double_opts);
    torch::Tensor present = torch::zeros({n_supplier}, bool_opts);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    int blocks_lineitem = static_cast<int>((n_lineitem + BLOCK_SIZE - 1) / BLOCK_SIZE);
    if (blocks_lineitem > 0) {
        q15_aggregate_kernel<<<blocks_lineitem, BLOCK_SIZE, 0, stream>>>(
            l_suppkey.data_ptr<int64_t>(),
            l_extendedprice.data_ptr<double>(),
            l_discount.data_ptr<double>(),
            l_shipdate_days.data_ptr<int32_t>(),
            s_suppkey_sorted.data_ptr<int64_t>(),
            totals.data_ptr<double>(),
            present.data_ptr<bool>(),
            shipdate_lo_days,
            shipdate_hi_days,
            n_lineitem,
            n_supplier,
            key_base,
            direct_dense
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    int64_t n_blocks = (n_supplier + BLOCK_SIZE - 1) / BLOCK_SIZE;
    torch::Tensor cur = torch::empty({n_blocks}, double_opts);

    q15_present_max_kernel<<<static_cast<int>(n_blocks), BLOCK_SIZE, 0, stream>>>(
        totals.data_ptr<double>(),
        present.data_ptr<bool>(),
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

    return {totals, present, cur};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q15_launcher", &q15_launcher, "TPC-H Q15 fused revenue aggregation and max (CUDA)");
}
'''


def _load_cuda() -> Any:
    """Compile the embedded CUDA source used by the GPU hot path."""
    tmpdir = tempfile.mkdtemp(prefix="q15_cuda_")
    cu_path = os.path.join(tmpdir, "_q15_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q15_cuda_ext_v2",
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
    s_suppkey_sorted: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
    key_base: int,
    direct_dense: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Run the numeric filter/project/group-by/max work in CUDA.

    The kernel scans lineitem once, filters by int32 epoch-day shipdate, computes
    float64 revenue in registers, and aggregates directly into supplier totals. For
    normal TPC-H supplier keys, the sorted supplier domain is dense, so the CUDA path
    maps supplier key to accumulator by subtraction instead of doing a per-row
    searchsorted; a binary-search fallback preserves semantics for non-dense domains.
    """
    totals_t, present_t, max_t = _EXT.q15_launcher(
        l_suppkey,
        l_extendedprice,
        l_discount,
        l_shipdate_days,
        s_suppkey_sorted,
        int(shipdate_lo_days),
        int(shipdate_hi_days),
        int(key_base),
        bool(direct_dense),
    )
    return totals_t, present_t, max_t


def _supplier_bounds(df_supplier_sorted: cudf.DataFrame) -> tuple[int, int, bool]:
    """Return first/last sorted supplier keys and whether the sorted unique key domain is dense."""
    n_supplier = len(df_supplier_sorted)
    first_key = int(df_supplier_sorted["s_suppkey"].iloc[0])
    last_key = int(df_supplier_sorted["s_suppkey"].iloc[n_supplier - 1])
    return first_key, last_key, (last_key - first_key + 1 == n_supplier)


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
      TPC-H Q15 — find supplier(s) with maximum revenue in the requested quarter.
      cuDF performs table access, date conversion, supplier ordering, and final string
      column gathering. The hot lineitem scan runs in a handwritten CUDA extension:
      filter, revenue projection, supplier aggregation, and max reduction are fused on
      GPU, avoiding PyTorch mask/gather/searchsorted/scatter temporaries. On dense
      TPC-H supplier domains, CUDA uses direct key-to-bin addressing for a lower-latency
      memory-bound scan, with a binary-search fallback for non-dense supplier keys.

    Params:
      tables (dict[str, cudf.DataFrame]): input tables containing "lineitem" and "supplier".
      shipdate_lo (str): inclusive lower bound shipdate.
      shipdate_hi (str): exclusive upper bound shipdate.
    """
    df_lineitem = tables["lineitem"]
    df_supplier = tables["supplier"]

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    supplier_sorted = df_supplier.sort_values("s_suppkey").reset_index(drop=True)
    key_base, _last_key, direct_dense = _supplier_bounds(supplier_sorted)

    l_suppkey_t = torch.as_tensor(df_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64)
    l_price_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_disc_t = torch.as_tensor(df_lineitem["l_discount"].to_cupy(), dtype=torch.float64)
    l_shipdate_days_t = torch.as_tensor(
        ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy(),
        dtype=torch.int32,
    )
    s_suppkey_t = torch.as_tensor(supplier_sorted["s_suppkey"].to_cupy(), dtype=torch.int64)

    totals_t, present_t, max_t = _query_core(
        l_suppkey_t,
        l_price_t,
        l_disc_t,
        l_shipdate_days_t,
        s_suppkey_t,
        shipdate_lo_days,
        shipdate_hi_days,
        key_base,
        direct_dense,
    )

    totals_s = cudf.Series(totals_t)
    present_s = cudf.Series(present_t)
    max_revenue = float(max_t.item())

    out_mask = present_s & (totals_s == max_revenue)
    supplier_sel = supplier_sorted.loc[out_mask].reset_index(drop=True)
    revenue_sel = totals_s.loc[out_mask].reset_index(drop=True)

    return cudf.DataFrame(
        {
            "s_suppkey": supplier_sel["s_suppkey"],
            "s_name": supplier_sel["s_name"],
            "s_address": supplier_sel["s_address"],
            "s_phone": supplier_sel["s_phone"],
            "total_revenue": revenue_sel,
        }
    )
