import os
import tempfile
from typing import Any

import cudf
import pandas as pd
import torch
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cfloat>
#include <cstdint>
#include <vector>

#define MAP_BLOCK 256
#define AGG_BLOCK 256
#define REDUCE_SIZE 1024

__global__ void init_i64_kernel(
    int64_t* __restrict__ ptr,
    int64_t n,
    int64_t value
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        ptr[idx] = value;
    }
}

__global__ void build_supplier_map_kernel(
    const int64_t* __restrict__ s_suppkey,
    int64_t* __restrict__ key_to_supplier_idx,
    int64_t n_sup,
    int64_t map_size
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_sup) {
        int64_t key = s_suppkey[idx];
        if (key >= 0 && key < map_size) {
            key_to_supplier_idx[key] = idx;
        }
    }
}

__global__ void aggregate_revenue_kernel(
    const int64_t* __restrict__ l_suppkey,
    const double* __restrict__ l_extendedprice,
    const double* __restrict__ l_discount,
    const int32_t* __restrict__ l_shipdate_days,
    const int64_t* __restrict__ key_to_supplier_idx,
    int64_t map_size,
    int32_t date_lo,
    int32_t date_hi,
    double* __restrict__ totals,
    unsigned char* __restrict__ present,
    int64_t n_line
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_line) {
        return;
    }

    int32_t ship_day = l_shipdate_days[idx];
    if (ship_day < date_lo || ship_day >= date_hi) {
        return;
    }

    int64_t key = l_suppkey[idx];
    if (key < 0 || key >= map_size) {
        return;
    }

    int64_t supplier_idx = key_to_supplier_idx[key];
    if (supplier_idx < 0) {
        return;
    }

    double revenue = l_extendedprice[idx] * (1.0 - l_discount[idx]);
    atomicAdd(totals + supplier_idx, revenue);
    present[supplier_idx] = static_cast<unsigned char>(1);
}

__global__ void reduce_present_totals_max_kernel(
    const double* __restrict__ totals,
    const unsigned char* __restrict__ present,
    double* __restrict__ block_max,
    int64_t n
) {
    __shared__ double smem[REDUCE_SIZE];

    int tid = threadIdx.x;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;
    double v = -DBL_MAX;

    if (idx < n && present[idx] != 0) {
        v = totals[idx];
    }

    smem[tid] = v;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            double other = smem[tid + stride];
            if (other > smem[tid]) {
                smem[tid] = other;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        block_max[blockIdx.x] = smem[0];
    }
}

__global__ void reduce_values_max_kernel(
    const double* __restrict__ values,
    double* __restrict__ block_max,
    int64_t n
) {
    __shared__ double smem[REDUCE_SIZE];

    int tid = threadIdx.x;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;
    double v = -DBL_MAX;

    if (idx < n) {
        v = values[idx];
    }

    smem[tid] = v;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            double other = smem[tid + stride];
            if (other > smem[tid]) {
                smem[tid] = other;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        block_max[blockIdx.x] = smem[0];
    }
}

__global__ void select_max_suppliers_kernel(
    const double* __restrict__ totals,
    const unsigned char* __restrict__ present,
    const double* __restrict__ max_value,
    int64_t* __restrict__ out_idx,
    double* __restrict__ out_revenue,
    int64_t* __restrict__ out_count,
    int64_t n_sup
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_sup) {
        return;
    }

    double mx = max_value[0];
    double total = totals[idx];

    if (present[idx] != 0 && total == mx) {
        unsigned long long pos = atomicAdd(
            reinterpret_cast<unsigned long long*>(out_count),
            1ULL
        );
        out_idx[static_cast<int64_t>(pos)] = idx;
        out_revenue[static_cast<int64_t>(pos)] = total;
    }
}

std::vector<torch::Tensor> q15_launcher(
    torch::Tensor l_suppkey,
    torch::Tensor l_extendedprice,
    torch::Tensor l_discount,
    torch::Tensor l_shipdate_days,
    torch::Tensor s_suppkey,
    int32_t date_lo,
    int32_t date_hi,
    int64_t map_size
) {
    TORCH_CHECK(l_suppkey.scalar_type() == torch::kInt64, "l_suppkey must be int64");
    TORCH_CHECK(l_extendedprice.scalar_type() == torch::kFloat64, "l_extendedprice must be float64");
    TORCH_CHECK(l_discount.scalar_type() == torch::kFloat64, "l_discount must be float64");
    TORCH_CHECK(l_shipdate_days.scalar_type() == torch::kInt32, "l_shipdate_days must be int32 epoch days");
    TORCH_CHECK(s_suppkey.scalar_type() == torch::kInt64, "s_suppkey must be int64");
    TORCH_CHECK(map_size > 0, "map_size must be positive");

    if (!l_suppkey.is_cuda()) l_suppkey = l_suppkey.cuda();
    if (!l_extendedprice.is_cuda()) l_extendedprice = l_extendedprice.cuda();
    if (!l_discount.is_cuda()) l_discount = l_discount.cuda();
    if (!l_shipdate_days.is_cuda()) l_shipdate_days = l_shipdate_days.cuda();
    if (!s_suppkey.is_cuda()) s_suppkey = s_suppkey.cuda();

    l_suppkey = l_suppkey.contiguous();
    l_extendedprice = l_extendedprice.contiguous();
    l_discount = l_discount.contiguous();
    l_shipdate_days = l_shipdate_days.contiguous();
    s_suppkey = s_suppkey.contiguous();

    TORCH_CHECK(l_extendedprice.numel() == l_suppkey.numel(), "lineitem columns length mismatch");
    TORCH_CHECK(l_discount.numel() == l_suppkey.numel(), "lineitem columns length mismatch");
    TORCH_CHECK(l_shipdate_days.numel() == l_suppkey.numel(), "lineitem columns length mismatch");

    c10::cuda::CUDAGuard device_guard(l_suppkey.device());

    int64_t n_line = l_suppkey.numel();
    int64_t n_sup = s_suppkey.numel();

    auto i64_opts = s_suppkey.options().dtype(torch::kInt64);
    auto f64_opts = l_extendedprice.options().dtype(torch::kFloat64);
    auto u8_opts = s_suppkey.options().dtype(torch::kUInt8);

    if (n_sup == 0) {
        return {
            torch::empty({0}, i64_opts),
            torch::empty({0}, f64_opts)
        };
    }

    torch::Tensor key_to_supplier_idx = torch::empty({map_size}, i64_opts);
    torch::Tensor totals = torch::zeros({n_sup}, f64_opts);
    torch::Tensor present = torch::zeros({n_sup}, u8_opts);

    int map_blocks = static_cast<int>((map_size + MAP_BLOCK - 1) / MAP_BLOCK);
    init_i64_kernel<<<map_blocks, MAP_BLOCK>>>(
        key_to_supplier_idx.data_ptr<int64_t>(),
        map_size,
        static_cast<int64_t>(-1)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    int sup_blocks_map = static_cast<int>((n_sup + MAP_BLOCK - 1) / MAP_BLOCK);
    build_supplier_map_kernel<<<sup_blocks_map, MAP_BLOCK>>>(
        s_suppkey.data_ptr<int64_t>(),
        key_to_supplier_idx.data_ptr<int64_t>(),
        n_sup,
        map_size
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (n_line > 0) {
        int line_blocks = static_cast<int>((n_line + AGG_BLOCK - 1) / AGG_BLOCK);
        aggregate_revenue_kernel<<<line_blocks, AGG_BLOCK>>>(
            l_suppkey.data_ptr<int64_t>(),
            l_extendedprice.data_ptr<double>(),
            l_discount.data_ptr<double>(),
            l_shipdate_days.data_ptr<int32_t>(),
            key_to_supplier_idx.data_ptr<int64_t>(),
            map_size,
            date_lo,
            date_hi,
            totals.data_ptr<double>(),
            present.data_ptr<unsigned char>(),
            n_line
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    int64_t current_n = n_sup;
    int reduce_blocks = static_cast<int>((current_n + REDUCE_SIZE - 1) / REDUCE_SIZE);
    torch::Tensor current_max = torch::empty({reduce_blocks}, f64_opts);

    reduce_present_totals_max_kernel<<<reduce_blocks, REDUCE_SIZE>>>(
        totals.data_ptr<double>(),
        present.data_ptr<unsigned char>(),
        current_max.data_ptr<double>(),
        current_n
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    current_n = reduce_blocks;
    while (current_n > 1) {
        int next_blocks = static_cast<int>((current_n + REDUCE_SIZE - 1) / REDUCE_SIZE);
        torch::Tensor next_max = torch::empty({next_blocks}, f64_opts);
        reduce_values_max_kernel<<<next_blocks, REDUCE_SIZE>>>(
            current_max.data_ptr<double>(),
            next_max.data_ptr<double>(),
            current_n
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        current_max = next_max;
        current_n = next_blocks;
    }

    torch::Tensor out_idx_full = torch::empty({n_sup}, i64_opts);
    torch::Tensor out_revenue_full = torch::empty({n_sup}, f64_opts);
    torch::Tensor out_count = torch::zeros({1}, i64_opts);

    int sup_blocks_select = static_cast<int>((n_sup + MAP_BLOCK - 1) / MAP_BLOCK);
    select_max_suppliers_kernel<<<sup_blocks_select, MAP_BLOCK>>>(
        totals.data_ptr<double>(),
        present.data_ptr<unsigned char>(),
        current_max.data_ptr<double>(),
        out_idx_full.data_ptr<int64_t>(),
        out_revenue_full.data_ptr<double>(),
        out_count.data_ptr<int64_t>(),
        n_sup
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    int64_t host_count = out_count.cpu().item<int64_t>();

    torch::Tensor out_idx = out_idx_full.narrow(0, 0, host_count).clone();
    torch::Tensor out_revenue = out_revenue_full.narrow(0, 0, host_count).clone();

    return {out_idx, out_revenue};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q15_launcher", &q15_launcher, "TPC-H Q15 fused revenue aggregation and max supplier selection (CUDA)");
}
'''


def _load_cuda() -> Any:
    """Compile the embedded CUDA extension once; all hot-path kernels live in _CUDA_SOURCE."""
    tmpdir = tempfile.mkdtemp(prefix="q15_cuda_")
    cu_path = os.path.join(tmpdir, "_q15_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)

    return load(
        name="q15_cuda_ext",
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
    s_suppkey: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
    map_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Run the Q15 numeric hot path on the GPU with hand-written CUDA.

    The CUDA extension builds a direct supplier-key map, scans lineitem once with
    coalesced reads, filters by int32 epoch-day shipdate, projects revenue in
    registers, atomically accumulates float64 revenue per supplier, reduces the
    supplier totals to the maximum, and emits supplier-table row indices whose
    total equals that maximum. This avoids the reference PyTorch sort,
    searchsorted, boolean compaction, and scatter temporaries over the large
    lineitem table.
    """
    sel_idx_t, sel_rev_t = _EXT.q15_launcher(
        l_suppkey,
        l_extendedprice,
        l_discount,
        l_shipdate_days,
        s_suppkey,
        int(shipdate_lo_days),
        int(shipdate_hi_days),
        int(map_size),
    )
    return sel_idx_t, sel_rev_t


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
        WHERE l_shipdate >= DATE '1996-01-01'
          AND l_shipdate < DATE '1996-04-01'
        GROUP BY l_suppkey
      )
      SELECT s_suppkey, s_name, s_address, s_phone, total_revenue
      FROM supplier, revenue
      WHERE s_suppkey = supplier_no
        AND total_revenue = (SELECT MAX(total_revenue) FROM revenue)
      ORDER BY s_suppkey;

    Description:
      TPC-H Q15. cuDF supplies the input columns and performs the final small
      string gather/sort. The bulk numeric work runs in fused hand-written CUDA:
      a direct supplier-key map is built on GPU, lineitem is scanned once for
      filter/project/aggregate into float64 supplier totals, then CUDA reduces
      those totals to the maximum and selects the winning supplier row indices.
      This is faster for the memory-bound scan because it removes large PyTorch
      masks, compactions, sort/searchsorted work, and multiple intermediate
      tensors from the reference plan.

    Params:
      tables (dict[str, cudf.DataFrame]): cuDF tables containing lineitem and supplier.
      shipdate_lo (str): inclusive lower shipdate bound.
      shipdate_hi (str): exclusive upper shipdate bound.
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
    s_suppkey_t = torch.as_tensor(df_supplier["s_suppkey"].to_cupy(), dtype=torch.int64)

    if len(df_supplier) == 0:
        return cudf.DataFrame(
            {
                "s_suppkey": df_supplier["s_suppkey"].iloc[:0],
                "s_name": df_supplier["s_name"].iloc[:0],
                "s_address": df_supplier["s_address"].iloc[:0],
                "s_phone": df_supplier["s_phone"].iloc[:0],
                "total_revenue": cudf.Series([], dtype="float64"),
            }
        )

    max_suppkey = int(df_supplier["s_suppkey"].max())
    map_size = max(1, max_suppkey + 1)

    sel_idx_t, sel_rev_t = _query_core(
        l_suppkey_t,
        l_price_t,
        l_disc_t,
        l_shipdate_days_t,
        s_suppkey_t,
        shipdate_lo_days,
        shipdate_hi_days,
        map_size,
    )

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

    if len(result) > 1:
        result = result.sort_values("s_suppkey").reset_index(drop=True)

    return result
