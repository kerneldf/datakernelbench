import os
import tempfile
from typing import Any

import cudf
import torch
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <cstdint>
#include <vector>

#define BLOCK_SIZE 256

__global__ void q11_mark_suppliers_kernel(
    const int64_t* __restrict__ selected_suppkeys,
    unsigned char* __restrict__ supp_map,
    int64_t n_selected,
    int64_t supp_map_size
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_selected) {
        int64_t key = selected_suppkeys[idx];
        if (key >= 0 && key < supp_map_size) {
            supp_map[key] = static_cast<unsigned char>(1);
        }
    }
}

__global__ void q11_aggregate_kernel(
    const int64_t* __restrict__ ps_partkey,
    const int64_t* __restrict__ ps_suppkey,
    const double* __restrict__ ps_supplycost,
    const int64_t* __restrict__ ps_availqty,
    const unsigned char* __restrict__ supp_map,
    double* __restrict__ group_sums,
    int32_t* __restrict__ group_seen,
    double* __restrict__ total_sum,
    int64_t n_rows,
    int64_t supp_map_size,
    int64_t group_size
) {
    __shared__ double block_total[BLOCK_SIZE];

    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    double my_total = 0.0;

    if (idx < n_rows) {
        int64_t supp = ps_suppkey[idx];

        // The query is memory-bound.  Load only ps_suppkey for every row, then
        // conditionally load partkey/cost/qty for the low-selectivity supplier set.
        if (supp >= 0 && supp < supp_map_size && supp_map[supp] != 0) {
            int64_t part = ps_partkey[idx];
            if (part >= 0 && part < group_size) {
                double v = ps_supplycost[idx] * static_cast<double>(ps_availqty[idx]);
                atomicAdd(&group_sums[part], v);
                atomicExch(&group_seen[part], static_cast<int32_t>(1));
                my_total = v;
            }
        }
    }

    block_total[threadIdx.x] = my_total;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            block_total[threadIdx.x] += block_total[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(total_sum, block_total[0]);
    }
}

std::vector<torch::Tensor> q11_aggregate_launcher(
    torch::Tensor selected_suppkeys,
    torch::Tensor ps_partkey,
    torch::Tensor ps_suppkey,
    torch::Tensor ps_supplycost,
    torch::Tensor ps_availqty,
    int64_t supp_map_size,
    int64_t group_size
) {
    TORCH_CHECK(selected_suppkeys.is_cuda(), "selected_suppkeys must be a CUDA tensor");
    TORCH_CHECK(ps_partkey.is_cuda(), "ps_partkey must be a CUDA tensor");
    TORCH_CHECK(ps_suppkey.is_cuda(), "ps_suppkey must be a CUDA tensor");
    TORCH_CHECK(ps_supplycost.is_cuda(), "ps_supplycost must be a CUDA tensor");
    TORCH_CHECK(ps_availqty.is_cuda(), "ps_availqty must be a CUDA tensor");

    TORCH_CHECK(selected_suppkeys.scalar_type() == torch::kInt64, "selected_suppkeys must be int64");
    TORCH_CHECK(ps_partkey.scalar_type() == torch::kInt64, "ps_partkey must be int64");
    TORCH_CHECK(ps_suppkey.scalar_type() == torch::kInt64, "ps_suppkey must be int64");
    TORCH_CHECK(ps_supplycost.scalar_type() == torch::kFloat64, "ps_supplycost must be float64");
    TORCH_CHECK(ps_availqty.scalar_type() == torch::kInt64, "ps_availqty must be int64");
    TORCH_CHECK(ps_partkey.numel() == ps_suppkey.numel(), "partsupp key columns must have equal length");
    TORCH_CHECK(ps_partkey.numel() == ps_supplycost.numel(), "partsupp cost column length mismatch");
    TORCH_CHECK(ps_partkey.numel() == ps_availqty.numel(), "partsupp qty column length mismatch");
    TORCH_CHECK(supp_map_size > 0, "supp_map_size must be positive");
    TORCH_CHECK(group_size > 0, "group_size must be positive");

    c10::cuda::CUDAGuard device_guard(ps_partkey.device());

    selected_suppkeys = selected_suppkeys.contiguous();
    ps_partkey = ps_partkey.contiguous();
    ps_suppkey = ps_suppkey.contiguous();
    ps_supplycost = ps_supplycost.contiguous();
    ps_availqty = ps_availqty.contiguous();

    auto double_options = ps_supplycost.options().dtype(torch::kFloat64);
    auto byte_options = ps_partkey.options().dtype(torch::kUInt8);
    auto int_options = ps_partkey.options().dtype(torch::kInt32);

    auto supp_map = torch::zeros({supp_map_size}, byte_options);
    auto group_sums = torch::zeros({group_size}, double_options);
    auto group_seen = torch::zeros({group_size}, int_options);
    auto total_sum = torch::zeros({1}, double_options);

    int64_t n_selected = selected_suppkeys.numel();
    int64_t n_rows = ps_partkey.numel();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    if (n_selected > 0) {
        int mark_blocks = static_cast<int>((n_selected + BLOCK_SIZE - 1) / BLOCK_SIZE);
        q11_mark_suppliers_kernel<<<mark_blocks, BLOCK_SIZE, 0, stream>>>(
            selected_suppkeys.data_ptr<int64_t>(),
            supp_map.data_ptr<unsigned char>(),
            n_selected,
            supp_map_size
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
        return {group_sums, total_sum, group_seen};
    }

    if (n_rows > 0) {
        int scan_blocks = static_cast<int>((n_rows + BLOCK_SIZE - 1) / BLOCK_SIZE);
        q11_aggregate_kernel<<<scan_blocks, BLOCK_SIZE, 0, stream>>>(
            ps_partkey.data_ptr<int64_t>(),
            ps_suppkey.data_ptr<int64_t>(),
            ps_supplycost.data_ptr<double>(),
            ps_availqty.data_ptr<int64_t>(),
            supp_map.data_ptr<unsigned char>(),
            group_sums.data_ptr<double>(),
            group_seen.data_ptr<int32_t>(),
            total_sum.data_ptr<double>(),
            n_rows,
            supp_map_size,
            group_size
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return {group_sums, total_sum, group_seen};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q11_aggregate_launcher", &q11_aggregate_launcher, "TPC-H Q11 supplier-filtered dense aggregation (CUDA)");
}
'''


def _load_cuda() -> Any:
    """Compile the CUDA extension once at import time from the embedded .cu source."""
    tmpdir = tempfile.mkdtemp(prefix="q11_cuda_")
    cu_path = os.path.join(tmpdir, "_q11_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)

    return load(
        name="q11_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=["-O3", "-std=c++17", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


_EXT = _load_cuda()


def _empty_result() -> cudf.DataFrame:
    """Create an empty cuDF result with the exact SQL output names and dtypes."""
    return cudf.DataFrame(
        {
            "ps_partkey": cudf.Series([], dtype="int64"),
            "value": cudf.Series([], dtype="float64"),
        }
    )


def _aggregate_q11_cuda(
    selected_suppkeys: torch.Tensor,
    ps_partkey: torch.Tensor,
    ps_suppkey: torch.Tensor,
    ps_supplycost: torch.Tensor,
    ps_availqty: torch.Tensor,
    supp_map_size: int,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Run the bulk Q11 scan on the GPU in hand-written CUDA.

    The CUDA path builds a supplier-membership bitmap, scans partsupp once, loads
    expensive value columns only for matching suppliers, atomically accumulates
    dense per-part sums, and performs one block-reduced atomic add per block for
    the global total.  This avoids the reference materialized partsupp/supplier
    join and avoids torch.unique/scatter_add over the joined rows.
    """
    sums, total, seen = _EXT.q11_aggregate_launcher(
        selected_suppkeys,
        ps_partkey,
        ps_suppkey,
        ps_supplycost,
        ps_availqty,
        int(supp_map_size),
        int(group_size),
    )
    return sums, total, seen


def _query_core(
    selected_suppkeys: torch.Tensor,
    ps_partkey: torch.Tensor,
    ps_suppkey: torch.Tensor,
    ps_supplycost: torch.Tensor,
    ps_availqty: torch.Tensor,
    supp_map_size: int,
    group_size: int,
    threshold_fraction: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Execute Q11 numeric work on GPU tensors.

    CUDA performs the memory-bound join filter, projection, per-part aggregation,
    and total aggregation in one fused scan of partsupp.  The remaining HAVING
    mask and ORDER BY operate on the compact dense group array on GPU with
    PyTorch tensor primitives, which is much smaller than the raw join pipeline.
    """
    sums, total, seen = _aggregate_q11_cuda(
        selected_suppkeys,
        ps_partkey,
        ps_suppkey,
        ps_supplycost,
        ps_availqty,
        supp_map_size,
        group_size,
    )

    threshold = total * float(threshold_fraction)
    mask = (seen != 0) & (sums > threshold)

    keys = torch.nonzero(mask, as_tuple=False).flatten().to(torch.int64)
    values = sums.index_select(0, keys) if keys.numel() else sums[:0]

    if values.numel() > 0:
        order = torch.argsort(values, descending=True)
        keys = keys.index_select(0, order)
        values = values.index_select(0, order)

    return keys, values


def run_query(
    tables: dict[str, cudf.DataFrame],
    nation_name: str = "GERMANY",
    threshold_fraction: float = 0.0001,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT ps_partkey, sum(ps_supplycost * ps_availqty) AS value
        FROM partsupp, supplier, nation
        WHERE ps_suppkey = s_suppkey AND s_nationkey = n_nationkey
          AND n_name = 'GERMANY'
        GROUP BY ps_partkey
        HAVING sum(ps_supplycost * ps_availqty) > (
            SELECT sum(ps_supplycost * ps_availqty) * 0.0001000000
            FROM partsupp, supplier, nation
            WHERE ps_suppkey = s_suppkey AND s_nationkey = n_nationkey
              AND n_name = 'GERMANY')
        ORDER BY value DESC;

    Description:
        TPC-H Q11.  cuDF handles the small string/dimension filtering needed to
        identify suppliers in the requested nation.  The large partsupp hot path
        runs in a fused hand-written CUDA extension: supplier membership test,
        conditional value-column loads, projection, GROUP BY aggregation, and
        global total are computed in one scan.  This is faster than materializing
        the large cuDF join and then using eager torch.unique/scatter_add because
        it reduces temporary data, round trips, and HBM traffic for non-matching
        suppliers.

    Params:
        tables (dict[str, cudf.DataFrame]): Input TPC-H tables, including
            partsupp, supplier, and nation.
        nation_name (str): Nation name filter literal.
        threshold_fraction (float): Fractional threshold used by the HAVING
            subquery.
    """
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]

    if len(df_partsupp) == 0 or len(df_supplier) == 0 or len(df_nation) == 0:
        return _empty_result()

    filtered_nation = df_nation[df_nation["n_name"] == nation_name]
    if len(filtered_nation) == 0:
        return _empty_result()

    selected_supplier_df = df_supplier[
        df_supplier["s_nationkey"].isin(filtered_nation["n_nationkey"])
    ]
    if len(selected_supplier_df) == 0:
        return _empty_result()

    selected_suppkeys = torch.as_tensor(
        selected_supplier_df["s_suppkey"].to_cupy(), dtype=torch.int64
    )
    ps_partkey = torch.as_tensor(df_partsupp["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_suppkey = torch.as_tensor(df_partsupp["ps_suppkey"].to_cupy(), dtype=torch.int64)
    ps_supplycost = torch.as_tensor(
        df_partsupp["ps_supplycost"].to_cupy(), dtype=torch.float64
    )
    ps_availqty = torch.as_tensor(df_partsupp["ps_availqty"].to_cupy(), dtype=torch.int64)

    supp_map_size = int(df_supplier["s_suppkey"].max()) + 1
    group_size = int(df_partsupp["ps_partkey"].max()) + 1

    keys, values = _query_core(
        selected_suppkeys,
        ps_partkey,
        ps_suppkey,
        ps_supplycost,
        ps_availqty,
        supp_map_size,
        group_size,
        threshold_fraction,
    )

    return cudf.DataFrame(
        {
            "ps_partkey": keys,
            "value": values,
        }
    )
