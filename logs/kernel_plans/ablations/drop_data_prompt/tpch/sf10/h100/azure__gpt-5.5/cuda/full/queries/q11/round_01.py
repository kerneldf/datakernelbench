import os
import tempfile
from typing import Any

import cudf
import torch
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <vector>
#include <c10/cuda/CUDAException.h>

#define BLOCK_SIZE 256

__global__ void build_supplier_flags_kernel(
    const int64_t* __restrict__ s_suppkey,
    const int64_t* __restrict__ s_nationkey,
    unsigned char* __restrict__ supplier_flags,
    int64_t n_supplier,
    int64_t target_nationkey,
    int64_t max_suppkey
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_supplier) {
        if (s_nationkey[idx] == target_nationkey) {
            int64_t sk = s_suppkey[idx];
            if (sk >= 0 && sk <= max_suppkey) {
                supplier_flags[sk] = 1;
            }
        }
    }
}

__global__ void aggregate_partsupp_kernel(
    const int64_t* __restrict__ ps_partkey,
    const int64_t* __restrict__ ps_suppkey,
    const double* __restrict__ ps_supplycost,
    const double* __restrict__ ps_availqty,
    const unsigned char* __restrict__ supplier_flags,
    double* __restrict__ part_sums,
    double* __restrict__ total_sum,
    int64_t n_partsupp,
    int64_t max_partkey,
    int64_t max_suppkey
) {
    __shared__ double block_total[BLOCK_SIZE];

    int tid = threadIdx.x;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;
    double local = 0.0;

    if (idx < n_partsupp) {
        int64_t sk = ps_suppkey[idx];

        // Only selected supplier rows load the more expensive projected columns.
        if (sk >= 0 && sk <= max_suppkey && supplier_flags[sk] != 0) {
            int64_t pk = ps_partkey[idx];
            if (pk >= 0 && pk <= max_partkey) {
                double value = ps_supplycost[idx] * ps_availqty[idx];
                atomicAdd(part_sums + pk, value);
                local = value;
            }
        }
    }

    block_total[tid] = local;
    __syncthreads();

    for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            block_total[tid] += block_total[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(total_sum, block_total[0]);
    }
}

__global__ void compact_having_kernel(
    const double* __restrict__ part_sums,
    const double* __restrict__ total_sum,
    int64_t* __restrict__ out_keys,
    double* __restrict__ out_values,
    int64_t* __restrict__ out_count,
    int64_t n_part_slots,
    double threshold_fraction
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_part_slots) {
        double value = part_sums[idx];
        double threshold = total_sum[0] * threshold_fraction;
        if (value > threshold) {
            int64_t pos = atomicAdd(reinterpret_cast<unsigned long long int*>(out_count), 1ULL);
            out_keys[pos] = idx;
            out_values[pos] = value;
        }
    }
}

std::vector<torch::Tensor> q11_launcher(
    torch::Tensor ps_partkey,
    torch::Tensor ps_suppkey,
    torch::Tensor ps_supplycost,
    torch::Tensor ps_availqty,
    torch::Tensor s_suppkey,
    torch::Tensor s_nationkey,
    int64_t target_nationkey,
    int64_t max_partkey,
    int64_t max_suppkey,
    double threshold_fraction
) {
    TORCH_CHECK(ps_partkey.is_cuda(), "ps_partkey must be a CUDA tensor");
    TORCH_CHECK(ps_suppkey.is_cuda(), "ps_suppkey must be a CUDA tensor");
    TORCH_CHECK(ps_supplycost.is_cuda(), "ps_supplycost must be a CUDA tensor");
    TORCH_CHECK(ps_availqty.is_cuda(), "ps_availqty must be a CUDA tensor");
    TORCH_CHECK(s_suppkey.is_cuda(), "s_suppkey must be a CUDA tensor");
    TORCH_CHECK(s_nationkey.is_cuda(), "s_nationkey must be a CUDA tensor");

    TORCH_CHECK(ps_partkey.scalar_type() == torch::kInt64, "ps_partkey must be int64");
    TORCH_CHECK(ps_suppkey.scalar_type() == torch::kInt64, "ps_suppkey must be int64");
    TORCH_CHECK(ps_supplycost.scalar_type() == torch::kFloat64, "ps_supplycost must be float64");
    TORCH_CHECK(ps_availqty.scalar_type() == torch::kFloat64, "ps_availqty must be float64");
    TORCH_CHECK(s_suppkey.scalar_type() == torch::kInt64, "s_suppkey must be int64");
    TORCH_CHECK(s_nationkey.scalar_type() == torch::kInt64, "s_nationkey must be int64");
    TORCH_CHECK(max_partkey >= 0, "max_partkey must be non-negative");
    TORCH_CHECK(max_suppkey >= 0, "max_suppkey must be non-negative");

    ps_partkey = ps_partkey.contiguous();
    ps_suppkey = ps_suppkey.contiguous();
    ps_supplycost = ps_supplycost.contiguous();
    ps_availqty = ps_availqty.contiguous();
    s_suppkey = s_suppkey.contiguous();
    s_nationkey = s_nationkey.contiguous();

    int64_t n_partsupp = ps_partkey.numel();
    int64_t n_supplier = s_suppkey.numel();
    int64_t n_part_slots = max_partkey + 1;
    int64_t n_supp_slots = max_suppkey + 1;

    auto device = ps_partkey.device();
    auto byte_options = torch::TensorOptions().dtype(torch::kUInt8).device(device);
    auto double_options = torch::TensorOptions().dtype(torch::kFloat64).device(device);
    auto int64_options = torch::TensorOptions().dtype(torch::kInt64).device(device);

    torch::Tensor supplier_flags = torch::zeros({n_supp_slots}, byte_options);
    torch::Tensor part_sums = torch::zeros({n_part_slots}, double_options);
    torch::Tensor total_sum = torch::zeros({1}, double_options);
    torch::Tensor out_keys = torch::empty({n_part_slots}, int64_options);
    torch::Tensor out_values = torch::empty({n_part_slots}, double_options);
    torch::Tensor out_count = torch::zeros({1}, int64_options);

    if (n_supplier > 0) {
        int blocks_supplier = static_cast<int>((n_supplier + BLOCK_SIZE - 1) / BLOCK_SIZE);
        build_supplier_flags_kernel<<<blocks_supplier, BLOCK_SIZE>>>(
            s_suppkey.data_ptr<int64_t>(),
            s_nationkey.data_ptr<int64_t>(),
            supplier_flags.data_ptr<unsigned char>(),
            n_supplier,
            target_nationkey,
            max_suppkey
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    if (n_partsupp > 0) {
        int blocks_partsupp = static_cast<int>((n_partsupp + BLOCK_SIZE - 1) / BLOCK_SIZE);
        aggregate_partsupp_kernel<<<blocks_partsupp, BLOCK_SIZE>>>(
            ps_partkey.data_ptr<int64_t>(),
            ps_suppkey.data_ptr<int64_t>(),
            ps_supplycost.data_ptr<double>(),
            ps_availqty.data_ptr<double>(),
            supplier_flags.data_ptr<unsigned char>(),
            part_sums.data_ptr<double>(),
            total_sum.data_ptr<double>(),
            n_partsupp,
            max_partkey,
            max_suppkey
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    int blocks_part_slots = static_cast<int>((n_part_slots + BLOCK_SIZE - 1) / BLOCK_SIZE);
    compact_having_kernel<<<blocks_part_slots, BLOCK_SIZE>>>(
        part_sums.data_ptr<double>(),
        total_sum.data_ptr<double>(),
        out_keys.data_ptr<int64_t>(),
        out_values.data_ptr<double>(),
        out_count.data_ptr<int64_t>(),
        n_part_slots,
        threshold_fraction
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    int64_t out_n = out_count.item<int64_t>();
    return {
        out_keys.narrow(0, 0, out_n),
        out_values.narrow(0, 0, out_n)
    };
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q11_launcher", &q11_launcher, "TPC-H Q11 partsupp aggregation and HAVING filter (CUDA)");
}
'''


def _load_cuda() -> Any:
    """Compile the CUDA extension from the embedded .cu source once at import time."""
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


_EXT: Any = _load_cuda()


def _empty_result() -> cudf.DataFrame:
    """Create an empty result frame with the exact SELECT column names and dtypes."""
    return cudf.DataFrame(
        {
            "ps_partkey": cudf.Series([], dtype="int64"),
            "value": cudf.Series([], dtype="float64"),
        }
    )


def _query_core(
    ps_partkey: torch.Tensor,
    ps_suppkey: torch.Tensor,
    ps_supplycost: torch.Tensor,
    ps_availqty: torch.Tensor,
    s_suppkey: torch.Tensor,
    s_nationkey: torch.Tensor,
    target_nationkey: int,
    max_partkey: int,
    max_suppkey: int,
    threshold_fraction: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Run the bulk Q11 numeric path in CUDA.

    The CUDA extension builds a dense supplier-membership bitmap for the selected
    nation, scans partsupp once, conditionally loads projected value columns only
    for matching suppliers, atomically accumulates per-part sums, block-reduces
    the global total, then compacts rows satisfying HAVING. This avoids the
    reference's materialized cuDF joins plus torch.unique/scatter pipeline.
    """
    result = _EXT.q11_launcher(
        ps_partkey,
        ps_suppkey,
        ps_supplycost,
        ps_availqty,
        s_suppkey,
        s_nationkey,
        int(target_nationkey),
        int(max_partkey),
        int(max_suppkey),
        float(threshold_fraction),
    )
    return result[0], result[1]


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
              AND n_name = 'GERMANY'
        )
        ORDER BY value DESC;

    Description:
        TPC-H Q11. cuDF is used only for the small string lookup in nation and
        for the final ORDER BY materialization. The hot path is a hand-written
        CUDA extension: it avoids materializing the supplier/nation and partsupp
        joins, uses a dense supplier flag table, performs one coalesced scan of
        partsupp with conditional value-column loads, accumulates per-part sums
        in fp64, computes the global threshold total, and compacts the HAVING
        output on GPU. This should be faster for the memory-bound scan because
        it reads fewer columns for filtered-out rows and eliminates large join
        temporaries and torch.unique/scatter overhead.

    Params:
        tables (dict[str, cudf.DataFrame]): input tables containing partsupp,
            supplier, and nation.
        nation_name (str): nation name filter literal.
        threshold_fraction (float): fractional threshold used in HAVING clause.
    """
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]

    if len(df_partsupp) == 0 or len(df_supplier) == 0:
        return _empty_result()

    filtered_nation = df_nation[df_nation["n_name"] == nation_name]
    if len(filtered_nation) == 0:
        return _empty_result()

    target_nationkey = int(filtered_nation["n_nationkey"].iloc[0])
    max_partkey = int(df_partsupp["ps_partkey"].max())
    max_suppkey = int(df_supplier["s_suppkey"].max())

    if max_partkey < 0 or max_suppkey < 0:
        return _empty_result()

    ps_partkey_t = torch.as_tensor(df_partsupp["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_suppkey_t = torch.as_tensor(df_partsupp["ps_suppkey"].to_cupy(), dtype=torch.int64)
    ps_supplycost_t = torch.as_tensor(
        df_partsupp["ps_supplycost"].astype("float64").to_cupy(),
        dtype=torch.float64,
    )
    ps_availqty_t = torch.as_tensor(
        df_partsupp["ps_availqty"].astype("float64").to_cupy(),
        dtype=torch.float64,
    )

    s_suppkey_t = torch.as_tensor(df_supplier["s_suppkey"].to_cupy(), dtype=torch.int64)
    s_nationkey_t = torch.as_tensor(df_supplier["s_nationkey"].to_cupy(), dtype=torch.int64)

    keys_t, values_t = _query_core(
        ps_partkey_t,
        ps_suppkey_t,
        ps_supplycost_t,
        ps_availqty_t,
        s_suppkey_t,
        s_nationkey_t,
        target_nationkey,
        max_partkey,
        max_suppkey,
        threshold_fraction,
    )

    if int(keys_t.numel()) == 0:
        return _empty_result()

    result = cudf.DataFrame(
        {
            "ps_partkey": keys_t,
            "value": values_t,
        }
    )
    return result.sort_values("value", ascending=False, ignore_index=True)
