import os
import tempfile
from typing import Any

import torch
import cudf
import dask_cudf
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <vector>
#include <cstdint>

#define BLOCK_SIZE 256
#define EMPTY_KEY_VALUE (-1LL)

__device__ __forceinline__ unsigned long long q11_hash_u64(unsigned long long x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

__global__ void q11_hash_agg_kernel(
    const int64_t* __restrict__ partkey_in,
    const double* __restrict__ supplycost_in,
    const int64_t* __restrict__ availqty_in,
    int64_t* __restrict__ hash_keys,
    double* __restrict__ hash_vals,
    int64_t n,
    int64_t mask
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }

    int64_t key = partkey_in[idx];
    double val = supplycost_in[idx] * static_cast<double>(availqty_in[idx]);

    unsigned long long h = q11_hash_u64(static_cast<unsigned long long>(key));
    int64_t slot = static_cast<int64_t>(h & static_cast<unsigned long long>(mask));

    for (int64_t probe = 0; probe <= mask; ++probe) {
        unsigned long long* addr = reinterpret_cast<unsigned long long*>(&hash_keys[slot]);
        unsigned long long old = atomicCAS(
            addr,
            static_cast<unsigned long long>(EMPTY_KEY_VALUE),
            static_cast<unsigned long long>(key)
        );

        if (old == static_cast<unsigned long long>(EMPTY_KEY_VALUE) ||
            old == static_cast<unsigned long long>(key)) {
            atomicAdd(&hash_vals[slot], val);
            return;
        }

        slot = (slot + 1) & mask;
    }
}

__global__ void q11_compact_kernel(
    const int64_t* __restrict__ hash_keys,
    const double* __restrict__ hash_vals,
    int64_t* __restrict__ out_keys,
    double* __restrict__ out_vals,
    unsigned long long* __restrict__ counter,
    int64_t table_size
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= table_size) {
        return;
    }

    int64_t key = hash_keys[idx];
    if (key != EMPTY_KEY_VALUE) {
        unsigned long long pos = atomicAdd(counter, 1ULL);
        out_keys[static_cast<int64_t>(pos)] = key;
        out_vals[static_cast<int64_t>(pos)] = hash_vals[idx];
    }
}

std::vector<torch::Tensor> q11_groupby_launcher(
    torch::Tensor ps_partkey,
    torch::Tensor ps_supplycost,
    torch::Tensor ps_availqty
) {
    TORCH_CHECK(ps_partkey.is_cuda(), "ps_partkey must be a CUDA tensor");
    TORCH_CHECK(ps_supplycost.is_cuda(), "ps_supplycost must be a CUDA tensor");
    TORCH_CHECK(ps_availqty.is_cuda(), "ps_availqty must be a CUDA tensor");

    TORCH_CHECK(ps_partkey.dim() == 1, "ps_partkey must be 1D");
    TORCH_CHECK(ps_supplycost.dim() == 1, "ps_supplycost must be 1D");
    TORCH_CHECK(ps_availqty.dim() == 1, "ps_availqty must be 1D");

    TORCH_CHECK(ps_partkey.scalar_type() == torch::kInt64, "ps_partkey must be int64");
    TORCH_CHECK(ps_supplycost.scalar_type() == torch::kFloat64, "ps_supplycost must be float64");
    TORCH_CHECK(ps_availqty.scalar_type() == torch::kInt64, "ps_availqty must be int64");

    TORCH_CHECK(ps_partkey.numel() == ps_supplycost.numel(), "ps_partkey and ps_supplycost length mismatch");
    TORCH_CHECK(ps_partkey.numel() == ps_availqty.numel(), "ps_partkey and ps_availqty length mismatch");

    ps_partkey = ps_partkey.contiguous();
    ps_supplycost = ps_supplycost.contiguous();
    ps_availqty = ps_availqty.contiguous();

    const int64_t n = ps_partkey.numel();

    auto key_options = ps_partkey.options().dtype(torch::kInt64);
    auto val_options = ps_supplycost.options().dtype(torch::kFloat64);

    if (n == 0) {
        return {
            torch::empty({0}, key_options),
            torch::empty({0}, val_options)
        };
    }

    int64_t table_size = 1;
    int64_t target = n * 2;
    if (target < 2) {
        target = 2;
    }
    while (table_size < target) {
        table_size <<= 1;
    }
    int64_t mask = table_size - 1;

    auto hash_keys = torch::full({table_size}, EMPTY_KEY_VALUE, key_options);
    auto hash_vals = torch::zeros({table_size}, val_options);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    int blocks_insert = static_cast<int>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    q11_hash_agg_kernel<<<blocks_insert, BLOCK_SIZE, 0, stream>>>(
        ps_partkey.data_ptr<int64_t>(),
        ps_supplycost.data_ptr<double>(),
        ps_availqty.data_ptr<int64_t>(),
        hash_keys.data_ptr<int64_t>(),
        hash_vals.data_ptr<double>(),
        n,
        mask
    );
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "q11_hash_agg_kernel launch failed: ", cudaGetErrorString(err));

    auto out_keys = torch::empty({table_size}, key_options);
    auto out_vals = torch::empty({table_size}, val_options);
    auto counter = torch::zeros({1}, key_options);

    int blocks_compact = static_cast<int>((table_size + BLOCK_SIZE - 1) / BLOCK_SIZE);
    q11_compact_kernel<<<blocks_compact, BLOCK_SIZE, 0, stream>>>(
        hash_keys.data_ptr<int64_t>(),
        hash_vals.data_ptr<double>(),
        out_keys.data_ptr<int64_t>(),
        out_vals.data_ptr<double>(),
        reinterpret_cast<unsigned long long*>(counter.data_ptr<int64_t>()),
        table_size
    );
    err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "q11_compact_kernel launch failed: ", cudaGetErrorString(err));

    int64_t unique_count = 0;
    cudaMemcpyAsync(
        &unique_count,
        counter.data_ptr<int64_t>(),
        sizeof(int64_t),
        cudaMemcpyDeviceToHost,
        stream
    );
    err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "counter copy failed: ", cudaGetErrorString(err));
    cudaStreamSynchronize(stream);

    return {
        out_keys.narrow(0, 0, unique_count),
        out_vals.narrow(0, 0, unique_count)
    };
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q11_groupby_launcher", &q11_groupby_launcher, "TPC-H Q11 per-partition hash groupby sum using CUDA");
}
'''


_EXT: Any | None = None


def _load_cuda() -> Any:
    tmpdir = tempfile.mkdtemp(prefix="q11_cuda_")
    cu_path = os.path.join(tmpdir, "_q11_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q11_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )


def _get_ext() -> Any:
    global _EXT
    if _EXT is None:
        _EXT = _load_cuda()
    return _EXT


def _query_core_agg(
    ps_partkey: torch.Tensor,
    ps_supplycost: torch.Tensor,
    ps_availqty: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Runs inside each eager cuDF partition after columns are converted to GPU tensors.
    The compute hot path is a CUDA extension using a bounded open-addressing hash
    table sized from the partition row count. It fuses projection
    (ps_supplycost * ps_availqty) with per-key accumulation, then compacts occupied
    hash slots to the key/value tensors expected by the unchanged dask-cuDF plan.
    This avoids Torch unique(return_inverse=True) and the large inverse-index
    scatter path while preserving the same partition-level grouped sums.
    """
    return _get_ext().q11_groupby_launcher(ps_partkey, ps_supplycost, ps_availqty)


def _process_partition_agg(df_part: cudf.DataFrame) -> cudf.DataFrame:
    keys, sums = _query_core_agg(
        torch.as_tensor(df_part["ps_partkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_part["ps_supplycost"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["ps_availqty"].to_cupy(), dtype=torch.int64),
    )
    return cudf.DataFrame(
        {
            "ps_partkey": cudf.Series(keys),
            "value": cudf.Series(sums),
        }
    )


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    nation_name: str = "GERMANY",
    threshold_fraction: float = 0.0001000000,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            ps_partkey,
            sum(ps_supplycost * ps_availqty) AS value
        FROM
            partsupp,
            supplier,
            nation
        WHERE
            ps_suppkey = s_suppkey
            AND s_nationkey = n_nationkey
            AND n_name = 'GERMANY'
        GROUP BY
            ps_partkey
        HAVING
            sum(ps_supplycost * ps_availqty) > (
                SELECT
                    sum(ps_supplycost * ps_availqty) * 0.0001000000
                FROM
                    partsupp,
                    supplier,
                    nation
                WHERE
                    ps_suppkey = s_suppkey
                    AND s_nationkey = n_nationkey
                    AND n_name = 'GERMANY')
        ORDER BY
            value DESC;

    Description:
        Implements TPC-H Q11-style important stock identification. The nation table is
        filtered lazily to the requested nation, joined through supplier to partsupp,
        then each partition computes Torch local sums of ps_supplycost * ps_availqty
        grouped by ps_partkey. Dask performs the global groupby reduction. The HAVING
        threshold is derived from the global total value multiplied by threshold_fraction,
        and the final materialized cuDF result is filtered and sorted descending by value.

    Params:
        nation_name (str): Nation name literal used in n_name predicate.
        threshold_fraction (float): Scalar multiplier for the HAVING subquery total.
    """
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]

    df_nation_filtered = df_nation[df_nation["n_name"] == nation_name][
        ["n_nationkey"]
    ]

    df_supplier_filtered = df_supplier[["s_suppkey", "s_nationkey"]].merge(
        df_nation_filtered,
        left_on="s_nationkey",
        right_on="n_nationkey",
    )[["s_suppkey"]]

    joined = df_partsupp[
        ["ps_partkey", "ps_suppkey", "ps_supplycost", "ps_availqty"]
    ].merge(
        df_supplier_filtered,
        left_on="ps_suppkey",
        right_on="s_suppkey",
    )[["ps_partkey", "ps_supplycost", "ps_availqty"]]

    meta_partials = cudf.DataFrame(
        {
            "ps_partkey": cudf.Series(dtype="int64"),
            "value": cudf.Series(dtype="float64"),
        }
    )

    partials = joined.map_partitions(
        _process_partition_agg,
        meta=meta_partials,
    )

    grouped = partials.groupby("ps_partkey")["value"].sum().reset_index()

    total_value = float(grouped["value"].sum().compute())
    threshold = total_value * threshold_fraction

    result_ddf = grouped[grouped["value"] > threshold]
    result = result_ddf.compute()

    if result.shape[0] > 0:
        result = result.sort_values("value", ascending=False).reset_index(drop=True)
    else:
        result = cudf.DataFrame(
            {
                "ps_partkey": cudf.Series(dtype="int64"),
                "value": cudf.Series(dtype="float64"),
            }
        )

    return result
