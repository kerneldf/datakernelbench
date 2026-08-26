import os
import tempfile
from typing import Any

import cudf
import dask_cudf
import numpy as np
import torch
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

#include <cstdint>
#include <vector>

#define BLOCK_SIZE 1024

__global__ void q11_set_bitmap_kernel(
    const int64_t* __restrict__ supp_keys,
    uint8_t* __restrict__ bitmap,
    int64_t n_keys,
    int64_t bitmap_size
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_keys) {
        int64_t k = supp_keys[idx];
        if (k >= 0 && k < bitmap_size) {
            bitmap[k] = static_cast<uint8_t>(1);
        }
    }
}

__global__ void q11_filter_project_kernel(
    const int64_t* __restrict__ ps_suppkey,
    const double* __restrict__ ps_supplycost,
    const int64_t* __restrict__ ps_availqty,
    const uint8_t* __restrict__ bitmap,
    bool* __restrict__ mask,
    double* __restrict__ value,
    int64_t n_rows,
    int64_t bitmap_size
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (idx < n_rows) {
        int64_t suppkey = ps_suppkey[idx];
        bool keep = false;
        double out = 0.0;

        if (suppkey >= 0 && suppkey < bitmap_size && bitmap[suppkey] != 0) {
            keep = true;
            out = ps_supplycost[idx] * static_cast<double>(ps_availqty[idx]);
        }

        mask[idx] = keep;
        value[idx] = out;
    }
}

std::vector<torch::Tensor> q11_filter_project_launcher(
    torch::Tensor ps_suppkey,
    torch::Tensor ps_supplycost,
    torch::Tensor ps_availqty,
    torch::Tensor supp_keys,
    int64_t max_suppkey
) {
    TORCH_CHECK(ps_suppkey.is_cuda(), "ps_suppkey must be CUDA");
    TORCH_CHECK(ps_supplycost.is_cuda(), "ps_supplycost must be CUDA");
    TORCH_CHECK(ps_availqty.is_cuda(), "ps_availqty must be CUDA");
    TORCH_CHECK(supp_keys.is_cuda(), "supp_keys must be CUDA");

    TORCH_CHECK(ps_suppkey.scalar_type() == torch::kInt64, "ps_suppkey must be int64");
    TORCH_CHECK(ps_supplycost.scalar_type() == torch::kFloat64, "ps_supplycost must be float64");
    TORCH_CHECK(ps_availqty.scalar_type() == torch::kInt64, "ps_availqty must be int64");
    TORCH_CHECK(supp_keys.scalar_type() == torch::kInt64, "supp_keys must be int64");

    TORCH_CHECK(ps_suppkey.numel() == ps_supplycost.numel(), "column length mismatch");
    TORCH_CHECK(ps_suppkey.numel() == ps_availqty.numel(), "column length mismatch");
    TORCH_CHECK(max_suppkey >= 0, "max_suppkey must be non-negative");

    ps_suppkey = ps_suppkey.contiguous();
    ps_supplycost = ps_supplycost.contiguous();
    ps_availqty = ps_availqty.contiguous();
    supp_keys = supp_keys.contiguous();

    const int64_t n_rows = ps_suppkey.numel();
    const int64_t n_keys = supp_keys.numel();
    const int64_t bitmap_size = max_suppkey + 1;

    auto byte_opts = torch::TensorOptions().dtype(torch::kUInt8).device(ps_suppkey.device());
    auto bool_opts = torch::TensorOptions().dtype(torch::kBool).device(ps_suppkey.device());

    torch::Tensor bitmap = torch::zeros({bitmap_size}, byte_opts);
    torch::Tensor mask = torch::empty({n_rows}, bool_opts);
    torch::Tensor value = torch::empty({n_rows}, ps_supplycost.options());

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    if (n_keys > 0) {
        int blocks_keys = static_cast<int>((n_keys + BLOCK_SIZE - 1) / BLOCK_SIZE);
        q11_set_bitmap_kernel<<<blocks_keys, BLOCK_SIZE, 0, stream>>>(
            supp_keys.data_ptr<int64_t>(),
            bitmap.data_ptr<uint8_t>(),
            n_keys,
            bitmap_size
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    if (n_rows > 0) {
        int blocks_rows = static_cast<int>((n_rows + BLOCK_SIZE - 1) / BLOCK_SIZE);
        q11_filter_project_kernel<<<blocks_rows, BLOCK_SIZE, 0, stream>>>(
            ps_suppkey.data_ptr<int64_t>(),
            ps_supplycost.data_ptr<double>(),
            ps_availqty.data_ptr<int64_t>(),
            bitmap.data_ptr<uint8_t>(),
            mask.data_ptr<bool>(),
            value.data_ptr<double>(),
            n_rows,
            bitmap_size
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return {mask, value};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "q11_filter_project_launcher",
        &q11_filter_project_launcher,
        "TPC-H Q11 supplier-membership filter and stock-value projection (CUDA)"
    );
}
'''


_EXT: Any | None = None


def _load_cuda() -> Any:
    """Compile the CUDA extension lazily on the worker that executes partition GPU work."""
    tmpdir = tempfile.mkdtemp(prefix="q11_cuda_")
    cu_path = os.path.join(tmpdir, "_q11_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)

    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)

    return load(
        name="q11_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


def _get_ext() -> Any:
    """Return the lazily compiled CUDA extension; module state stores only code handles, never data."""
    global _EXT
    if _EXT is None:
        _EXT = _load_cuda()
    return _EXT


def _empty_partials() -> cudf.DataFrame:
    """Create an empty partition result with the exact schema used by the dask reduction."""
    return cudf.DataFrame(
        {
            "ps_partkey": cudf.Series(dtype="int64"),
            "value": cudf.Series(dtype="float64"),
        }
    )


def _query_core_filter_project(
    ps_suppkey: torch.Tensor,
    ps_supplycost: torch.Tensor,
    ps_availqty: torch.Tensor,
    supp_keys: torch.Tensor,
    max_suppkey: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    GPU tensor core for a partsupp partition.

    Runs in handwritten CUDA: build a compact supplier-membership bitmap for the selected
    nation, then scan ps_suppkey coalesced and conditionally load ps_supplycost/ps_availqty
    only for matching suppliers. It emits a boolean mask and projected float64 value column,
    avoiding the large dask/cudf hash join used by the reference.
    """
    mask, value = _get_ext().q11_filter_project_launcher(
        ps_suppkey,
        ps_supplycost,
        ps_availqty,
        supp_keys,
        int(max_suppkey),
    )
    return mask, value


def _process_partition_filter_project(
    df_part: cudf.DataFrame,
    suppkey_bytes: bytes,
    max_suppkey: int,
) -> cudf.DataFrame:
    """
    Partition-level eager cuDF plus CUDA processing.

    This top-level dask `map_partitions` callable receives one eager cudf partsupp partition.
    It converts needed columns to GPU tensors, runs the CUDA fused supplier-membership
    filter/projection, then uses cuDF only for compaction and the variable-cardinality
    ps_partkey groupby. Local grouping reduces rows before the final dask groupby.
    """
    if len(df_part) == 0 or len(suppkey_bytes) == 0 or max_suppkey < 0:
        return _empty_partials()

    supp_np = np.frombuffer(suppkey_bytes, dtype=np.int64)
    if supp_np.size == 0:
        return _empty_partials()

    ps_suppkey = torch.as_tensor(df_part["ps_suppkey"].to_cupy(), dtype=torch.int64)
    ps_partkey = torch.as_tensor(df_part["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_supplycost = torch.as_tensor(df_part["ps_supplycost"].to_cupy(), dtype=torch.float64)
    ps_availqty = torch.as_tensor(df_part["ps_availqty"].to_cupy(), dtype=torch.int64)

    supp_keys_cpu = torch.from_numpy(supp_np.copy()).to(dtype=torch.int64)
    supp_keys = supp_keys_cpu.to(device=ps_suppkey.device, non_blocking=False)

    mask, value = _query_core_filter_project(
        ps_suppkey,
        ps_supplycost,
        ps_availqty,
        supp_keys,
        int(max_suppkey),
    )

    torch.cuda.current_stream(device=ps_suppkey.device).synchronize()

    tmp = cudf.DataFrame(
        {
            "ps_partkey": cudf.Series(ps_partkey),
            "value": cudf.Series(value),
        }
    )
    filtered = tmp[cudf.Series(mask)]

    if filtered.shape[0] == 0:
        return _empty_partials()

    return filtered.groupby("ps_partkey")["value"].sum().reset_index()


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
        Full-level CUDA/dask-cuDF plan for TPC-H Q11. Dask first computes only the small
        dimension side: the nation key for `nation_name` and the matching supplier keys.
        The large partsupp table is never eagerly computed. Each partsupp partition is
        sent through a top-level `map_partitions` function where cudf columns are exposed
        as GPU tensors and a handwritten CUDA kernel replaces the large ps_suppkey =
        s_suppkey join with a one-pass bitmap membership filter plus fused float64
        projection `ps_supplycost * ps_availqty`. Because ps_partkey has large variable
        cardinality, cuDF performs the per-partition groupby, and dask-cuDF performs the
        small final reduction. The grouped result is materialized once inside this call,
        then the HAVING threshold and final descending sort are applied in cuDF.

        This is faster than the reference by avoiding a large distributed hash join and
        avoiding Torch `unique`/`scatter_add_` temporaries on the hot partition path. The
        CUDA scan is memory-bound and coalesced, with conditional value-column loads only
        for supplier keys belonging to the selected nation.

    Params:
        nation_name (str): Nation name literal used in n_name predicate.
        threshold_fraction (float): Scalar multiplier for the HAVING subquery total.
    """
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]

    meta_partials = _empty_partials()

    nation_keys = df_nation[df_nation["n_name"] == nation_name]["n_nationkey"].compute()
    if nation_keys.shape[0] == 0:
        return meta_partials

    nation_key = int(nation_keys.iloc[0])

    supp_keys_cudf = df_supplier[df_supplier["s_nationkey"] == nation_key]["s_suppkey"].compute()
    if supp_keys_cudf.shape[0] == 0:
        return meta_partials

    supp_keys_np = supp_keys_cudf.to_pandas().to_numpy(dtype=np.int64, copy=True)
    if supp_keys_np.size == 0:
        return meta_partials

    suppkey_bytes = supp_keys_np.tobytes()
    max_suppkey = int(supp_keys_np.max())

    partials = df_partsupp[
        ["ps_partkey", "ps_suppkey", "ps_supplycost", "ps_availqty"]
    ].map_partitions(
        _process_partition_filter_project,
        suppkey_bytes,
        max_suppkey,
        meta=meta_partials,
    )

    grouped_ddf = partials.groupby("ps_partkey")["value"].sum().reset_index()
    grouped = grouped_ddf.compute()

    if grouped.shape[0] == 0:
        return meta_partials

    total_value = float(grouped["value"].sum())
    threshold = total_value * float(threshold_fraction)

    result = grouped[grouped["value"] > threshold]

    if result.shape[0] > 0:
        result = result.sort_values("value", ascending=False).reset_index(drop=True)
    else:
        result = meta_partials

    return result
