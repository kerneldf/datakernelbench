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
#include <c10/cuda/CUDAException.h>
#include <cstdint>

#define BLOCK_SIZE 1024

__global__ void equal_mask_kernel(
    const double* __restrict__ supplycost_ptr,
    const double* __restrict__ min_supplycost_ptr,
    bool* __restrict__ out_ptr,
    int64_t n_elements
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_elements) {
        out_ptr[idx] = (supplycost_ptr[idx] == min_supplycost_ptr[idx]);
    }
}

torch::Tensor equal_mask_launcher(
    torch::Tensor supplycost,
    torch::Tensor min_supplycost
) {
    TORCH_CHECK(supplycost.is_cuda(), "supplycost must be a CUDA tensor");
    TORCH_CHECK(min_supplycost.is_cuda(), "min_supplycost must be a CUDA tensor");
    TORCH_CHECK(supplycost.scalar_type() == torch::kFloat64, "supplycost must be float64");
    TORCH_CHECK(min_supplycost.scalar_type() == torch::kFloat64, "min_supplycost must be float64");
    TORCH_CHECK(supplycost.numel() == min_supplycost.numel(), "input tensors must have the same length");

    supplycost = supplycost.contiguous();
    min_supplycost = min_supplycost.contiguous();

    int64_t n = supplycost.numel();
    auto out = torch::empty({n}, supplycost.options().dtype(torch::kBool));

    if (n == 0) {
        return out;
    }

    int blocks = static_cast<int>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    equal_mask_kernel<<<blocks, BLOCK_SIZE, 0, at::cuda::getCurrentCUDAStream()>>>(
        supplycost.data_ptr<double>(),
        min_supplycost.data_ptr<double>(),
        out.data_ptr<bool>(),
        n
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("equal_mask_launcher", &equal_mask_launcher, "TPC-H Q2 final supply-cost equality mask (CUDA)");
}
'''


_EXT: Any | None = None


def _load_cuda() -> Any:
    """Compile the small CUDA extension on the importing process/worker.

    Device code lives in the embedded .cu string and is compiled lazily so dask can
    tokenize top-level partition functions without serializing extension handles.
    """
    tmpdir = tempfile.mkdtemp(prefix="q2_cuda_")
    cu_path = os.path.join(tmpdir, "_q2_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)

    return load(
        name="q2_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


def _get_ext() -> Any:
    """Return the per-process compiled CUDA extension handle.

    This module-level state is only the compiled kernel handle, not query data or
    cached results, so every run_query call still performs the full computation.
    """
    global _EXT
    if _EXT is None:
        _EXT = _load_cuda()
    return _EXT


def _launch_equal_mask(
    ps_supplycost: torch.Tensor,
    min_supplycost: torch.Tensor,
) -> torch.Tensor:
    """Launch the CUDA equality kernel over two float64 tensors.

    The kernel is a single coalesced pass producing a boolean mask for the final
    SQL predicate `ps_supplycost = min_supplycost`.
    """
    return _get_ext().equal_mask_launcher(ps_supplycost, min_supplycost)


def _query_core_final(
    ps_supplycost: torch.Tensor,
    min_supplycost: torch.Tensor,
) -> torch.Tensor:
    """GPU tensor core for the final predicate.

    Runs in hand-written CUDA rather than PyTorch elementwise ops, avoiding an
    eager Torch expression in the dask partition hot path.
    """
    return _launch_equal_mask(ps_supplycost, min_supplycost)


def _process_partition_final(df_part: cudf.DataFrame) -> cudf.DataFrame:
    """Filter one materialized cudf partition using the CUDA equality mask.

    dask-cuDF supplies partitions after joins/groupby. This function converts only
    the two numeric predicate columns to GPU tensors, runs one CUDA pass to build
    the mask, and uses cuDF to gather the selected string/numeric output columns.
    """
    out_columns = [
        "s_acctbal",
        "s_name",
        "n_name",
        "p_partkey",
        "p_mfgr",
        "s_address",
        "s_phone",
        "s_comment",
    ]

    if df_part.shape[0] == 0:
        return df_part.iloc[:0][out_columns]

    df_work = df_part.reset_index(drop=True)

    keep_t = _query_core_final(
        torch.as_tensor(df_work["ps_supplycost"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_work["min_supplycost"].to_cupy(), dtype=torch.float64),
    )

    keep = cudf.Series(keep_t)
    return df_work[keep][out_columns].reset_index(drop=True)


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    p_size: int = 15,
    type_suffix: str = "BRASS",
    region_name: str = "EUROPE",
    limit: int = 100,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            s_acctbal,
            s_name,
            n_name,
            p_partkey,
            p_mfgr,
            s_address,
            s_phone,
            s_comment
        FROM
            part,
            supplier,
            partsupp,
            nation,
            region
        WHERE
            p_partkey = ps_partkey
            AND s_suppkey = ps_suppkey
            AND p_size = 15
            AND p_type LIKE '%BRASS'
            AND s_nationkey = n_nationkey
            AND n_regionkey = r_regionkey
            AND r_name = 'EUROPE'
            AND ps_supplycost = (
                SELECT min(ps_supplycost)
                FROM partsupp, supplier, nation, region
                WHERE
                    p_partkey = ps_partkey
                    AND s_suppkey = ps_suppkey
                    AND s_nationkey = n_nationkey
                    AND n_regionkey = r_regionkey
                    AND r_name = 'EUROPE'
            )
        ORDER BY
            s_acctbal DESC,
            n_name,
            s_name,
            p_partkey
        LIMIT 100;

    Description:
        TPC-H Q2-style minimum-cost supplier query. dask-cuDF performs lazy table
        filters, joins, column pruning, and the variable-cardinality per-part
        minimum with libcudf groupby, which is preferable to an unbounded custom
        atomic hash/group kernel. Compared with the reference Torch plan, this
        removes the partition-local `torch.unique`/`scatter_reduce` stage and its
        tensor round trips. After joining global minima back to candidate rows, a
        top-level dask `map_partitions` function converts only `ps_supplycost` and
        `min_supplycost` to GPU tensors and launches a hand-written CUDA kernel to
        produce the final equality mask in one coalesced pass. cuDF then gathers
        the selected output columns, and dask-cuDF performs the final global sort
        and LIMIT.

    Params:
        p_size (int): Required part size literal.
        type_suffix (str): Suffix implementing p_type LIKE '%BRASS'.
        region_name (str): Region name literal.
        limit (int): Number of ordered rows to return.
    """
    df_part = tables["part"]
    df_supplier = tables["supplier"]
    df_partsupp = tables["partsupp"]
    df_nation = tables["nation"]
    df_region = tables["region"]

    df_part_filtered = df_part[
        (df_part["p_size"] == p_size) & (df_part["p_type"].str.endswith(type_suffix))
    ][["p_partkey", "p_mfgr"]]

    df_region_filtered = df_region[df_region["r_name"] == region_name][
        ["r_regionkey"]
    ]

    df_europe_nation = df_nation.merge(
        df_region_filtered,
        left_on="n_regionkey",
        right_on="r_regionkey",
    )[["n_nationkey", "n_name"]]

    df_europe_supplier = df_supplier.merge(
        df_europe_nation,
        left_on="s_nationkey",
        right_on="n_nationkey",
    )[
        [
            "s_suppkey",
            "s_acctbal",
            "s_name",
            "s_address",
            "s_phone",
            "s_comment",
            "n_name",
        ]
    ]

    df_relevant_partsupp = df_partsupp[
        ["ps_partkey", "ps_suppkey", "ps_supplycost"]
    ].merge(
        df_part_filtered,
        left_on="ps_partkey",
        right_on="p_partkey",
    )

    df_candidates = df_relevant_partsupp.merge(
        df_europe_supplier,
        left_on="ps_suppkey",
        right_on="s_suppkey",
    )[
        [
            "ps_partkey",
            "ps_suppkey",
            "ps_supplycost",
            "p_partkey",
            "p_mfgr",
            "s_acctbal",
            "s_name",
            "s_address",
            "s_phone",
            "s_comment",
            "n_name",
        ]
    ]

    global_mins = (
        df_candidates.groupby("ps_partkey")["ps_supplycost"]
        .min()
        .reset_index()
        .rename(columns={"ps_supplycost": "min_supplycost"})
    )

    df_with_min = df_candidates.merge(global_mins, on="ps_partkey")

    meta_final = cudf.DataFrame(
        {
            "s_acctbal": cudf.Series(dtype="float64"),
            "s_name": cudf.Series(dtype="object"),
            "n_name": cudf.Series(dtype="object"),
            "p_partkey": cudf.Series(dtype="int64"),
            "p_mfgr": cudf.Series(dtype="object"),
            "s_address": cudf.Series(dtype="object"),
            "s_phone": cudf.Series(dtype="object"),
            "s_comment": cudf.Series(dtype="object"),
        }
    )

    final_rows = df_with_min.map_partitions(
        _process_partition_final,
        meta=meta_final,
    )

    ordered = final_rows.sort_values(
        by=["s_acctbal", "n_name", "s_name", "p_partkey"],
        ascending=[False, True, True, True],
    )

    result = ordered.head(n=limit, compute=True)
    return result.reset_index(drop=True)
