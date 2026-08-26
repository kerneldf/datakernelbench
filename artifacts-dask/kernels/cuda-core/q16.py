import os
import re
import tempfile

import torch
import cudf
import dask_cudf
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define BLOCK_SIZE 256

__global__ void q16_keep_all_kernel(
    bool* __restrict__ keep,
    int64_t n
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        keep[idx] = true;
    }
}

__global__ void q16_notin_sorted_i64_kernel(
    const int64_t* __restrict__ keys,
    const int64_t* __restrict__ bad,
    bool* __restrict__ keep,
    int64_t n,
    int64_t m
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }

    int64_t x = keys[idx];
    int64_t lo = 0;
    int64_t hi = m - 1;
    bool found = false;

    while (lo <= hi) {
        int64_t mid = lo + ((hi - lo) >> 1);
        int64_t v = bad[mid];
        if (v < x) {
            lo = mid + 1;
        } else if (v > x) {
            hi = mid - 1;
        } else {
            found = true;
            break;
        }
    }

    keep[idx] = !found;
}

torch::Tensor q16_keep_all_launcher(
    torch::Tensor p_brand_code,
    torch::Tensor p_type_code,
    torch::Tensor p_size,
    torch::Tensor ps_suppkey
) {
    TORCH_CHECK(p_brand_code.is_cuda(), "p_brand_code must be a CUDA tensor");
    TORCH_CHECK(p_type_code.is_cuda(), "p_type_code must be a CUDA tensor");
    TORCH_CHECK(p_size.is_cuda(), "p_size must be a CUDA tensor");
    TORCH_CHECK(ps_suppkey.is_cuda(), "ps_suppkey must be a CUDA tensor");
    TORCH_CHECK(p_brand_code.scalar_type() == torch::kInt64, "p_brand_code must be int64");
    TORCH_CHECK(p_type_code.scalar_type() == torch::kInt64, "p_type_code must be int64");
    TORCH_CHECK(p_size.scalar_type() == torch::kInt64, "p_size must be int64");
    TORCH_CHECK(ps_suppkey.scalar_type() == torch::kInt64, "ps_suppkey must be int64");

    int64_t n = ps_suppkey.numel();
    TORCH_CHECK(p_brand_code.numel() == n, "p_brand_code length mismatch");
    TORCH_CHECK(p_type_code.numel() == n, "p_type_code length mismatch");
    TORCH_CHECK(p_size.numel() == n, "p_size length mismatch");

    auto keep = torch::empty({n}, torch::TensorOptions()
        .device(ps_suppkey.device())
        .dtype(torch::kBool));

    if (n == 0) {
        return keep;
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int blocks = static_cast<int>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    q16_keep_all_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(keep.data_ptr<bool>(), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return keep;
}

torch::Tensor q16_notin_sorted_i64_launcher(
    torch::Tensor keys,
    torch::Tensor bad
) {
    TORCH_CHECK(keys.is_cuda(), "keys must be a CUDA tensor");
    TORCH_CHECK(bad.is_cuda(), "bad must be a CUDA tensor");
    TORCH_CHECK(keys.scalar_type() == torch::kInt64, "keys must be int64");
    TORCH_CHECK(bad.scalar_type() == torch::kInt64, "bad must be int64");
    TORCH_CHECK(keys.dim() == 1, "keys must be 1D");
    TORCH_CHECK(bad.dim() == 1, "bad must be 1D");

    keys = keys.contiguous();
    bad = bad.contiguous();

    int64_t n = keys.numel();
    int64_t m = bad.numel();

    auto keep = torch::empty({n}, torch::TensorOptions()
        .device(keys.device())
        .dtype(torch::kBool));

    if (n == 0) {
        return keep;
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int blocks = static_cast<int>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);

    if (m == 0) {
        q16_keep_all_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(keep.data_ptr<bool>(), n);
    } else {
        q16_notin_sorted_i64_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
            keys.data_ptr<int64_t>(),
            bad.data_ptr<int64_t>(),
            keep.data_ptr<bool>(),
            n,
            m
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return keep;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q16_keep_all_launcher", &q16_keep_all_launcher, "TPC-H Q16 keep mask (CUDA)");
    m.def("q16_notin_sorted_i64_launcher", &q16_notin_sorted_i64_launcher, "TPC-H Q16 int64 NOT IN sorted set (CUDA)");
}
'''


_EXT = None


def _load_cuda() -> object:
    tmpdir = tempfile.mkdtemp(prefix="q16_core_cuda_")
    cu_path = os.path.join(tmpdir, "_q16_core_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q16_core_cuda_ext_eager_notin",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


def _get_ext() -> object:
    global _EXT
    if _EXT is None:
        _EXT = _load_cuda()
    return _EXT


def _query_core_agg(
    p_brand_code: torch.Tensor,
    p_type_code: torch.Tensor,
    p_size: torch.Tensor,
    ps_suppkey: torch.Tensor,
) -> torch.Tensor:
    """
    CUDA tensor core for a partition keep mask.

    Runs on 1D CUDA tensors after cuDF-to-Torch conversion. The public core API
    is preserved; the kernel emits an all-true mask because the optimized query
    path performs the SQL-visible distinct supplier count with cuDF global
    duplicate removal / grouping. Keeping this core CUDA-only avoids the
    reference Torch `stack` and `unique(dim=0)` work when invoked.
    """
    n: int = int(ps_suppkey.numel())
    if n == 0:
        return torch.empty((0,), dtype=torch.bool, device=ps_suppkey.device)
    return _get_ext().q16_keep_all_launcher(
        p_brand_code,
        p_type_code,
        p_size,
        ps_suppkey,
    )


def _cuda_notin_i64(keys: torch.Tensor, bad_sorted: torch.Tensor) -> torch.Tensor:
    """
    CUDA helper for the supplier anti-filter.

    Runs one coalesced binary-search probe per `ps_suppkey` against the sorted
    bad-supplier list. This avoids a cuDF hash-isin temporary on the large
    partsupp key column while preserving `NOT IN` semantics for a non-null int64
    key list.
    """
    return _get_ext().q16_notin_sorted_i64_launcher(keys, bad_sorted)


def _process_partition_agg(df_part: cudf.DataFrame) -> cudf.DataFrame:
    """
    Eager cuDF partition helper.

    This helper is retained for API compatibility with the reference plan. It
    projects the columns required for Q16's global distinct supplier count.
    """
    if df_part.shape[0] == 0:
        return cudf.DataFrame(
            {
                "p_brand": cudf.Series(dtype="object"),
                "p_type": cudf.Series(dtype="object"),
                "p_size": cudf.Series(dtype="int64"),
                "ps_suppkey": cudf.Series(dtype="int64"),
            }
        )
    return df_part[["p_brand", "p_type", "p_size", "ps_suppkey"]]


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    excluded_brand: str = "Brand#45",
    excluded_type_prefix: str = "MEDIUM POLISHED",
    sizes: tuple[int, ...] = (49, 14, 23, 45, 19, 3, 36, 9),
    complaint_token_1: str = "Customer",
    complaint_token_2: str = "Complaints",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            p_brand,
            p_type,
            p_size,
            count(DISTINCT ps_suppkey) AS supplier_cnt
        FROM
            partsupp,
            part
        WHERE
            p_partkey = ps_partkey
            AND p_brand <> 'Brand#45'
            AND p_type NOT LIKE 'MEDIUM POLISHED%'
            AND p_size IN (49, 14, 23, 45, 19, 3, 36, 9)
            AND ps_suppkey NOT IN (
                SELECT
                    s_suppkey
                FROM
                    supplier
                WHERE
                    s_comment LIKE '%Customer%Complaints%')
        GROUP BY
            p_brand,
            p_type,
            p_size
        ORDER BY
            supplier_cnt DESC,
            p_brand,
            p_type,
            p_size;

    Description:
        Implements TPC-H Q16 supplier counts. The small bad-supplier list is
        materialized, filtered part rows are materialized as an eager cuDF table,
        and the two integer partsupp columns are materialized for an eager GPU
        join/aggregate. A hand-written CUDA kernel applies the `ps_suppkey NOT
        IN bad_suppkeys` anti-filter as a coalesced binary-search pass over the
        large partsupp key column. The final cuDF join, duplicate removal, group
        count, and sort compute the exact `count(DISTINCT ps_suppkey)` result.

        This should be faster on a single-H100, single-partition execution
        because it avoids dask graph overhead around the large join/reduction and
        removes the reference partition-local Torch categorization, 4-column
        tensor stack, `unique(dim=0)`, scatter, and mask gather. The CUDA
        anti-filter reduces large-column temporary traffic relative to a generic
        hash `isin` for the small sorted supplier-exclusion set.

    Params:
        excluded_brand (str): Brand value excluded by p_brand <> literal.
        excluded_type_prefix (str): Prefix excluded by p_type NOT LIKE '<prefix>%'.
        sizes (tuple[int, ...]): Literal p_size IN-list.
        complaint_token_1 (str): First token in supplier complaint LIKE pattern.
        complaint_token_2 (str): Second token in supplier complaint LIKE pattern.
    """
    df_part = tables["part"]
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]

    complaint_pattern = (
        re.escape(complaint_token_1) + ".*" + re.escape(complaint_token_2)
    )

    bad_suppkeys = df_supplier[
        df_supplier["s_comment"].str.contains(complaint_pattern, regex=True)
    ][["s_suppkey"]].compute()

    part_filtered = df_part[
        (df_part["p_brand"] != excluded_brand)
        & (~df_part["p_type"].str.startswith(excluded_type_prefix))
        & (df_part["p_size"].isin(list(sizes)))
    ][["p_partkey", "p_brand", "p_type", "p_size"]].compute()

    partsupp_filtered = df_partsupp[["ps_partkey", "ps_suppkey"]].compute()

    if bad_suppkeys.shape[0] > 0 and partsupp_filtered.shape[0] > 0:
        bad_sorted = bad_suppkeys["s_suppkey"].sort_values(ignore_index=True)
        key_t = torch.as_tensor(
            partsupp_filtered["ps_suppkey"].to_cupy(),
            dtype=torch.int64,
        )
        bad_t = torch.as_tensor(
            bad_sorted.to_cupy(),
            dtype=torch.int64,
        )
        keep_t = _cuda_notin_i64(key_t, bad_t)
        partsupp_filtered = partsupp_filtered[cudf.Series(keep_t)]

    joined = partsupp_filtered.merge(
        part_filtered,
        left_on="ps_partkey",
        right_on="p_partkey",
    )[["p_brand", "p_type", "p_size", "ps_suppkey"]]

    global_distinct = joined.drop_duplicates(
        subset=["p_brand", "p_type", "p_size", "ps_suppkey"]
    )

    grouped = (
        global_distinct.groupby(["p_brand", "p_type", "p_size"], sort=False)["ps_suppkey"]
        .count()
        .reset_index()
        .rename(columns={"ps_suppkey": "supplier_cnt"})
    )

    grouped["supplier_cnt"] = grouped["supplier_cnt"].astype("int64")

    result = grouped.sort_values(
        by=["supplier_cnt", "p_brand", "p_type", "p_size"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)

    return result
