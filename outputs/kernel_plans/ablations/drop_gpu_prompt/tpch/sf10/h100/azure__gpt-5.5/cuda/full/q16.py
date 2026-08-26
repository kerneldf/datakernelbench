import os
import tempfile
from typing import Any

import cupy as cp
import cudf
import torch
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <stdint.h>

#define BLOCK_SIZE 256

__global__ void mark_bad_suppliers_kernel(
    const int64_t* __restrict__ bad_supp_ptr,
    unsigned long long* __restrict__ bad_bitmap_ptr,
    int64_t bad_n,
    int64_t max_suppkey
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= bad_n) {
        return;
    }

    int64_t supp = bad_supp_ptr[idx];
    if (supp < 0 || supp > max_suppkey) {
        return;
    }

    int64_t word = supp >> 6;
    unsigned long long mask = 1ULL << (supp & 63);
    atomicOr(bad_bitmap_ptr + word, mask);
}

__global__ void set_distinct_group_supplier_bitmap_kernel(
    const int64_t* __restrict__ group_ids_ptr,
    const int64_t* __restrict__ supp_ids_ptr,
    const unsigned long long* __restrict__ bad_bitmap_ptr,
    unsigned long long* __restrict__ group_bitmap_ptr,
    int64_t n_rows,
    int64_t num_groups,
    int64_t num_words,
    int64_t max_suppkey
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_rows) {
        return;
    }

    int64_t gid = group_ids_ptr[idx];
    int64_t supp = supp_ids_ptr[idx];

    if (gid < 0 || gid >= num_groups || supp < 0 || supp > max_suppkey) {
        return;
    }

    int64_t supp_word = supp >> 6;
    unsigned long long mask = 1ULL << (supp & 63);

    if ((bad_bitmap_ptr[supp_word] & mask) != 0ULL) {
        return;
    }

    int64_t out_word = gid * num_words + supp_word;
    atomicOr(group_bitmap_ptr + out_word, mask);
}

__global__ void count_group_supplier_bitmap_kernel(
    const unsigned long long* __restrict__ group_bitmap_ptr,
    int64_t* __restrict__ counts_ptr,
    int64_t num_groups,
    int64_t num_words
) {
    __shared__ unsigned int partial[BLOCK_SIZE];

    int64_t gid = static_cast<int64_t>(blockIdx.x);
    int tid = threadIdx.x;

    unsigned int local = 0U;
    int64_t base = gid * num_words;

    for (int64_t w = tid; w < num_words; w += blockDim.x) {
        local += static_cast<unsigned int>(__popcll(group_bitmap_ptr[base + w]));
    }

    partial[tid] = local;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        counts_ptr[gid] = static_cast<int64_t>(partial[0]);
    }
}

torch::Tensor q16_count_distinct_launcher(
    torch::Tensor group_ids,
    torch::Tensor supp_ids,
    torch::Tensor bad_supp_ids,
    int64_t num_groups,
    int64_t max_suppkey
) {
    TORCH_CHECK(group_ids.scalar_type() == torch::kInt64, "group_ids must be int64");
    TORCH_CHECK(supp_ids.scalar_type() == torch::kInt64, "supp_ids must be int64");
    TORCH_CHECK(bad_supp_ids.scalar_type() == torch::kInt64, "bad_supp_ids must be int64");
    TORCH_CHECK(group_ids.numel() == supp_ids.numel(), "group_ids and supp_ids must have the same length");
    TORCH_CHECK(num_groups >= 0, "num_groups must be non-negative");
    TORCH_CHECK(max_suppkey >= 0, "max_suppkey must be non-negative");

    if (!group_ids.is_cuda()) {
        group_ids = group_ids.to(torch::kCUDA);
    }
    if (!supp_ids.is_cuda()) {
        supp_ids = supp_ids.to(group_ids.device());
    }
    if (!bad_supp_ids.is_cuda()) {
        bad_supp_ids = bad_supp_ids.to(group_ids.device());
    }
    if (supp_ids.device() != group_ids.device()) {
        supp_ids = supp_ids.to(group_ids.device());
    }
    if (bad_supp_ids.device() != group_ids.device()) {
        bad_supp_ids = bad_supp_ids.to(group_ids.device());
    }

    group_ids = group_ids.contiguous();
    supp_ids = supp_ids.contiguous();
    bad_supp_ids = bad_supp_ids.contiguous();

    c10::cuda::CUDAGuard device_guard(group_ids.device());

    auto opts_i64 = group_ids.options().dtype(torch::kInt64);
    auto counts = torch::zeros({num_groups}, opts_i64);

    if (num_groups == 0) {
        return counts;
    }

    int64_t n_rows = group_ids.numel();
    int64_t bad_n = bad_supp_ids.numel();
    int64_t num_words = (max_suppkey + 64) >> 6;
    if (num_words <= 0) {
        return counts;
    }

    auto bitmap_storage = torch::zeros({num_groups * num_words}, opts_i64);
    auto bad_bitmap_storage = torch::zeros({num_words}, opts_i64);

    unsigned long long* group_bitmap_ptr =
        reinterpret_cast<unsigned long long*>(bitmap_storage.data_ptr<int64_t>());
    unsigned long long* bad_bitmap_ptr =
        reinterpret_cast<unsigned long long*>(bad_bitmap_storage.data_ptr<int64_t>());

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    if (bad_n > 0) {
        int bad_blocks = static_cast<int>((bad_n + BLOCK_SIZE - 1) / BLOCK_SIZE);
        mark_bad_suppliers_kernel<<<bad_blocks, BLOCK_SIZE, 0, stream>>>(
            bad_supp_ids.data_ptr<int64_t>(),
            bad_bitmap_ptr,
            bad_n,
            max_suppkey
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    if (n_rows > 0) {
        int row_blocks = static_cast<int>((n_rows + BLOCK_SIZE - 1) / BLOCK_SIZE);
        set_distinct_group_supplier_bitmap_kernel<<<row_blocks, BLOCK_SIZE, 0, stream>>>(
            group_ids.data_ptr<int64_t>(),
            supp_ids.data_ptr<int64_t>(),
            bad_bitmap_ptr,
            group_bitmap_ptr,
            n_rows,
            num_groups,
            num_words,
            max_suppkey
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    count_group_supplier_bitmap_kernel<<<static_cast<unsigned int>(num_groups), BLOCK_SIZE, 0, stream>>>(
        group_bitmap_ptr,
        counts.data_ptr<int64_t>(),
        num_groups,
        num_words
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return counts;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "q16_count_distinct_launcher",
        &q16_count_distinct_launcher,
        "TPC-H Q16 distinct supplier counts via CUDA supplier bitmaps"
    );
}
'''


def _load_cuda() -> Any:
    """Compile the CUDA extension from the embedded .cu source on disk."""
    tmpdir = tempfile.mkdtemp(prefix="q16_cuda_")
    cu_path = os.path.join(tmpdir, "_q16_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)

    return load(
        name="q16_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )


_EXT = _load_cuda()


def _empty_result() -> cudf.DataFrame:
    """Return the reference-compatible empty cuDF result frame."""
    return cudf.DataFrame(
        {
            "p_brand": cudf.Series([], dtype="object"),
            "p_type": cudf.Series([], dtype="object"),
            "p_size": cudf.Series([], dtype="int32"),
            "supplier_cnt": cudf.Series([], dtype="int64"),
        }
    )


def _query_core(
    group_ids: torch.Tensor,
    supp_ids: torch.Tensor,
    bad_supp_ids: torch.Tensor,
    num_groups: int,
    max_suppkey: int,
) -> torch.Tensor:
    """
    Run the hot distinct-count phase on the GPU in custom CUDA.

    The CUDA launcher builds a compact bad-supplier bitmap, then a
    group-by-supplier bitmap, and finally popcounts one bitmap row per group.
    This avoids the reference PyTorch stack + torch.unique sort-style path and
    replaces it with coalesced scans plus atomic bit sets over a bounded
    supplier-key domain.
    """
    return _EXT.q16_count_distinct_launcher(
        group_ids,
        supp_ids,
        bad_supp_ids,
        int(num_groups),
        int(max_suppkey),
    )


def run_query(
    tables: dict[str, cudf.DataFrame],
    excluded_brand: str = "Brand#45",
    excluded_type_prefix: str = "MEDIUM POLISHED",
    sizes: tuple[int, ...] = (49, 14, 23, 45, 19, 3, 36, 9),
    bad_supplier_comment_pattern: str = "%Customer%Complaints%",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT p_brand, p_type, p_size, count(DISTINCT ps_suppkey) AS supplier_cnt
        FROM partsupp, part
        WHERE p_partkey = ps_partkey
          AND p_brand <> 'Brand#45'
          AND p_type NOT LIKE 'MEDIUM POLISHED%'
          AND p_size IN (49, 14, 23, 45, 19, 3, 36, 9)
          AND ps_suppkey NOT IN (
              SELECT s_suppkey FROM supplier WHERE s_comment LIKE '%Customer%Complaints%')
        GROUP BY p_brand, p_type, p_size
        ORDER BY supplier_cnt DESC, p_brand, p_type, p_size;

    Description:
        TPC-H Q16. cuDF performs string predicates, the part/partsupp join, and
        final ordering because those operations involve string columns and table
        reshaping. The hot distinct-count aggregation runs in hand-written CUDA:
        suppliers marked by the subquery are stored in a bitmap, each joined
        (group, supplier) row atomically sets one bit in a group-local supplier
        bitmap, and a final CUDA kernel popcounts each group. This is faster
        than the reference torch.unique path for this query shape because it
        avoids materializing pair rows for a global unique/sort and uses the
        small bounded supplier-key domain.

    Params:
        tables: Dictionary containing cuDF DataFrames named "part", "partsupp",
            and "supplier".
        excluded_brand: Brand value excluded by p_brand <> excluded_brand.
        excluded_type_prefix: Prefix excluded by p_type NOT LIKE 'prefix%'.
        sizes: Allowed p_size values.
        bad_supplier_comment_pattern: SQL LIKE pattern for supplier comments to
            exclude; interpreted like the reference by replacing '%' with '.*'
            and applying cuDF str.match.
    """
    df_part = tables["part"]
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]

    part_mask = (
        (df_part["p_brand"] != excluded_brand)
        & (~df_part["p_type"].str.startswith(excluded_type_prefix))
        & (df_part["p_size"].isin(list(sizes)))
    )
    part_filtered = df_part.loc[
        part_mask, ["p_partkey", "p_brand", "p_type", "p_size"]
    ]

    if len(part_filtered) == 0:
        return _empty_result()

    group_df = (
        part_filtered[["p_brand", "p_type", "p_size"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    num_groups = len(group_df)
    if num_groups == 0:
        return _empty_result()

    group_df["_gid"] = cudf.Series(cp.arange(num_groups, dtype=cp.int64))

    part_with_gid = part_filtered.merge(
        group_df, on=["p_brand", "p_type", "p_size"]
    )[["p_partkey", "_gid"]]

    joined = part_with_gid.merge(
        df_partsupp[["ps_partkey", "ps_suppkey"]],
        left_on="p_partkey",
        right_on="ps_partkey",
    )[["_gid", "ps_suppkey"]]

    if len(joined) == 0:
        return _empty_result()

    bad_suppliers = df_supplier[
        df_supplier["s_comment"].str.match(
            bad_supplier_comment_pattern.replace("%", ".*")
        )
    ]["s_suppkey"]

    max_suppkey = int(joined["ps_suppkey"].max())
    if max_suppkey < 0:
        return _empty_result()

    group_ids_t = torch.as_tensor(joined["_gid"].to_cupy(), dtype=torch.int64)
    supp_ids_t = torch.as_tensor(joined["ps_suppkey"].to_cupy(), dtype=torch.int64)

    if len(bad_suppliers) > 0:
        bad_supp_ids_t = torch.as_tensor(bad_suppliers.to_cupy(), dtype=torch.int64)
    else:
        bad_supp_ids_t = torch.empty(
            (0,), dtype=torch.int64, device=group_ids_t.device
        )

    counts_t = _query_core(
        group_ids_t,
        supp_ids_t,
        bad_supp_ids_t,
        num_groups,
        max_suppkey,
    )

    torch.cuda.synchronize(counts_t.device)
    counts_cp = cp.from_dlpack(counts_t)

    result = cudf.DataFrame(
        {
            "p_brand": group_df["p_brand"],
            "p_type": group_df["p_type"],
            "p_size": group_df["p_size"],
            "supplier_cnt": cudf.Series(counts_cp, dtype="int64"),
        }
    )

    result = result[result["supplier_cnt"] > 0]
    if len(result) == 0:
        return _empty_result()

    result = result.sort_values(
        by=["supplier_cnt", "p_brand", "p_type", "p_size"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)

    return result
