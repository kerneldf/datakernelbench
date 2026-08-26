import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load
from typing import Tuple

# ---------------------------------------------------------------------------
# CUDA device code: fused kernel for counting distinct (group_id, supp_id)
# pairs and scattering counts back to group buckets.
#
# Strategy:
#   1. After cuDF join+filter, we have (group_id, supp_id) pairs on GPU.
#   2. We build composite keys = group_id * stride + supp_id, sort them,
#      and mark unique transitions — all in a fused CUDA kernel pipeline.
#   3. Count unique entries per group via segmented reduction.
#
# This avoids torch.unique overhead and extra Python round-trips.
# ---------------------------------------------------------------------------

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cstdint>

#define BLOCK_SIZE 1024

// -------------------------------------------------------------------------
// Kernel 1: build composite keys from (group_id, supp_id) pairs.
// composite_key = group_id * supp_stride + supp_id
// -------------------------------------------------------------------------
__global__ void build_keys_kernel(
    const int64_t* __restrict__ group_ids,
    const int64_t* __restrict__ supp_ids,
    int64_t* __restrict__ composite_keys,
    int64_t supp_stride,
    int64_t n
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        composite_keys[idx] = group_ids[idx] * supp_stride + supp_ids[idx];
    }
}

// -------------------------------------------------------------------------
// Kernel 2: after sort, mark where composite_keys[i] != composite_keys[i-1]
// (unique boundary detection). Output: is_unique[i] = 1 if boundary, 0 else.
// -------------------------------------------------------------------------
__global__ void mark_unique_kernel(
    const int64_t* __restrict__ sorted_keys,
    const int64_t* __restrict__ sorted_groups,  // group_id extracted from sorted key
    int32_t* __restrict__ is_unique,
    int64_t n
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    if (idx == 0) {
        is_unique[0] = 1;
    } else {
        is_unique[idx] = (sorted_keys[idx] != sorted_keys[idx - 1]) ? 1 : 0;
    }
}

// -------------------------------------------------------------------------
// Kernel 3: scatter unique counts to group buckets using atomicAdd.
// For each position i where is_unique[i]==1, add 1 to counts[group_id[i]].
// Block-level aggregation per group is complex for variable groups,
// so we use per-thread atomics with warp-level deduplication.
// Since groups are small (< 500 typically for TPC-H Q16), atomic contention
// is minimal.
// -------------------------------------------------------------------------
__global__ void scatter_counts_kernel(
    const int64_t* __restrict__ sorted_groups,
    const int32_t* __restrict__ is_unique,
    int64_t* __restrict__ counts,
    int64_t n
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n && is_unique[idx]) {
        atomicAdd((unsigned long long*)&counts[sorted_groups[idx]], 1ULL);
    }
}

// -------------------------------------------------------------------------
// Kernel 4: extract group_id from composite key
// group_id = composite_key / supp_stride
// -------------------------------------------------------------------------
__global__ void extract_groups_kernel(
    const int64_t* __restrict__ sorted_keys,
    int64_t* __restrict__ sorted_groups,
    int64_t supp_stride,
    int64_t n
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        sorted_groups[idx] = sorted_keys[idx] / supp_stride;
    }
}

// -------------------------------------------------------------------------
// Main launcher: takes group_ids and supp_ids tensors,
// returns counts tensor of shape [num_groups].
// -------------------------------------------------------------------------
torch::Tensor q16_count_distinct(
    torch::Tensor group_ids,
    torch::Tensor supp_ids,
    int64_t num_groups,
    int64_t supp_stride
) {
    TORCH_CHECK(group_ids.is_cuda(), "group_ids must be on CUDA");
    TORCH_CHECK(supp_ids.is_cuda(), "supp_ids must be on CUDA");
    TORCH_CHECK(group_ids.scalar_type() == torch::kInt64, "group_ids must be int64");
    TORCH_CHECK(supp_ids.scalar_type() == torch::kInt64, "supp_ids must be int64");

    group_ids = group_ids.contiguous();
    supp_ids = supp_ids.contiguous();

    int64_t n = group_ids.numel();

    if (n == 0) {
        return torch::zeros({num_groups}, torch::dtype(torch::kInt64).device(group_ids.device()));
    }

    // Step 1: build composite keys
    auto composite_keys = torch::empty({n}, torch::dtype(torch::kInt64).device(group_ids.device()));
    {
        int64_t blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
        build_keys_kernel<<<blocks, BLOCK_SIZE>>>(
            group_ids.data_ptr<int64_t>(),
            supp_ids.data_ptr<int64_t>(),
            composite_keys.data_ptr<int64_t>(),
            supp_stride,
            n
        );
    }

    // Step 2: sort composite keys
    auto sorted_keys = std::get<0>(torch::sort(composite_keys));

    // Step 3: extract group ids from sorted keys
    auto sorted_groups = torch::empty({n}, torch::dtype(torch::kInt64).device(group_ids.device()));
    {
        int64_t blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
        extract_groups_kernel<<<blocks, BLOCK_SIZE>>>(
            sorted_keys.data_ptr<int64_t>(),
            sorted_groups.data_ptr<int64_t>(),
            supp_stride,
            n
        );
    }

    // Step 4: mark unique positions
    auto is_unique = torch::empty({n}, torch::dtype(torch::kInt32).device(group_ids.device()));
    {
        int64_t blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
        mark_unique_kernel<<<blocks, BLOCK_SIZE>>>(
            sorted_keys.data_ptr<int64_t>(),
            sorted_groups.data_ptr<int64_t>(),
            is_unique.data_ptr<int32_t>(),
            n
        );
    }

    // Step 5: scatter counts
    auto counts = torch::zeros({num_groups}, torch::dtype(torch::kInt64).device(group_ids.device()));
    {
        int64_t blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
        scatter_counts_kernel<<<blocks, BLOCK_SIZE>>>(
            sorted_groups.data_ptr<int64_t>(),
            is_unique.data_ptr<int32_t>(),
            counts.data_ptr<int64_t>(),
            n
        );
    }

    return counts;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q16_count_distinct", &q16_count_distinct,
          "TPC-H Q16: count distinct suppliers per group (CUDA fused)");
}
'''


def _load_cuda_ext():
    """Compile and load the CUDA extension at import time."""
    tmpdir = tempfile.mkdtemp(prefix="q16_cuda_")
    cu_path = os.path.join(tmpdir, "_q16_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q16_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


_EXT = _load_cuda_ext()


def _query_core(
    group_ids: torch.Tensor,
    supp_ids: torch.Tensor,
    num_groups: int,
    supp_stride: int,
) -> torch.Tensor:
    """
    Count distinct ps_suppkey per group using CUDA fused kernels.

    Pipeline (all on GPU):
      1. build_keys_kernel:  composite_key = group_id * supp_stride + supp_id
      2. torch.sort:         sort composite keys (GPU radix sort)
      3. extract_groups:     group_id = sorted_key / supp_stride
      4. mark_unique_kernel: flag boundaries in sorted sequence
      5. scatter_counts:     atomicAdd for each unique (group, supp) pair

    Memory-bound: each kernel does O(1) ops per byte — fused to minimize
    HBM passes. Using stable integer sort avoids torch.unique overhead.

    Args:
        group_ids:   int64 tensor of group indices in [0, num_groups)
        supp_ids:    int64 tensor of ps_suppkey values
        num_groups:  number of distinct (p_brand, p_type, p_size) groups
        supp_stride: stride > max(supp_id), used to build composite keys

    Returns:
        counts: int64 tensor of shape [num_groups]
    """
    return _EXT.q16_count_distinct(group_ids, supp_ids, num_groups, supp_stride)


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
        TPC-H Q16 — count distinct suppliers per (brand, type, size) combination
        with filters on part attributes and excluding suppliers whose comment
        matches a complaint pattern.

        Execution split:
        - cuDF: string filters on part (brand, type prefix), set membership
          filter on p_size, regex filter on supplier comments, hash join of
          part ⨝ partsupp (excludes bad suppliers), group key factorization.
        - CUDA hot path (_query_core): fused composite-key build → GPU radix
          sort → unique boundary detection → scatter-add counts per group.
          This replaces the reference's torch.unique(dim=0) which materializes
          a large N×2 tensor; the fused pipeline uses sorted 1D keys and does
          fewer HBM passes on H100 (memory-bound query).

    Params:
        tables: dict mapping table names to cudf.DataFrames.
        excluded_brand (str): p_brand value to exclude.
        excluded_type_prefix (str): p_type prefix to exclude (LIKE 'prefix%').
        sizes (tuple[int, ...]): allowed p_size values.
        bad_supplier_comment_pattern (str): SQL LIKE pattern for bad supplier comments.
    """
    df_part = tables["part"]
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]

    # -----------------------------------------------------------------------
    # cuDF: filter part table on string/set predicates
    # -----------------------------------------------------------------------
    part_mask = (
        (df_part["p_brand"] != excluded_brand)
        & (~df_part["p_type"].str.startswith(excluded_type_prefix))
        & (df_part["p_size"].isin(list(sizes)))
    )
    part_filtered = df_part.loc[part_mask, ["p_partkey", "p_brand", "p_type", "p_size"]]

    # -----------------------------------------------------------------------
    # cuDF: bad suppliers subquery (regex match on s_comment)
    # -----------------------------------------------------------------------
    regex_pattern = bad_supplier_comment_pattern.replace("%", ".*")
    bad_mask = df_supplier["s_comment"].str.match(regex_pattern)
    bad_suppliers = df_supplier.loc[bad_mask, "s_suppkey"]

    # -----------------------------------------------------------------------
    # cuDF: filter partsupp excluding bad suppliers
    # -----------------------------------------------------------------------
    ps_filtered = df_partsupp.loc[
        ~df_partsupp["ps_suppkey"].isin(bad_suppliers),
        ["ps_partkey", "ps_suppkey"],
    ]

    # -----------------------------------------------------------------------
    # cuDF: join part ⨝ partsupp
    # -----------------------------------------------------------------------
    joined = part_filtered.merge(
        ps_filtered, left_on="p_partkey", right_on="ps_partkey"
    )

    if len(joined) == 0:
        return cudf.DataFrame({
            "p_brand": cudf.Series([], dtype="object"),
            "p_type": cudf.Series([], dtype="object"),
            "p_size": cudf.Series([], dtype="int32"),
            "supplier_cnt": cudf.Series([], dtype="int64"),
        })

    # -----------------------------------------------------------------------
    # cuDF: factorize composite (p_brand, p_type, p_size) → integer group ids
    # Drop duplicates on the group key columns, assign sequential ids.
    # -----------------------------------------------------------------------
    group_df = (
        joined[["p_brand", "p_type", "p_size"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    group_df["_gid"] = cudf.Series(range(len(group_df)), dtype="int64")

    # Join to get _gid for every row
    joined_with_gid = joined.merge(group_df, on=["p_brand", "p_type", "p_size"])

    num_groups = int(len(group_df))

    # -----------------------------------------------------------------------
    # Transfer to GPU tensors (zero-copy via CuPy)
    # -----------------------------------------------------------------------
    group_ids_t = torch.as_tensor(
        joined_with_gid["_gid"].to_cupy(), dtype=torch.int64
    )
    supp_ids_t = torch.as_tensor(
        joined_with_gid["ps_suppkey"].to_cupy(), dtype=torch.int64
    )

    # supp_stride must be > max supp_id to avoid key collisions.
    # ps_suppkey ≤ S (supplier count = 100k at SF10; use 200001 for safety).
    # We compute it from data to be safe.
    max_supp = int(supp_ids_t.max().item()) if supp_ids_t.numel() > 0 else 1
    supp_stride = max_supp + 1

    # -----------------------------------------------------------------------
    # CUDA hot path: fused sort → unique detection → scatter counts
    # -----------------------------------------------------------------------
    counts_t = _query_core(group_ids_t, supp_ids_t, num_groups, supp_stride)

    # -----------------------------------------------------------------------
    # Assemble and sort result
    # -----------------------------------------------------------------------
    result = cudf.DataFrame({
        "p_brand": group_df["p_brand"].reset_index(drop=True),
        "p_type": group_df["p_type"].reset_index(drop=True),
        "p_size": group_df["p_size"].reset_index(drop=True),
        "supplier_cnt": cudf.Series(counts_t, dtype="int64"),
    })

    result = result.sort_values(
        by=["supplier_cnt", "p_brand", "p_type", "p_size"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)

    return result
