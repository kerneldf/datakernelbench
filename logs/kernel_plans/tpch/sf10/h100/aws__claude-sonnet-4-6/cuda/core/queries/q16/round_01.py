import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load
from typing import Tuple

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cstdint>

// ---------------------------------------------------------------------------
// Q16: count distinct (group_id, supp_id) pairs per group.
//
// Strategy:
//   1. Build composite keys: key = group_id * stride + supp_id  (int64)
//   2. Sort keys (thrust-style via torch sort)
//   3. Count unique keys per group using a single pass kernel
//
// This CUDA kernel implements step 3: given sorted composite keys,
// mark each position where the key changes (unique detection), then
// use atomicAdd to increment per-group counts.
// ---------------------------------------------------------------------------

#define BLOCK_SIZE 1024

// Kernel: count unique composite keys per group.
// sorted_keys: sorted int64 array of composite keys (group_id * stride + supp_id)
// sorted_group_ids: corresponding group_id for each sorted key
// out_counts: int64 array of size num_groups (zeroed before call)
// n: number of elements
__global__ void count_distinct_kernel(
    const int64_t* __restrict__ sorted_keys,
    const int64_t* __restrict__ sorted_group_ids,
    int64_t* __restrict__ out_counts,
    int64_t n
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // A key is "unique" if it differs from the previous key (or is the first element)
    bool is_unique = (idx == 0) || (sorted_keys[idx] != sorted_keys[idx - 1]);
    if (is_unique) {
        int64_t gid = sorted_group_ids[idx];
        atomicAdd((unsigned long long*)&out_counts[gid], 1ULL);
    }
}

// Launcher: takes group_ids and supp_ids tensors, returns counts per group.
torch::Tensor q16_launcher(
    torch::Tensor group_ids,   // int64, shape [N]
    torch::Tensor supp_ids,    // int64, shape [N]
    int64_t num_groups,
    int64_t max_supp_id        // max value of supp_id (for stride)
) {
    TORCH_CHECK(group_ids.scalar_type() == torch::kInt64, "group_ids must be int64");
    TORCH_CHECK(supp_ids.scalar_type() == torch::kInt64, "supp_ids must be int64");
    TORCH_CHECK(group_ids.is_cuda(), "group_ids must be on CUDA");
    TORCH_CHECK(supp_ids.is_cuda(), "supp_ids must be on CUDA");

    group_ids = group_ids.contiguous();
    supp_ids = supp_ids.contiguous();

    int64_t n = group_ids.numel();
    if (n == 0) {
        return torch::zeros({num_groups}, torch::TensorOptions().dtype(torch::kInt64).device(group_ids.device()));
    }

    // Build composite keys: stride = max_supp_id + 1
    int64_t stride = max_supp_id + 1;
    auto composite_keys = group_ids * stride + supp_ids;  // shape [N], int64

    // Sort composite keys; argsort to also get sorted group_ids
    auto sorted_result = composite_keys.sort(0, false);  // ascending
    auto sorted_keys = std::get<0>(sorted_result).contiguous();
    auto sorted_indices = std::get<1>(sorted_result).contiguous();
    auto sorted_group_ids = group_ids.index_select(0, sorted_indices).contiguous();

    // Output counts
    auto out_counts = torch::zeros({num_groups},
        torch::TensorOptions().dtype(torch::kInt64).device(group_ids.device()));

    int64_t blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    count_distinct_kernel<<<blocks, BLOCK_SIZE>>>(
        sorted_keys.data_ptr<int64_t>(),
        sorted_group_ids.data_ptr<int64_t>(),
        out_counts.data_ptr<int64_t>(),
        n
    );

    cudaDeviceSynchronize();
    return out_counts;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q16_launcher", &q16_launcher,
          "TPC-H Q16: count distinct (group_id, supp_id) pairs per group (CUDA)");
}
'''


def _load_cuda():
    """Load CUDA extension for Q16 distinct-count kernel."""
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
    )


_EXT = _load_cuda()


def _query_core(
    group_ids: torch.Tensor,
    supp_ids: torch.Tensor,
    num_groups: int,
) -> torch.Tensor:
    """
    Count distinct ps_suppkey per group using a fused CUDA kernel.

    What runs where:
      - Composite key construction + sort: PyTorch/CUDA ops on GPU
      - Unique detection + per-group counting: custom CUDA kernel on GPU
        (one kernel pass over sorted keys, atomicAdd per unique key)

    Why faster than reference:
      - Reference uses torch.unique(pairs, dim=0) which is expensive for large inputs
        (sorts N×2 matrix). We instead build a 1D composite key, sort once, then
        detect transitions in a single kernel pass — fewer operations and less memory.
      - The count kernel uses atomicAdd (acceptable here since num_groups is small
        relative to N, reducing contention) and avoids the scatter_add overhead
        on top of the unique operation.

    group_ids: int64 tensor in [0, num_groups)
    supp_ids: int64 tensor of ps_suppkey values (already filtered).
    num_groups: number of distinct groups.
    Returns: int64 tensor of shape [num_groups] with distinct suppkey counts.
    """
    if group_ids.numel() == 0:
        return torch.zeros(num_groups, dtype=torch.int64, device=group_ids.device)

    # Compute max supp_id for safe stride
    max_supp_id = int(supp_ids.max().item())

    counts = _EXT.q16_launcher(
        group_ids.contiguous(),
        supp_ids.contiguous(),
        num_groups,
        max_supp_id,
    )
    return counts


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
    Description: TPC-H Q16 — count distinct suppliers per (brand, type, size) with
                 filters on part attributes and excluding suppliers whose comment
                 matches a complaint pattern.
    Params:
        excluded_brand (str): brand to exclude.
        excluded_type_prefix (str): type prefix to exclude (LIKE 'prefix%').
        sizes (tuple[int, ...]): allowed p_size values.
        bad_supplier_comment_pattern (str): SQL LIKE pattern for supplier comments to exclude.
    """
    df_part = tables["part"]
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]

    # --- Filter part table ---
    part_filtered = df_part[
        (df_part["p_brand"] != excluded_brand)
        & (~df_part["p_type"].str.startswith(excluded_type_prefix))
        & (df_part["p_size"].isin(list(sizes)))
    ][["p_partkey", "p_brand", "p_type", "p_size"]]

    # --- Bad suppliers (subquery) ---
    bad_suppliers = df_supplier[
        df_supplier["s_comment"].str.match(
            bad_supplier_comment_pattern.replace("%", ".*")
        )
    ]["s_suppkey"]

    # --- Filter partsupp: exclude bad suppliers ---
    ps_filtered = df_partsupp[
        ~df_partsupp["ps_suppkey"].isin(bad_suppliers)
    ][["ps_partkey", "ps_suppkey"]]

    # --- Join part ⨝ partsupp ---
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

    # --- Build group keys on host/cuDF side (strings can't go to torch) ---
    # Factorize composite (p_brand, p_type, p_size) into integer group ids.
    group_df = joined[["p_brand", "p_type", "p_size"]].drop_duplicates().reset_index(drop=True)
    group_df["_gid"] = cudf.Series(range(len(group_df)), dtype="int64")

    joined_with_gid = joined.merge(group_df, on=["p_brand", "p_type", "p_size"])

    num_groups = len(group_df)

    group_ids_t = torch.as_tensor(joined_with_gid["_gid"].to_cupy(), dtype=torch.int64)
    supp_ids_t = torch.as_tensor(joined_with_gid["ps_suppkey"].to_cupy(), dtype=torch.int64)

    counts_t = _query_core(group_ids_t, supp_ids_t, num_groups)

    # --- Assemble result ---
    result = cudf.DataFrame({
        "p_brand": group_df["p_brand"],
        "p_type": group_df["p_type"],
        "p_size": group_df["p_size"],
        "supplier_cnt": cudf.Series(counts_t, dtype="int64"),
    })

    result = result.sort_values(
        by=["supplier_cnt", "p_brand", "p_type", "p_size"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)

    return result
