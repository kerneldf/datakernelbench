import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 256

// Count distinct (group_id, supp_id) pairs per group.
// Inputs are sorted lexicographically by (group_id, supp_id) on host side.
// A pair is the "first" occurrence iff its (gid, sid) differs from the prior row.
// Each thread reads one row + the prior row (or sentinel for idx==0) and atomically
// increments counts[gid] when it is the first occurrence.
__global__ void count_distinct_pairs_kernel(
    const int64_t* __restrict__ gids,
    const int64_t* __restrict__ sids,
    int64_t* __restrict__ counts,
    int64_t n
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    int64_t g = gids[idx];
    int64_t s = sids[idx];
    bool is_first;
    if (idx == 0) {
        is_first = true;
    } else {
        int64_t pg = gids[idx - 1];
        int64_t ps = sids[idx - 1];
        is_first = (pg != g) || (ps != s);
    }
    if (is_first) {
        atomicAdd((unsigned long long*)&counts[g], (unsigned long long)1);
    }
}

torch::Tensor count_distinct_per_group(
    torch::Tensor gids,
    torch::Tensor sids,
    int64_t num_groups
) {
    TORCH_CHECK(gids.scalar_type() == torch::kInt64, "gids must be int64");
    TORCH_CHECK(sids.scalar_type() == torch::kInt64, "sids must be int64");
    if (!gids.is_cuda()) gids = gids.cuda();
    if (!sids.is_cuda()) sids = sids.cuda();
    gids = gids.contiguous();
    sids = sids.contiguous();

    auto opts = torch::TensorOptions().dtype(torch::kInt64).device(gids.device());
    auto counts = torch::zeros({num_groups}, opts);

    int64_t n = gids.numel();
    if (n == 0) return counts;

    int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    count_distinct_pairs_kernel<<<blocks, BLOCK_SIZE>>>(
        gids.data_ptr<int64_t>(),
        sids.data_ptr<int64_t>(),
        counts.data_ptr<int64_t>(),
        n
    );
    return counts;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("count_distinct_per_group", &count_distinct_per_group,
          "Count distinct (gid, sid) pairs per group, given sorted inputs");
}
'''


def _load_cuda():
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
    Count distinct ps_suppkey per group.

    Strategy (memory-bound):
      1. Encode (gid, sid) into a single int64 composite key = gid * (max_sid+1) + sid.
         Since ps_suppkey >= 0 and num_groups is small, this fits comfortably in int64.
      2. Sort the composite key (one pass; torch.sort uses CUB radix sort -> very fast).
      3. Decode back into sorted gid / sid arrays.
      4. Launch a single fused CUDA kernel that walks the sorted arrays and atomically
         bumps counts[gid] on each "first occurrence" boundary (one HBM read pair per row).
    This avoids the O(N) `torch.unique(pairs, dim=0)` row-wise dedup of the reference,
    which builds a 2D tensor and is significantly heavier than a 1D radix sort + boundary
    scan. Compute happens fully on GPU; cuDF/host round-trips are unchanged.
    """
    n = group_ids.numel()
    device = group_ids.device
    if n == 0:
        return torch.zeros(num_groups, dtype=torch.int64, device=device)

    # supp ids are non-negative; pick a stride > max(supp_id).
    max_sid = int(supp_ids.max().item())
    stride = max_sid + 1
    # Composite key fits in int64 as long as num_groups * stride < 2^63.
    composite = group_ids * stride + supp_ids

    # Sort -> first occurrences become detectable as boundary changes.
    composite_sorted, _ = torch.sort(composite)

    # Decode back.
    gids_sorted = composite_sorted.div(stride, rounding_mode="floor")
    sids_sorted = composite_sorted - gids_sorted * stride

    counts = _EXT.count_distinct_per_group(
        gids_sorted.contiguous(), sids_sorted.contiguous(), int(num_groups)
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
