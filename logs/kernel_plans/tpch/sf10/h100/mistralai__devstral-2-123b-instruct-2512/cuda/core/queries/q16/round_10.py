import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load
from typing import Tuple

# CUDA device .cu contents, embedded as a string
_CUDA_SOURCE = r'''
// Required PyTorch C++ extension headers
#include <torch/extension.h>
#include <torch/python.h>

#define BLOCK_SIZE 1024

// Kernel: count distinct suppkey per group using shared memory
__global__ void distinct_count_kernel(
    const int64_t* __restrict__ group_ids,
    const int64_t* __restrict__ supp_ids,
    int64_t* __restrict__ out_counts,
    int64_t num_groups,
    int64_t n_elements
) {
    extern __shared__ char shared_mem[];
    int64_t* shared_supp = reinterpret_cast<int64_t*>(shared_mem);

    const int lane_id = threadIdx.x;
    const int warp_id = threadIdx.x / 32;
    const int warp_size = 32;

    int64_t current_group = -1;
    int seen_count = 0;

    for (int64_t idx = blockIdx.x * blockDim.x + lane_id;
         idx < n_elements;
         idx += gridDim.x * blockDim.x) {

        int64_t gid = group_ids[idx];

        if (gid != current_group || current_group == -1) {
            // New group - store previous count and reset
            if (current_group != -1) {
                atomicAdd(&out_counts[current_group], seen_count);
            }

            current_group = gid;
            seen_count = 0;
        }

        // Check if this suppkey is new for the group
        int64_t supp = supp_ids[idx];
        bool is_new = true;

        for (int i = 0; i < seen_count; i++) {
            if (shared_supp[warp_id * warp_size + i] == supp) {
                is_new = false;
                break;
            }
        }

        if (is_new && seen_count < warp_size) {
            shared_supp[warp_id * warp_size + seen_count] = supp;
            seen_count++;
        }
    }

    // Store the count for the last group
    if (current_group != -1) {
        atomicAdd(&out_counts[current_group], seen_count);
    }
}

torch::Tensor distinct_count_launcher(
    torch::Tensor group_ids,
    torch::Tensor supp_ids,
    int64_t num_groups
) {
    TORCH_CHECK(group_ids.scalar_type() == torch::kLong);
    TORCH_CHECK(supp_ids.scalar_type() == torch::kLong);
    auto opt = torch::TensorOptions().dtype(torch::kLong).device(group_ids.device());

    if (!group_ids.is_cuda()) group_ids = group_ids.cuda();
    if (!supp_ids.is_cuda()) supp_ids = supp_ids.cuda();
    group_ids = group_ids.contiguous();
    supp_ids = supp_ids.contiguous();

    int64_t n_elements = group_ids.numel();
    auto out_counts = torch::zeros({num_groups}, opt);

    // Sort by group_id first
    auto sorted_indices = torch::argsort(group_ids, 0, false);
    group_ids = group_ids.index_select(0, sorted_indices);
    supp_ids = supp_ids.index_select(0, sorted_indices);

    int blocks = (n_elements + BLOCK_SIZE - 1) / BLOCK_SIZE;
    size_t smem_size = blocks * 32 * sizeof(int64_t);  // Shared memory per block

    distinct_count_kernel<<<blocks, BLOCK_SIZE, smem_size>>>(
        group_ids.data_ptr<int64_t>(),
        supp_ids.data_ptr<int64_t>(),
        out_counts.data_ptr<int64_t>(),
        num_groups,
        n_elements
    );

    return out_counts;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("distinct_count_launcher", &distinct_count_launcher,
        "Distinct count per group (CUDA).");
}
'''

# Write CUDA to a unique temp directory and build once at import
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
        build_directory=build_dir
    )

# Load extension once
_EXT = _load_cuda()

# Implement _query_core (core-level API: group_ids, supp_ids, num_groups)
def _query_core(
    group_ids: torch.Tensor,
    supp_ids: torch.Tensor,
    num_groups: int,
) -> torch.Tensor:
    """
    Count distinct suppkey per group using CUDA kernel.
    Uses a shared memory approach per warp and atomicAdd for counting.
    """
    return _EXT.distinct_count_launcher(group_ids, supp_ids, num_groups)

# Preserve run_query verbatim as in reference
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
