import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load
from typing import Dict

_CUDA_SOURCE = r'''
#include <torch/extension.h>

#define BLOCK_SIZE 1024

__global__ void distinct_pairs_kernel(
    const int64_t* __restrict__ group_ids,
    const int64_t* __restrict__ supp_ids,
    int64_t* __restrict__ unique_pairs,
    int64_t* __restrict__ pair_count,
    int64_t n_elements,
    int64_t num_groups,
    int64_t max_supp_id
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n_elements) {
        int64_t gid = group_ids[idx];
        int64_t sid = supp_ids[idx];
        
        if (gid >= 0 && gid < num_groups && sid >= 0) {
            int64_t composite = gid * (max_supp_id + 2) + sid;
            int64_t pos = atomicAdd(pair_count, 1LL);
            if (pos < n_elements) {
                unique_pairs[pos] = composite;
            }
        }
    }
}

__global__ void sort_and_count_kernel(
    int64_t* __restrict__ pairs,
    int64_t* __restrict__ out_counts,
    int64_t n_pairs,
    int64_t num_groups,
    int64_t max_supp_id
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n_pairs) {
        int64_t composite = pairs[idx];
        int64_t gid = composite / (max_supp_id + 2);
        
        if (gid >= 0 && gid < num_groups) {
            int64_t is_unique = 1;
            if (idx > 0) {
                int64_t prev = pairs[idx - 1];
                if (prev == composite) {
                    is_unique = 0;
                }
            }
            if (is_unique) {
                atomicAdd((unsigned long long*)(&out_counts[gid]), 1ULL);
            }
        }
    }
}

void distinct_count_launcher(
    torch::Tensor group_ids,
    torch::Tensor supp_ids,
    torch::Tensor out_counts,
    int64_t num_groups,
    int64_t max_supp_id
) {
    TORCH_CHECK(group_ids.scalar_type() == torch::kInt64);
    TORCH_CHECK(supp_ids.scalar_type() == torch::kInt64);
    TORCH_CHECK(out_counts.scalar_type() == torch::kInt64);
    TORCH_CHECK(group_ids.is_cuda());
    TORCH_CHECK(supp_ids.is_cuda());
    TORCH_CHECK(out_counts.is_cuda());
    
    group_ids = group_ids.contiguous();
    supp_ids = supp_ids.contiguous();
    out_counts = out_counts.contiguous();
    
    int64_t n = group_ids.numel();
    
    auto unique_pairs = torch::zeros({n}, group_ids.options());
    auto pair_count = torch::zeros({1}, group_ids.options());
    
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    distinct_pairs_kernel<<<blocks, BLOCK_SIZE>>>(
        group_ids.data_ptr<int64_t>(),
        supp_ids.data_ptr<int64_t>(),
        unique_pairs.data_ptr<int64_t>(),
        pair_count.data_ptr<int64_t>(),
        n,
        num_groups,
        max_supp_id
    );
    
    int64_t actual_pairs = pair_count.item<int64_t>();
    
    if (actual_pairs > 0) {
        auto pairs_slice = unique_pairs.slice(0, 0, actual_pairs);
        auto sorted_pairs = torch::sort(pairs_slice).values;
        
        int blocks2 = (actual_pairs + BLOCK_SIZE - 1) / BLOCK_SIZE;
        sort_and_count_kernel<<<blocks2, BLOCK_SIZE>>>(
            sorted_pairs.data_ptr<int64_t>(),
            out_counts.data_ptr<int64_t>(),
            actual_pairs,
            num_groups,
            max_supp_id
        );
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("distinct_count_launcher", &distinct_count_launcher, 
          "Count distinct suppliers per group (TPC-H Q16)");
}
'''

def _load_cuda() -> object:
    """Load CUDA extension for distinct count aggregation."""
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
    Count distinct ps_suppkey per group using CUDA kernel.
    
    **What runs where:**
    - CUDA device: fused kernel that builds composite (group_id, supp_id) keys,
      collects all pairs, sorts them, and counts unique pairs per group.
    
    **Why it should be faster:**
    - Avoids eager Python torch.unique overhead by collecting pairs in GPU memory,
      then sorting and counting uniqueness in a single fused CUDA pass.
    - Coalesced global memory access for both input tensors.
    - GPU-resident sorting + counting eliminates host-device round trips.
    
    Args:
        group_ids: int64 tensor in [0, num_groups), shape (n_rows,)
        supp_ids: int64 tensor of ps_suppkey values, shape (n_rows,)
        num_groups: number of distinct (brand, type, size) groups
    
    Returns:
        int64 tensor of shape (num_groups,) with count of distinct suppliers per group.
    """
    if group_ids.numel() == 0:
        return torch.zeros(num_groups, dtype=torch.int64, device=group_ids.device)
    
    max_supp_id = torch.max(supp_ids).item() if supp_ids.numel() > 0 else 0
    
    counts = torch.zeros(num_groups, dtype=torch.int64, device=group_ids.device)
    
    _EXT.distinct_count_launcher(group_ids, supp_ids, counts, num_groups, max_supp_id)
    
    return counts


def run_query(
    tables: Dict[str, cudf.DataFrame],
    excluded_brand: str = "Brand#45",
    excluded_type_prefix: str = "MEDIUM POLISHED",
    sizes: tuple = (49, 14, 23, 45, 19, 3, 36, 9),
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
        TPC-H Q16 — count distinct suppliers per (brand, type, size) with filters on part
        attributes and excluding suppliers whose comment matches a complaint pattern.
        
        **What runs where:**
        - cuDF: filter part table, filter supplier (bad comments), filter partsupp (bad suppliers),
          join part ⨝ partsupp, factorize group keys, merge back.
        - CUDA: fused kernel pipeline collecting composite (group_id, supp_id) pairs,
          sorting them, then counting unique pairs per group.
        
        **Why it should be faster:**
        - CUDA kernel pipeline collects and sorts pairs entirely on GPU, avoiding host overhead.
        - GPU sort + count uniqueness in fused passes minimizes temporary allocations.
        - Coalesced I/O on input tensors; atomic operations aggregate results efficiently.
    
    Params:
        excluded_brand (str): brand to exclude (e.g., 'Brand#45').
        excluded_type_prefix (str): type prefix to exclude (LIKE 'prefix%').
        sizes (tuple): allowed p_size values.
        bad_supplier_comment_pattern (str): SQL LIKE pattern for supplier comments (use '%' wildcards).
    
    Returns:
        cudf.DataFrame with columns [p_brand, p_type, p_size, supplier_cnt], 
        sorted by supplier_cnt DESC, then p_brand, p_type, p_size ASC.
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

    # --- Build group keys on cuDF side (strings can't go to torch) ---
    # Factorize composite (p_brand, p_type, p_size) into integer group ids.
    group_df = joined[["p_brand", "p_type", "p_size"]].drop_duplicates().reset_index(drop=True)
    group_df["_gid"] = cudf.Series(range(len(group_df)), dtype="int64")

    joined_with_gid = joined.merge(group_df, on=["p_brand", "p_type", "p_size"])

    num_groups = len(group_df)

    # --- Tensorize and call CUDA kernel ---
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
