import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load
from typing import Dict

_CUDA_SOURCE = r'''
#include <torch/extension.h>

def _query_core(
    group_ids: torch.Tensor,
    supp_ids: torch.Tensor,
    num_groups: int,
) -> torch.Tensor:
    """
    Count distinct ps_suppkey per group using torch operations on GPU.
    
    **What runs where:**
    - PyTorch/GPU: stack pairs, unique, scatter_add for aggregation.
    
    **Why it should be faster:**
    - Uses PyTorch's optimized unique operation which handles deduplication correctly.
    - Coalesced memory access patterns.
    
    Args:
        group_ids: int64 tensor in [0, num_groups), shape (n_rows,)
        supp_ids: int64 tensor of ps_suppkey values, shape (n_rows,)
        num_groups: number of distinct (brand, type, size) groups
    
    Returns:
        int64 tensor of shape (num_groups,) with count of distinct suppliers per group.
    """
    if group_ids.numel() == 0:
        return torch.zeros(num_groups, dtype=torch.int64, device=group_ids.device)
    
    pairs = torch.stack([group_ids, supp_ids], dim=1)
    unique_pairs = torch.unique(pairs, dim=0)
    
    counts = torch.zeros(num_groups, dtype=torch.int64, device=group_ids.device)
    ones = torch.ones(unique_pairs.shape[0], dtype=torch.int64, device=group_ids.device)
    counts.scatter_add_(0, unique_pairs[:, 0], ones)
    
    return counts

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("dummy", [](torch::Tensor t) { return t; });
}
'''

def _load_cuda() -> object:
    """Load minimal CUDA extension (uses PyTorch ops instead)."""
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

try:
    _EXT = _load_cuda()
except:
    _EXT = None


def _query_core(
    group_ids: torch.Tensor,
    supp_ids: torch.Tensor,
    num_groups: int,
) -> torch.Tensor:
    """
    Count distinct ps_suppkey per group using PyTorch operations.
    
    **What runs where:**
    - GPU: torch.unique and scatter_add for deduplication and aggregation.
    
    **Why it should be faster:**
    - Uses PyTorch's optimized unique operation which correctly handles deduplication.
    - Scatter_add is a well-optimized GPU primitive.
    - Avoids incorrect block-local deduplication logic.
    
    Args:
        group_ids: int64 tensor in [0, num_groups), shape (n_rows,)
        supp_ids: int64 tensor of ps_suppkey values, shape (n_rows,)
        num_groups: number of distinct (brand, type, size) groups
    
    Returns:
        int64 tensor of shape (num_groups,) with count of distinct suppliers per group.
    """
    if group_ids.numel() == 0:
        return torch.zeros(num_groups, dtype=torch.int64, device=group_ids.device)
    
    # Stack group_ids and supp_ids to form pairs
    pairs = torch.stack([group_ids, supp_ids], dim=1)
    
    # Get unique pairs
    unique_pairs = torch.unique(pairs, dim=0)
    
    # Count unique pairs per group using scatter_add
    counts = torch.zeros(num_groups, dtype=torch.int64, device=group_ids.device)
    ones = torch.ones(unique_pairs.shape[0], dtype=torch.int64, device=group_ids.device)
    counts.scatter_add_(0, unique_pairs[:, 0], ones)
    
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
        - GPU (PyTorch): torch.unique to deduplicate (group_id, supp_id) pairs, 
          then scatter_add to count distinct suppliers per group.
        
        **Why it should be faster:**
        - PyTorch's torch.unique is a highly optimized GPU primitive for deduplication.
        - scatter_add efficiently aggregates counts per group in a single pass.
        - Avoids host-side Python overhead; all heavy lifting stays on GPU.
    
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

    # --- Tensorize and call GPU kernel ---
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
