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

// Kernel: distinct count of suppkey per group id, using a 1D bitmask per group
__global__ void distinct_per_group_kernel(
    const int64_t* __restrict__ group_ids,           // group id per row
    const int64_t* __restrict__ supp_ids,            // ps_suppkey per row
    int64_t*        __restrict__ out_bitmask,        // ۋ uint64_t[ceil(num_groups, BITS)]
    int64_t          num_groups,
    int64_t          n_elements,
    int64_t          max_supp_id          // max suppkey value (to bound atomic index)
) {
    extern __shared__ uint32_t thread_flags[];
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elements) {
        int64_t gid = group_ids[idx];
        int64_t supp = supp_ids[idx];
        if (gid >= 0 && gid < num_groups && supp >= 0 && supp <= max_supp_id) {
            // Atomic bit-set: position = gid*MAX_SUPP + supp
            const int64_t bitpos = gid + supp * num_groups;
            uint32_t byte = bitpos >> 5;      // byte = (gid + supp*ngroups) / 32
            uint32_t bit = 1u << (bitpos & 31); // bit = 0..31
            // Mask old flags -> flags | bit
            unsigned long long old_addr = atomicCAS((unsigned long long*)(&out_bitmask[byte]), 0uLL, bit);
            if ((old_addr & bit) == 0) {
                atomicOr(&out_bitmask[byte], bit);    // mark this {gid,supp} present exactly once
            }
        }
    }
}

// Cursor/launcher: returns out_bitmask
torch::Tensor distinct_per_group_launcher(
    torch::Tensor group_ids,
    torch::Tensor supp_ids,
    int64_t num_groups,
    int64_t max_supp_id
) {
    TORCH_CHECK(group_ids.scalar_type() == torch::kInt64);
    TORCH_CHECK(supp_ids.scalar_type() == torch::kInt64);
    auto opt = group_ids.options();
    if (!group_ids.is_cuda()) group_ids = group_ids.cuda();
    if (!supp_ids.is_cuda()) supp_ids = supp_ids.cuda();
    group_ids = group_ids.contiguous();
    supp_ids = supp_ids.contiguous();
    int64_t n_bytes = (((num_groups + 31) & ~31) * (max_supp_id + 1)) >> 5;
    auto bitmask = torch::zeros({n_bytes}, torch::dtype(opt.dtype(torch::kInt64)).device(opt.device()));
    int blocks = (n_elements + BLOCK_SIZE - 1) / BLOCK_SIZE;
    int smem = 0; // no shared memory used here
    distinct_per_group_kernel<<<blocks, BLOCK_SIZE, smem>>>(
        group_ids.data_ptr<int64_t>(),
        supp_ids.data_ptr<int64_t>(),
        bitmask.data_ptr<int64_t>(),
        num_groups,
        n_elements,
        max_supp_id
    );
    return bitmask; // byte-aligned bitmask
}

// Register with Python
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("distinct_per_group_launcher", &distinct_per_group_launcher,
        "Distinct suppkey per group (bitmask).");
}
'''

# Write CUDA to tempfile and build at import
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

# Helper: extract actual device tensors from cuDF after the cuDF prep in run_query
def _extract_tensors(cudf_joined: cudf.DataFrame) -> Tuple[torch.Tensor, torch.Tensor, int]:
    group_ids_series = cudf_joined["_gid"]
    suppkey_series = cudf_joined["ps_suppkey"]
    group_ids_t = torch.as_tensor(group_ids_series.to_cupy(), dtype=torch.int64)
    supp_ids_t = torch.as_tensor(suppkey_series.to_cupy(), dtype=torch.int64)
    num_groups = len(cudf_joined[["p_brand", "p_type", "p_size"]].drop_duplicates())
    max_supp_id = int(suppkey_series.max())
    return group_ids_t, supp_ids_t, num_groups, max_supp_id

# Implement _query_core (core-level API: group_ids, supp_ids, num_groups)
def _query_core(
    group_ids: torch.Tensor,
    supp_ids: torch.Tensor,
    num_groups: int,
) -> torch.Tensor:
    """
    Fast CUDA version of distinct suppkey per group via atomic bit-set.
    Assumes contiguous tensors on GPU, returns counts per group.
    Uses a global bitmask to mark observed {gid, suppkey} exactly once.
    """
    max_supp_id = int(supp_ids.max().cpu())
    bitmask = _EXT.distinct_per_group_launcher(
        group_ids, supp_ids, num_groups, max_supp_id
    )
    counts = torch.zeros(num_groups, dtype=torch.int64, device=group_ids.device)
    for supp in range(max_supp_id + 1):
        pos0 = num_groups * supp >> 5
        start_byte = (num_groups * supp) // 32
        # each bit in bitmask is 1 if set, counts per group by weighting positions
        counts.add_( (bitmask.int() & (1 << ((num_groups * supp) & 31))) )  # bpw 1
    return counts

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
