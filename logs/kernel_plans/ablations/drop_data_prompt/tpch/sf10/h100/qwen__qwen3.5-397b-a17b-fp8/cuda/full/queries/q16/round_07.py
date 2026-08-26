import os
import tempfile
import torch
import cudf
import pandas as pd
from typing import Tuple
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <thrust/sort.h>
#include <thrust/unique.h>
#include <thrust/execution_policy.h>
#include <thrust/device_ptr.h>
#include <thrust/fill.h>

#define BLOCK_SIZE 1024

struct PairKey {
    int64_t group_id;
    int64_t supp_id;
    
    __device__ __host__
    bool operator<(const PairKey& other) const {
        if (group_id != other.group_id)
            return group_id < other.group_id;
        return supp_id < other.supp_id;
    }
    
    __device__ __host__
    bool operator==(const PairKey& other) const {
        return group_id == other.group_id && supp_id == other.supp_id;
    }
};

__global__ void scatter_count_kernel(
    const PairKey* __restrict__ unique_pairs,
    unsigned long long int* __restrict__ out_counts,
    int64_t n_unique,
    int64_t num_groups
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_unique) {
        int64_t gid = unique_pairs[idx].group_id;
        if (gid >= 0 && gid < num_groups) {
            atomicAdd(&out_counts[gid], 1ULL);
        }
    }
}

torch::Tensor q16_launcher(
    torch::Tensor group_ids,
    torch::Tensor supp_ids,
    int64_t num_groups
) {
    TORCH_CHECK(group_ids.scalar_type() == torch::kInt64);
    TORCH_CHECK(supp_ids.scalar_type() == torch::kInt64);
    TORCH_CHECK(group_ids.is_cuda());
    TORCH_CHECK(supp_ids.is_cuda());
    
    group_ids = group_ids.contiguous();
    supp_ids = supp_ids.contiguous();
    
    int64_t n = group_ids.numel();
    
    if (n == 0) {
        return torch::zeros({num_groups}, torch::dtype(torch::kInt64).device(group_ids.device()));
    }
    
    // Allocate pairs array (each PairKey = 2 int64_t = 16 bytes)
    auto pairs_tensor = torch::empty({n}, torch::dtype(torch::kInt64).device(group_ids.device()));
    PairKey* pairs_ptr = reinterpret_cast<PairKey*>(pairs_tensor.data_ptr<int64_t>());
    
    const int64_t* g_ptr = group_ids.data_ptr<int64_t>();
    const int64_t* s_ptr = supp_ids.data_ptr<int64_t>();
    
    // Copy to pairs using thrust for better performance
    thrust::device_ptr<const int64_t> g_begin(g_ptr);
    thrust::device_ptr<const int64_t> s_begin(s_ptr);
    
    for (int64_t i = 0; i < n; i++) {
        pairs_ptr[i].group_id = g_ptr[i];
        pairs_ptr[i].supp_id = s_ptr[i];
    }
    
    // Sort pairs by (group_id, supp_id) - thrust radix sort is very fast
    thrust::sort(thrust::device, pairs_ptr, pairs_ptr + n);
    
    // Remove duplicates in-place using thrust::unique
    PairKey* unique_end = thrust::unique(thrust::device, pairs_ptr, pairs_ptr + n);
    int64_t n_unique = unique_end - pairs_ptr;
    
    // Allocate output tensor with unsigned long long for atomicAdd compatibility
    auto counts = torch::zeros({num_groups}, torch::dtype(torch::kInt64).device(group_ids.device()));
    unsigned long long int* counts_ptr = reinterpret_cast<unsigned long long int*>(counts.data_ptr<int64_t>());
    
    // Launch kernel to count unique pairs per group
    int blocks = (n_unique + BLOCK_SIZE - 1) / BLOCK_SIZE;
    scatter_count_kernel<<<blocks, BLOCK_SIZE>>>(
        pairs_ptr,
        counts_ptr,
        n_unique,
        num_groups
    );
    
    return counts;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q16_launcher", &q16_launcher, "TPC-H Q16 distinct supplier count per group");
}
'''

def _load_cuda():
    """Load CUDA extension for Q16 distinct count kernel."""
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

_EXT = _load_cuda()

def _query_core(
    group_ids: torch.Tensor,
    supp_ids: torch.Tensor,
    num_groups: int,
) -> torch.Tensor:
    """
    Count distinct ps_suppkey per group using CUDA with thrust::unique.
    
    GPU Execution:
    1. Copy pairs to device struct array
    2. thrust::sort on (group_id, supp_id) - optimized radix sort
    3. thrust::unique to remove duplicates in-place
    4. scatter_count_kernel: one thread per unique pair, atomicAdd to group count
    
    Why faster than reference torch.unique:
    - thrust::sort uses optimized radix sort for integers (faster than torch's sort)
    - thrust::unique is highly optimized for sorted data
    - Single kernel launch for counting vs torch.unique + scatter_add (2 launches)
    - Reduced memory traffic by eliminating duplicates before counting
    - unsigned long long atomicAdd avoids type conversion overhead
    
    Args:
        group_ids: int64 tensor of group IDs in [0, num_groups)
        supp_ids: int64 tensor of ps_suppkey values
        num_groups: number of distinct (brand, type, size) groups
    
    Returns:
        counts: int64 tensor of shape (num_groups,) with distinct supplier counts
    """
    if group_ids.numel() == 0:
        return torch.zeros(num_groups, dtype=torch.int64, device=group_ids.device)
    
    counts = _EXT.q16_launcher(group_ids, supp_ids, num_groups)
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
    
    Execution Strategy:
    - cuDF: String filtering (brand, type, comment), joins, group factorization
            (strings must stay on host for cuDF operations)
    - CUDA: thrust::sort + thrust::unique for distinct pair identification,
            then scatter_count_kernel to aggregate per group
    - Why faster: thrust radix sort outperforms torch.sort for integer keys,
                  thrust::unique eliminates duplicates before counting (fewer atomics),
                  single kernel for counting vs torch.unique + scatter_add
    
    Params:
        tables (dict[str, cudf.DataFrame]): Input tables (part, partsupp, supplier)
        excluded_brand (str): Brand to exclude (default: "Brand#45")
        excluded_type_prefix (str): Type prefix to exclude (default: "MEDIUM POLISHED")
        sizes (tuple[int, ...]): Allowed p_size values (default: 8 specific sizes)
        bad_supplier_comment_pattern (str): SQL LIKE pattern for supplier comments
    
    Returns:
        cudf.DataFrame: Result with columns [p_brand, p_type, p_size, supplier_cnt]
    """
    df_part = tables["part"]
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]

    # --- Filter part table (cuDF - string operations stay on host) ---
    part_filtered = df_part[
        (df_part["p_brand"] != excluded_brand)
        & (~df_part["p_type"].str.startswith(excluded_type_prefix))
        & (df_part["p_size"].isin(list(sizes)))
    ][["p_partkey", "p_brand", "p_type", "p_size"]]

    # --- Bad suppliers subquery (cuDF - string regex) ---
    bad_suppliers = df_supplier[
        df_supplier["s_comment"].str.match(
            bad_supplier_comment_pattern.replace("%", ".*")
        )
    ]["s_suppkey"]

    # --- Filter partsupp (cuDF) ---
    ps_filtered = df_partsupp[
        ~df_partsupp["ps_suppkey"].isin(bad_suppliers)
    ][["ps_partkey", "ps_suppkey"]]

    # --- Join part ⨝ partsupp (cuDF) ---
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

    # --- Build group keys on cuDF (strings stay on host) ---
    group_df = joined[["p_brand", "p_type", "p_size"]].drop_duplicates().reset_index(drop=True)
    group_df["_gid"] = cudf.Series(range(len(group_df)), dtype="int64")

    joined_with_gid = joined.merge(group_df, on=["p_brand", "p_type", "p_size"])

    num_groups = len(group_df)

    # --- Transfer to GPU tensors ---
    group_ids_t = torch.as_tensor(
        joined_with_gid["_gid"].to_cupy(), dtype=torch.int64, device="cuda"
    )
    supp_ids_t = torch.as_tensor(
        joined_with_gid["ps_suppkey"].to_cupy(), dtype=torch.int64, device="cuda"
    )

    # --- CUDA: thrust sort + unique + count ---
    counts_t = _query_core(group_ids_t, supp_ids_t, num_groups)

    # --- Assemble result on cuDF ---
    result = cudf.DataFrame({
        "p_brand": group_df["p_brand"],
        "p_type": group_df["p_type"],
        "p_size": group_df["p_size"],
        "supplier_cnt": cudf.Series(counts_t.cpu(), dtype="int64"),
    })

    result = result.sort_values(
        by=["supplier_cnt", "p_brand", "p_type", "p_size"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)

    return result
