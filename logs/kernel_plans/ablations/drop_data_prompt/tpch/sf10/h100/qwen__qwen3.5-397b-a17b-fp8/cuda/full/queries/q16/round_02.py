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
#include <thrust/execution_policy.h>
#include <thrust/device_ptr.h>

#define BLOCK_SIZE 1024

struct Pair {
    int64_t group_id;
    int64_t supp_id;
    
    __device__ __host__
    bool operator<(const Pair& other) const {
        if (group_id != other.group_id)
            return group_id < other.group_id;
        return supp_id < other.supp_id;
    }
};

__global__ void copy_to_pairs_kernel(
    Pair* pairs,
    const int64_t* groups,
    const int64_t* supps,
    int64_t n
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        pairs[idx].group_id = groups[idx];
        pairs[idx].supp_id = supps[idx];
    }
}

__global__ void count_distinct_kernel(
    const Pair* __restrict__ pairs,
    unsigned long long int* __restrict__ out_counts,
    int64_t n,
    int64_t num_groups
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        int64_t gid = pairs[idx].group_id;
        int64_t sid = pairs[idx].supp_id;
        
        bool is_new = (idx == 0);
        if (!is_new) {
            is_new = (pairs[idx-1].group_id != gid) || (pairs[idx-1].supp_id != sid);
        }
        
        if (is_new && gid >= 0 && gid < num_groups) {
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
    
    // Allocate pairs array (2 int64_t per pair)
    auto pairs_tensor = torch::empty({n * 2}, torch::dtype(torch::kInt64).device(group_ids.device()));
    Pair* pairs_ptr = reinterpret_cast<Pair*>(pairs_tensor.data_ptr<int64_t>());
    
    const int64_t* g_ptr = group_ids.data_ptr<int64_t>();
    const int64_t* s_ptr = supp_ids.data_ptr<int64_t>();
    
    // Copy to pairs struct on device
    int copy_blocks = (n + 256 - 1) / 256;
    copy_to_pairs_kernel<<<copy_blocks, 256>>>(pairs_ptr, g_ptr, s_ptr, n);
    
    // Sort pairs by (group_id, supp_id)
    thrust::sort(thrust::device, pairs_ptr, pairs_ptr + n);
    
    // Count distinct per group - use unsigned long long for atomicAdd compatibility
    auto counts_ull = torch::zeros({num_groups}, torch::dtype(torch::kInt64).device(group_ids.device()));
    unsigned long long int* counts_ptr = reinterpret_cast<unsigned long long int*>(counts_ull.data_ptr<int64_t>());
    
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    count_distinct_kernel<<<blocks, BLOCK_SIZE>>>(
        pairs_ptr,
        counts_ptr,
        n,
        num_groups
    );
    
    return counts_ull;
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
    Count distinct ps_suppkey per group using fused CUDA kernel.
    
    GPU Execution: Single fused kernel pipeline:
    1. Copy (group_id, supp_id) pairs to interleaved struct array on device
    2. thrust::sort on (group_id, supp_id) - lexicographic order
    3. count_distinct_kernel: each thread checks if its pair is new vs previous,
       atomically increments count for that group if so
    
    Why faster than reference torch.unique:
    - Avoids torch.unique overhead (multiple kernel launches, temporary tensors)
    - Single sort + single counting pass vs unique + scatter_add
    - Coalesced memory access patterns in counting kernel
    - One atomicAdd per unique pair (not per thread in block)
    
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
    - cuDF: String filtering (brand, type, comment pattern), join operations,
            group factorization (strings cannot go to CUDA directly)
    - CUDA: Fused kernel for distinct count per group - sorts (group_id, suppkey)
            pairs then counts unique pairs per group in a single pass
    - Why faster: Replaces torch.unique + scatter_add with single CUDA kernel
                  that sorts and counts in one fused pipeline, reducing HBM traffic
                  and kernel launch overhead
    
    Params:
        tables (dict[str, cudf.DataFrame]): Input tables (part, partsupp, supplier)
        excluded_brand (str): Brand to exclude (default: "Brand#45")
        excluded_type_prefix (str): Type prefix to exclude with NOT LIKE (default: "MEDIUM POLISHED")
        sizes (tuple[int, ...]): Allowed p_size values (default: 8 specific sizes)
        bad_supplier_comment_pattern (str): SQL LIKE pattern for supplier comments to exclude
    
    Returns:
        cudf.DataFrame: Result with columns [p_brand, p_type, p_size, supplier_cnt]
                        sorted by supplier_cnt DESC, p_brand ASC, p_type ASC, p_size ASC
    """
    df_part = tables["part"]
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]

    # --- Filter part table (cuDF - string operations) ---
    part_filtered = df_part[
        (df_part["p_brand"] != excluded_brand)
        & (~df_part["p_type"].str.startswith(excluded_type_prefix))
        & (df_part["p_size"].isin(list(sizes)))
    ][["p_partkey", "p_brand", "p_type", "p_size"]]

    # --- Bad suppliers subquery (cuDF - string regex match) ---
    bad_suppliers = df_supplier[
        df_supplier["s_comment"].str.match(
            bad_supplier_comment_pattern.replace("%", ".*")
        )
    ]["s_suppkey"]

    # --- Filter partsupp: exclude bad suppliers (cuDF) ---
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
    # Factorize composite (p_brand, p_type, p_size) into integer group ids
    group_df = joined[["p_brand", "p_type", "p_size"]].drop_duplicates().reset_index(drop=True)
    group_df["_gid"] = cudf.Series(range(len(group_df)), dtype="int64")

    joined_with_gid = joined.merge(group_df, on=["p_brand", "p_type", "p_size"])

    num_groups = len(group_df)

    # --- Transfer to GPU tensors for CUDA kernel ---
    group_ids_t = torch.as_tensor(
        joined_with_gid["_gid"].to_cupy(), dtype=torch.int64, device="cuda"
    )
    supp_ids_t = torch.as_tensor(
        joined_with_gid["ps_suppkey"].to_cupy(), dtype=torch.int64, device="cuda"
    )

    # --- CUDA kernel: fused sort + distinct count per group ---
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
