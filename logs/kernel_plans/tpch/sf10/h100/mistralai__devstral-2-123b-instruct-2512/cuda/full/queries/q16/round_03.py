import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>

#define BLOCK_SIZE 512
#define MAX_PAIRS_PER_BLOCK 8192

__global__ void distinct_count_kernel(
    const unsigned long long* __restrict__ group_ids,
    const unsigned long long* __restrict__ supp_ids,
    unsigned long long* __restrict__ counts,
    const unsigned long long n
) {
    __shared__ unsigned long long shared_acc[MAX_PAIRS_PER_BLOCK];
    __shared__ unsigned long long pair_count;
    if (threadIdx.x == 0) pair_count = 0;
    __syncthreads();

    unsigned long long idx = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    if (idx < n) {
        unsigned long long g = group_ids[idx];
        unsigned long long s = supp_ids[idx];
        unsigned long long key = g * 10000000ULL + s;

        // Check if this key already exists in shared memory
        bool found = false;
        for (unsigned long long i = 0; i < pair_count; i++) {
            if (shared_acc[i] == key) {
                found = true;
                break;
            }
        }

        if (!found) {
            unsigned long long pos = atomicAdd(&pair_count, 1);
            if (pos < MAX_PAIRS_PER_BLOCK) {
                shared_acc[pos] = key;
            }
        }
    }
    __syncthreads();

    // Reduce unique pairs to counts
    if (threadIdx.x == 0) {
        for (unsigned long long i = 0; i < pair_count; i++) {
            unsigned long long g = shared_acc[i] / 10000000ULL;
            atomicAdd(&counts[g], 1ULL);
        }
    }
}

void distinct_count_launcher(
    torch::Tensor group_ids_,
    torch::Tensor supp_ids_,
    torch::Tensor counts_
) {
    auto group_ids = group_ids_.to(torch::kUInt64);
    auto supp_ids = supp_ids_.to(torch::kUInt64);
    auto counts = counts_.to(torch::kUInt64);

    unsigned long long n = group_ids.numel();

    dim3 blocks((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    dim3 threads(BLOCK_SIZE);

    distinct_count_kernel<<<blocks, threads>>>(
        group_ids.data_ptr<unsigned long long>(),
        supp_ids.data_ptr<unsigned long long>(),
        counts.data_ptr<unsigned long long>(),
        n
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("distinct_count_launcher", &distinct_count_launcher, "Distinct count launcher");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q16cuda_")
    cu_path = os.path.join(tmpdir, "_k.cu")
    build_dir = os.path.join(tmpdir, "b")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f: f.write(_CUDA_SOURCE)
    return load(
        name="q16_cuda", sources=[cu_path],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        build_directory=build_dir)

_EXT = _load_cuda()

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
    Description: Counts distinct suppliers per (brand, type, size) using a fused CUDA kernel that avoids materializing
                 a huge intermediate unique tensor. Strings/firms are processed with cuDF, and numeric aggregation
                 happens on GPU with one coalesced pass: each block tracks unique (group, supp) pairs in shared memory
                 and atomically accumulates per-group counts using 64-bit unsigned integers.
    Params:
        excluded_brand: brand name to exclude
        excluded_type_prefix: type prefix to exclude (LIKE 'prefix%')
        sizes: allowed p_size values
        bad_supplier_comment_pattern: pattern to match supplier comments to exclude
    """
    df_part = tables["part"]
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]

    # Filter part table
    part_filtered = df_part[
        (df_part["p_brand"] != excluded_brand)
        & (~df_part["p_type"].str.startswith(excluded_type_prefix))
        & (df_part["p_size"].isin(list(sizes)))
    ][["p_partkey", "p_brand", "p_type", "p_size"]]

    # Find bad suppliers
    bad_suppliers = df_supplier[df_supplier["s_comment"].str.match(
        bad_supplier_comment_pattern.replace("%", ".*")
    )]["s_suppkey"]

    # Filter partsupp
    ps_filtered = df_partsupp[
        ~df_partsupp["ps_suppkey"].isin(bad_suppliers)
    ][["ps_partkey", "ps_suppkey"]]

    # Join filtered tables
    joined = part_filtered.merge(ps_filtered, left_on="p_partkey", right_on="ps_partkey")

    if len(joined) == 0:
        return cudf.DataFrame({
            "p_brand": cudf.Series([], dtype="object"),
            "p_type": cudf.Series([], dtype="object"),
            "p_size": cudf.Series([], dtype="int32"),
            "supplier_cnt": cudf.Series([], dtype="int64"),
        })

    # Create integer group IDs for (brand, type, size)
    group_df = joined[["p_brand", "p_type", "p_size"]].drop_duplicates().reset_index(drop=True)
    group_df["_gid"] = cudf.Series(range(len(group_df)), dtype="int64")
    joined_with_gid = joined.merge(group_df, on=["p_brand", "p_type", "p_size"])
    num_groups = len(group_df)

    # Move data to GPU
    group_ids_t = torch.as_tensor(joined_with_gid["_gid"].to_cupy(), dtype=torch.int64).cuda()
    supp_ids_t = torch.as_tensor(joined_with_gid["ps_suppkey"].to_cupy(), dtype=torch.int64).cuda()
    counts_t = torch.zeros(num_groups, dtype=torch.int64, device="cuda")

    # Launch CUDA kernel
    _EXT.distinct_count_launcher(group_ids_t, supp_ids_t, counts_t)

    # Build result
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
