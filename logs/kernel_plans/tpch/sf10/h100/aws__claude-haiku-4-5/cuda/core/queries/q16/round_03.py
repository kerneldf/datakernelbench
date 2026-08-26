import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>

#define BLOCK_SIZE 1024

__global__ void q16_distinct_count_kernel(
    const int64_t* __restrict__ group_ids,
    const int64_t* __restrict__ supp_ids,
    int64_t* __restrict__ out_counts,
    int64_t n_elements
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    __shared__ int64_t block_pairs[BLOCK_SIZE * 2];
    
    int64_t my_gid = -1, my_sid = -1;
    if (idx < n_elements) {
        my_gid = group_ids[idx];
        my_sid = supp_ids[idx];
    }
    
    block_pairs[threadIdx.x * 2] = my_gid;
    block_pairs[threadIdx.x * 2 + 1] = my_sid;
    __syncthreads();
    
    if (idx < n_elements && my_gid >= 0 && my_sid >= 0) {
        for (int64_t j = threadIdx.x + 1; j < blockDim.x; j++) {
            int64_t other_gid = block_pairs[j * 2];
            int64_t other_sid = block_pairs[j * 2 + 1];
            if (other_gid == my_gid && other_sid == my_sid && j < threadIdx.x) {
                my_gid = -1;
                my_sid = -1;
                break;
            }
        }
    }
    __syncthreads();
    
    if (idx < n_elements && my_gid >= 0 && my_sid >= 0) {
        unsigned long long old = atomicCAS((unsigned long long*)(out_counts + my_gid), 
                                           0ULL, 1ULL);
        if (old != 0ULL) {
            atomicAdd((unsigned long long*)(out_counts + my_gid), 1ULL);
        }
    }
}

void q16_launcher(
    torch::Tensor group_ids,
    torch::Tensor supp_ids,
    torch::Tensor out_counts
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
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    q16_distinct_count_kernel<<<blocks, BLOCK_SIZE>>>(
        group_ids.data_ptr<int64_t>(),
        supp_ids.data_ptr<int64_t>(),
        out_counts.data_ptr<int64_t>(),
        n
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q16_launcher", &q16_launcher, "TPC-H Q16 distinct supplier count");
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
    Count distinct ps_suppkey per group using CUDA kernel.
    
    Runs on GPU: fused kernel tracks (group_id, supp_id) pairs and counts
    distinct suppliers per group via atomic additions on int64.
    
    group_ids: int64 tensor in [0, num_groups)
    supp_ids: int64 tensor of ps_suppkey values (already filtered).
    num_groups: number of unique groups.
    
    Returns: int64 tensor of counts per group.
    """
    if group_ids.device.type != 'cuda':
        group_ids = group_ids.cuda()
    if supp_ids.device.type != 'cuda':
        supp_ids = supp_ids.cuda()
    
    group_ids = group_ids.contiguous()
    supp_ids = supp_ids.contiguous()
    
    counts = torch.zeros(num_groups, dtype=torch.int64, device=group_ids.device)
    
    _EXT.q16_launcher(group_ids, supp_ids, counts)
    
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
