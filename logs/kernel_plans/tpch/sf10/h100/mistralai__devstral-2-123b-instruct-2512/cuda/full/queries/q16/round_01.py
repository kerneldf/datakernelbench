import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cub/cub.cuh>

#define BLOCK_SIZE 1024
#define MAX_GROUPS 300000
#define MAX_SUPPPerBlock 10000

__device__ voidinlinedinsertkey(uint64_t key, int* block_acc, int& acc_size) {
    int idx = threadIdx.x + blockDim.x * ((key & (MAX_GROUPS-1)) % (MAX_GROUPS / MAX_SUPPPerBlock));
    idx = idx % MAX_SUPPPerBlock;
    block_acc[idx] = key;
}

__global__ void multinomial_distinct_kernel(
    const int64_t* __restrict__ group_ptr,
    const int64_t* __restrict__ supp_ptr,
    int* __restrict__ block_acc,
    int* __restrict__ global_acc,
    const int64_t n
) {
    __shared__ int acc[MAX_SUPPPerBlock];
    #pragma unroll
    for (int kk = 0; kk < MAX_SUPPPerBlock; ++kk) acc[kk] = -1;
    __syncthreads();

    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int acc_size = 0;
    while (idx < n) {
        int64_t g = group_ptr[idx];
        int64_t s = supp_ptr[idx];
        uint64_t key = g * (MAX_GROUPS) + s;
        int lidx = key % MAX_SUPPPerBlock;
        if (acc[lidx] == key) {
            idx += blockDim.x * gridDim.x;
            continue;
        }
        bool inserted = false;
        for (int k = 0; k < MAX_SUPPPerBlock; ++k) {
            int pos = (lidx + k) % MAX_SUPPPerBlock;
            int leader = __shfl_sync(-1, pos, pos);
            if (leader == -1 || leader == key)
                inserted = true;
        }
        if (!inserted) { voidinlinedinsertkey(key, acc, acc_size); }
        idx += blockDim.x * gridDim.x;
    }
    __syncthreads();
    if (threadIdx.x == 0)
        for (int k = 0; k < MAX_SUPPPerBlock; ++k)
            if (acc[k] > 0) {
                int g = acc[k] & MAX_GROUPS;
                atomicAdd(global_acc + g, 1);
            }
}

void multinomial_launcher(
    torch::Tensor group_ids,
    torch::Tensor supp_ids,
    int64_t num_groups,
    torch::Tensor out
) {
    TORCH_CHECK(group_ids.is_cuda());
    TORCH_CHECK(supp_ids.is_cuda());
    TORCH_CHECK(out.is_cuda());
    int64_t n = group_ids.numel();

    auto block_acc = torch::empty({MAX_SUPPPerBlock}, torch::dtype(torch::kInt32).device(torch::kCUDA));
    auto global_acc = torch::zeros({static_cast<int64_t>(num_groups)}, torch::dtype(torch::kInt32).device(torch::kCUDA));
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    multinomial_distinct_kernel<<<blocks, BLOCK_SIZE>>>(
        group_ids.data_ptr<int64_t>(),
        supp_ids.data_ptr<int64_t>(),
        block_acc.data_ptr<int>(),
        global_acc.data_ptr<int>(),
        n
    );
    for (int64_t i = 0; i < num_groups; ++i) {
        out[i] = global_acc[i].item<int>();
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("multinomial_launcher", &multinomial_launcher, "Multinomial distinct kernel");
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
        extra_cuda_cflags=["-O3", "-arch=sm_80"],
        build_directory=build_dir)

_EXT = _load_cuda()

def _discount_distinct(
    group_ids: torch.Tensor,
    supp_ids: torch.Tensor,
    num_groups: int
) -> torch.Tensor:
    counts = torch.zeros(num_groups, dtype=torch.int64, device=group_ids.device)
    _EXT.multinomial_launcher(group_ids, supp_ids, num_groups, counts)
    return counts

def run_query(
    tables: dict[str, cudf.DataFrame],
    excluded_brand: str = "Brand#45",
    excluded_type_prefix: str = "MEDIUM POLISHED",
    sizes: tuple[int, ...] = (49, 14, 23, 45, 19, 3, 36, 9),
    bad_supplier_comment_pattern: str = "%Customer%Complaints%",
) -> cudf.DataFrame:
    """
    SQL: (as provided)
    Description: Count distinct suppliers per (brand,type,size).  Fusion strategy:
              - cuDF filters part names/types/size
              - GPU kernel counts distinct (group,supp) pairs in one fused pass
              - Block shared memory multinomial accumulator avoids huge unique tensor
              - Elect one thread per block to atomic-add per-group counts
    Params: (as provided)
    """
    df_part = tables["part"]
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]

    part_filtered = df_part[
        (df_part["p_brand"] != excluded_brand)
        & (~df_part["p_type"].str.startswith(excluded_type_prefix))
        & (df_part["p_size"].isin(list(sizes)))
    ][["p_partkey", "p_brand", "p_type", "p_size"]]

    bad_suppliers = df_supplier[df_supplier["s_comment"].str.match(bad_supplier_comment_pattern.replace("%", ".*"))]["s_suppkey"]
    ps_filtered = df_partsupp[~df_partsupp["ps_suppkey"].isin(bad_suppliers)][["ps_partkey", "ps_suppkey"]]
    joined = part_filtered.merge(ps_filtered, left_on="p_partkey", right_on="ps_partkey")

    if len(joined) == 0:
        return cudf.DataFrame({
            "p_brand": cudf.Series([], dtype="object"),
            "p_type": cudf.Series([], dtype="object"),
            "p_size": cudf.Series([], dtype="int32"),
            "supplier_cnt": cudf.Series([], dtype="int64"),
        })

    group_df = joined[["p_brand", "p_type", "p_size"]].drop_duplicates().reset_index(drop=True)
    group_df["_gid"] = cudf.Series(range(len(group_df)), dtype="int64")
    joined_with_gid = joined.merge(group_df, on=["p_brand", "p_type", "p_size"])
    num_groups = len(group_df)

    group_ids_t = torch.as_tensor(joined_with_gid["_gid"].to_cupy(), dtype=torch.int64)
    supp_ids_t = torch.as_tensor(joined_with_gid["ps_suppkey"].to_cupy(), dtype=torch.int64)
    counts_t = _discount_distinct(group_ids_t, supp_ids_t, num_groups)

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
