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
// Input is sorted by (group_id, supp_id). For each row, count it iff
// it differs from the previous row OR is the first row of its group.
__global__ void count_distinct_sorted_kernel(
    const int64_t* __restrict__ group_ids,
    const int64_t* __restrict__ supp_ids,
    int64_t* __restrict__ counts,
    int64_t n
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    int64_t g = group_ids[idx];
    int64_t s = supp_ids[idx];
    bool is_new;
    if (idx == 0) {
        is_new = true;
    } else {
        int64_t pg = group_ids[idx - 1];
        int64_t ps = supp_ids[idx - 1];
        is_new = (pg != g) || (ps != s);
    }
    if (is_new) {
        atomicAdd((unsigned long long*)&counts[g], (unsigned long long)1);
    }
}

torch::Tensor count_distinct_sorted(
    torch::Tensor group_ids,
    torch::Tensor supp_ids,
    int64_t num_groups
) {
    TORCH_CHECK(group_ids.scalar_type() == torch::kInt64);
    TORCH_CHECK(supp_ids.scalar_type() == torch::kInt64);
    if (!group_ids.is_cuda()) group_ids = group_ids.cuda();
    if (!supp_ids.is_cuda()) supp_ids = supp_ids.cuda();
    group_ids = group_ids.contiguous();
    supp_ids = supp_ids.contiguous();
    int64_t n = group_ids.numel();
    auto opts = torch::TensorOptions().dtype(torch::kInt64).device(group_ids.device());
    auto counts = torch::zeros({num_groups}, opts);
    if (n == 0) return counts;
    int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    count_distinct_sorted_kernel<<<blocks, BLOCK_SIZE>>>(
        group_ids.data_ptr<int64_t>(),
        supp_ids.data_ptr<int64_t>(),
        counts.data_ptr<int64_t>(),
        n
    );
    return counts;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("count_distinct_sorted", &count_distinct_sorted,
          "Count distinct (group, supp) pairs from sorted inputs");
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
    Count distinct ps_suppkey per group using a CUDA kernel.

    Strategy: sort the (group_id, supp_id) pairs lexicographically using a
    single composite int64 key, then a fused CUDA kernel counts each row
    iff it differs from its predecessor (i.e. it's a new distinct pair),
    with one atomicAdd per distinct pair into the per-group count buffer.
    This is one HBM pass after the sort, vs. the reference which builds an
    Nx2 stack, runs `torch.unique(dim=0)` (multi-pass), then scatter_add.

    Runs on GPU. Returns int64 tensor of length num_groups.
    """
    n = group_ids.numel()
    if n == 0:
        return torch.zeros(num_groups, dtype=torch.int64, device=group_ids.device)

    # Build a composite int64 key = group_id * (max_supp+1) + supp_id.
    # ps_suppkey at SF=10 is < 1e6; group_id < ~10k; product fits in int64 easily.
    max_supp = int(supp_ids.max().item()) + 1
    if max_supp < 1:
        max_supp = 1
    composite = group_ids * max_supp + supp_ids
    # Sort composite; use the permutation to align supp_ids/group_ids in sorted order.
    sorted_comp, perm = torch.sort(composite)
    sorted_groups = group_ids.index_select(0, perm).contiguous()
    sorted_supps = supp_ids.index_select(0, perm).contiguous()

    counts = _EXT.count_distinct_sorted(sorted_groups, sorted_supps, num_groups)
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

    Description:
        TPC-H Q16. cuDF handles string filters, the supplier anti-join, the
        part⨝partsupp join, and group factorization (these are
        string-heavy / hash-heavy and best left to cuDF). The hot path —
        counting DISTINCT (group_id, ps_suppkey) pairs across millions of
        rows — runs in a fused CUDA kernel: sort once by composite key,
        then one HBM pass with one atomicAdd per distinct pair into a tiny
        per-group buffer. This replaces `torch.unique(stack, dim=0)`
        followed by `scatter_add`, which is multi-pass and allocates large
        temporary tensors.

    Params:
        excluded_brand: brand to exclude.
        excluded_type_prefix: type prefix to exclude (LIKE 'prefix%').
        sizes: allowed p_size values.
        bad_supplier_comment_pattern: SQL LIKE pattern for supplier comments.
    """
    df_part = tables["part"]
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]

    # Filter part (cuDF strings + isin).
    part_filtered = df_part[
        (df_part["p_brand"] != excluded_brand)
        & (~df_part["p_type"].str.startswith(excluded_type_prefix))
        & (df_part["p_size"].isin(list(sizes)))
    ][["p_partkey", "p_brand", "p_type", "p_size"]]

    # Bad suppliers (regex on small table).
    bad_suppliers = df_supplier[
        df_supplier["s_comment"].str.match(
            bad_supplier_comment_pattern.replace("%", ".*")
        )
    ]["s_suppkey"]

    # Filter partsupp via anti-join on bad supplier list.
    ps_filtered = df_partsupp[
        ~df_partsupp["ps_suppkey"].isin(bad_suppliers)
    ][["ps_partkey", "ps_suppkey"]]

    # Join part ⨝ partsupp.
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

    # Factorize composite group key in cuDF (strings stay GPU-side here).
    group_df = (
        joined[["p_brand", "p_type", "p_size"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    group_df["_gid"] = cudf.Series(range(len(group_df)), dtype="int64")
    joined_with_gid = joined.merge(group_df, on=["p_brand", "p_type", "p_size"])

    num_groups = len(group_df)

    group_ids_t = torch.as_tensor(
        joined_with_gid["_gid"].to_cupy(), dtype=torch.int64
    )
    supp_ids_t = torch.as_tensor(
        joined_with_gid["ps_suppkey"].to_cupy(), dtype=torch.int64
    )

    counts_t = _query_core(group_ids_t, supp_ids_t, num_groups)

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
