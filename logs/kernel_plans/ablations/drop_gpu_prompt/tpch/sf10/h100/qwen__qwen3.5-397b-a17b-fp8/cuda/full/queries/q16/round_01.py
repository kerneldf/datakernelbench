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
#include <thrust/reduce.h>
#include <thrust/scatter.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/iterator/constant_iterator.h>
#include <thrust/tuple.h>
#include <thrust/device_ptr.h>

using namespace thrust;

void q16_launcher(
    torch::Tensor group_ids,
    torch::Tensor supp_ids,
    int64_t num_groups,
    torch::Tensor out_counts
) {
    TORCH_CHECK(group_ids.is_cuda(), "group_ids must be CUDA");
    TORCH_CHECK(supp_ids.is_cuda(), "supp_ids must be CUDA");
    TORCH_CHECK(out_counts.is_cuda(), "out_counts must be CUDA");
    TORCH_CHECK(group_ids.scalar_type() == torch::kLong, "group_ids must be int64");
    TORCH_CHECK(supp_ids.scalar_type() == torch::kLong, "supp_ids must be int64");
    TORCH_CHECK(out_counts.scalar_type() == torch::kLong, "out_counts must be int64");

    int64_t n = group_ids.numel();
    if (n == 0 || num_groups == 0) {
        return;
    }

    auto opts = group_ids.options();
    auto d_gids = group_ids.contiguous();
    auto d_sids = supp_ids.contiguous();
    
    // Raw pointers
    long long* gid_ptr = d_gids.data_ptr<long long>();
    long long* sid_ptr = d_sids.data_ptr<long long>();

    // Wrap in thrust device pointers
    auto gid_begin = make_device_ptr(gid_ptr);
    auto sid_begin = make_device_ptr(sid_ptr);

    // Create zip iterator for sorting (gid, sid)
    auto zip_begin = make_zip_iterator(make_tuple(gid_begin, sid_begin));
    auto zip_end = zip_begin + n;

    // Sort by (gid, sid)
    sort(zip_begin, zip_end);

    // Unique (gid, sid)
    // Predicate: tuples are equal if both elements are equal
    auto unique_end = unique(
        zip_begin, 
        zip_end,
        [] __device__ (const tuple<long long, long long>& a, const tuple<long long, long long>& b) {
            return get<0>(a) == get<0>(b) && get<1>(a) == get<1>(b);
        }
    );

    int64_t num_unique = distance(zip_begin, unique_end);
    if (num_unique == 0) {
        return;
    }

    // Prepare buffers for reduce_by_key output
    // Max possible unique groups is num_groups
    auto d_temp_gids_t = torch::empty({num_groups}, opts);
    auto d_temp_counts_t = torch::empty({num_groups}, opts);
    
    long long* temp_gid_ptr = d_temp_gids_t.data_ptr<long long>();
    long long* temp_counts_ptr = d_temp_counts_t.data_ptr<long long>();

    auto temp_gid_begin = make_device_ptr(temp_gid_ptr);
    auto temp_counts_begin = make_device_ptr(temp_counts_ptr);

    // Reduce by key on the unique gids
    // Keys: first element of zip iterator (gid)
    // Values: constant 1
    auto unique_zip_begin = zip_begin;
    // We need to extract just the key from the zip iterator for reduce_by_key
    // transform_iterator to get get<0>(tuple)
    auto key_begin = make_transform_iterator(unique_zip_begin, [] __device__ (const tuple<long long, long long>& t) {
        return get<0>(t);
    });
    
    auto val_begin = make_constant_iterator<long long>(1);

    auto reduce_end = reduce_by_key(
        key_begin,
        key_begin + num_unique,
        val_begin,
        temp_gid_begin,
        temp_counts_begin
    );

    int64_t num_reduced = distance(temp_gid_begin, reduce_end.second);

    // Scatter counts into out_counts at indices given by temp_gids
    // out_counts is already zero-initialized from Python
    auto out_ptr = make_device_ptr(out_counts.data_ptr<long long>());
    
    scatter(
        temp_gid_begin,
        temp_gid_begin + num_reduced,
        temp_counts_begin,
        out_ptr
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q16_launcher", &q16_launcher, "TPC-H Q16 distinct count aggregation (CUDA)");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q16_cuda_")
    cu_path = os.path.join(tmpdir, "_q16_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    
    # H100 uses sm_90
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
    Count distinct ps_suppkey per group using CUDA.
    Replaces reference torch.unique + scatter_add with fused thrust operations.
    """
    if num_groups == 0 or group_ids.numel() == 0:
        return torch.zeros(0, dtype=torch.int64, device=group_ids.device)
    
    out_counts = torch.zeros(num_groups, dtype=torch.int64, device=group_ids.device)
    _EXT.q16_launcher(group_ids, supp_ids, num_groups, out_counts)
    return out_counts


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
    Description: TPC-H Q16 — count distinct suppliers per (brand, type, size).
                 cuDF handles string filtering and joins. CUDA (Thrust) handles 
                 the heavy distinct-count aggregation via sort+unique+reduce, 
                 avoiding intermediate tensor allocations and multiple kernel launches.
    Params:
        excluded_brand (str): brand to exclude.
        excluded_type_prefix (str): type prefix to exclude (LIKE 'prefix%').
        sizes (tuple[int, ...]): allowed p_size values.
        bad_supplier_comment_pattern (str): SQL LIKE pattern for supplier comments to exclude.
    """
    df_part = tables["part"]
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]

    # --- Filter part table (cuDF) ---
    part_filtered = df_part[
        (df_part["p_brand"] != excluded_brand)
        & (~df_part["p_type"].str.startswith(excluded_type_prefix))
        & (df_part["p_size"].isin(list(sizes)))
    ][["p_partkey", "p_brand", "p_type", "p_size"]]

    # --- Bad suppliers (subquery) (cuDF) ---
    # Convert SQL LIKE '%...%' to regex '.*...*'
    regex_pattern = bad_supplier_comment_pattern.replace("%", ".*")
    bad_suppliers = df_supplier[
        df_supplier["s_comment"].str.match(regex_pattern)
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

    # --- Build group keys (cuDF) ---
    # Factorize composite (p_brand, p_type, p_size) into integer group ids.
    group_df = joined[["p_brand", "p_type", "p_size"]].drop_duplicates().reset_index(drop=True)
    group_df["_gid"] = cudf.Series(range(len(group_df)), dtype="int64")

    joined_with_gid = joined.merge(group_df, on=["p_brand", "p_type", "p_size"])

    num_groups = len(group_df)

    # --- Move to GPU Tensors ---
    group_ids_t = torch.as_tensor(joined_with_gid["_gid"].to_cupy(), dtype=torch.int64)
    supp_ids_t = torch.as_tensor(joined_with_gid["ps_suppkey"].to_cupy(), dtype=torch.int64)

    # --- CUDA Aggregation ---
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
