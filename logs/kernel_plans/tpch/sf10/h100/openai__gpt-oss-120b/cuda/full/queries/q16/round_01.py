import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

# ----------------------------------------------------------------------
# CUDA source string containing the fused distinct‑count kernel and launcher
# ----------------------------------------------------------------------
_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include <thrust/unique.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/functional.h>
#include <thrust/for_each.h>
#include <thrust/transform.h>

#define BLOCK_SIZE 1024

// ------------------------------------------------------------------
// Helper: lexicographic less for zip iterator (thrust::sort works out‑of‑the‑box)
// ------------------------------------------------------------------
struct pair_equal {
    __host__ __device__
    bool operator()(const thrust::tuple<int64_t, int64_t> &a,
                    const thrust::tuple<int64_t, int64_t> &b) const {
        return thrust::get<0>(a) == thrust::get<0>(b) &&
               thrust::get<1>(a) == thrust::get<1>(b);
    }
};

/*
 * distinct_counts_launcher
 *
 * Input:
 *   group_ids  : int64 tensor, length N, values in [0, num_groups)
 *   supp_ids   : int64 tensor, length N
 *   num_groups : total number of distinct groups (int64, host scalar)
 *
 * Output:
 *   int64 tensor of shape (num_groups,) where each entry is the count of
 *   distinct supplier ids for that group.
 *
 * Strategy (all on GPU, using Thrust):
 *   1. Zip (group, supp) into a zip iterator and lexicographically sort.
 *   2. Remove duplicate (group, supp) pairs with thrust::unique.
 *   3. Reduce by key on the remaining group column, summing a constant 1
 *      => distinct count per group (only for groups that appear).
 *   4. Scatter the reduced counts into a dense result vector of size num_groups.
 *
 * This is a fully fused, memory‑bound pipeline (single global pass over the
 * input data, then a cheap reduction).  It replaces the torch‑unique based
 * Python implementation with a hand‑written CUDA + Thrust version.
 */
torch::Tensor distinct_counts_launcher(
    torch::Tensor group_ids,
    torch::Tensor supp_ids,
    int64_t num_groups)
{
    TORCH_CHECK(group_ids.is_cuda() && supp_ids.is_cuda(),
                "inputs must be CUDA tensors");
    TORCH_CHECK(group_ids.dtype() == torch::kInt64 &&
                supp_ids.dtype()   == torch::kInt64,
                "inputs must be int64");

    // ensure contiguous memory
    group_ids = group_ids.contiguous();
    supp_ids  = supp_ids.contiguous();

    const int64_t N = group_ids.numel();

    // ------------------------------------------------------------------
    // 1) Zip + sort lexicographically (group first, then supplier)
    // ------------------------------------------------------------------
    auto gid_ptr = thrust::device_pointer_cast(group_ids.data_ptr<int64_t>());
    auto sid_ptr = thrust::device_pointer_cast(supp_ids.data_ptr<int64_t>());
    auto zip_begin = thrust::make_zip_iterator(thrust::make_tuple(gid_ptr, sid_ptr));
    auto zip_end   = zip_begin + N;

    thrust::sort(zip_begin, zip_end);          // lexicographic sort

    // ------------------------------------------------------------------
    // 2) Unique to drop duplicate (group, supp) pairs
    // ------------------------------------------------------------------
    auto uniq_end = thrust::unique(zip_begin, zip_end, pair_equal());
    const int64_t uniq_len = uniq_end - zip_begin;
    if (uniq_len == 0) {
        // no rows survive -> return zeroed counts
        auto opts = torch::TensorOptions().dtype(torch::kInt64).device(group_ids.device());
        return torch::zeros({num_groups}, opts);
    }

    // ------------------------------------------------------------------
    // 3) Split the zipped pairs into a flat group vector (keys) for reduce_by_key
    // ------------------------------------------------------------------
    thrust::device_vector<int64_t> uniq_groups(uniq_len);
    thrust::transform(zip_begin,
                      zip_begin + uniq_len,
                      uniq_groups.begin(),
                      [] __device__(const thrust::tuple<int64_t,int64_t>& tup) {
                          return thrust::get<0>(tup);
                      });

    // constant value 1 for each distinct (group, supp) pair
    thrust::device_vector<int64_t> ones(uniq_len, 1);

    // output buffers for reduced keys and counts
    thrust::device_vector<int64_t> out_keys(num_groups);
    thrust::device_vector<int64_t> out_counts(num_groups);

    // ------------------------------------------------------------------
    // 4) Reduce by key (group) => distinct supplier count per appearing group
    // ------------------------------------------------------------------
    auto reduce_end = thrust::reduce_by_key(
        uniq_groups.begin(),
        uniq_groups.end(),
        ones.begin(),
        out_keys.begin(),
        out_counts.begin()
    );
    const int64_t out_len = reduce_end.first - out_keys.begin();

    // ------------------------------------------------------------------
    // 5) Scatter the reduced results into a dense result vector
    // ------------------------------------------------------------------
    auto opts = torch::TensorOptions().dtype(torch::kInt64).device(group_ids.device());
    torch::Tensor result = torch::zeros({num_groups}, opts);

    // Use a simple thrust::for_each to write each (group, count) pair
    thrust::for_each(
        thrust::make_counting_iterator<int64_t>(0),
        thrust::make_counting_iterator<int64_t>(out_len),
        [out_keys_ptr = thrust::raw_pointer_cast(out_keys.data()),
         out_counts_ptr = thrust::raw_pointer_cast(out_counts.data()),
         result_ptr = result.data_ptr<int64_t>()] __device__(int64_t i) {
            int64_t g = out_keys_ptr[i];
            int64_t c = out_counts_ptr[i];
            result_ptr[g] = c;
        });

    return result;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("distinct_counts_launcher",
          &distinct_counts_launcher,
          "Count distinct supplier ids per group (CUDA + Thrust)");
}
'''

# ----------------------------------------------------------------------
# Load / compile the CUDA extension (once per interpreter)
# ----------------------------------------------------------------------
def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q16_cuda_")
    cu_path = os.path.join(tmpdir, "q16_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q16_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],   # H100 (sm_90)
        verbose=False,
        build_directory=build_dir,
        with_cuda=True,
    )

# The compiled extension module, cached at import time
_EXT = _load_cuda()

# ----------------------------------------------------------------------
# Core distinct‑count implementation that dispatches to the CUDA launcher
# ----------------------------------------------------------------------
def _query_core(group_ids: torch.Tensor,
                supp_ids: torch.Tensor,
                num_groups: int) -> torch.Tensor:
    """
    GPU‑accelerated distinct‑count:
    * group_ids : int64 tensor of shape (N,) – group identifier for each row
    * supp_ids  : int64 tensor of shape (N,) – supplier key for each row
    * num_groups: total number of groups (int)

    Returns a int64 tensor of shape (num_groups,) with the distinct supplier
    count per group.
    """
    return _EXT.distinct_counts_launcher(group_ids, supp_ids, num_groups)


# ----------------------------------------------------------------------
# Public query entry point – unchanged signature (full‑level optimisation)
# ----------------------------------------------------------------------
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
        The string‑heavy filters and the join are performed with cuDF, which
        efficiently handles columnar string predicates and the equality join.
        After the join we materialise only the integer columns required for the
        aggregation: a *group identifier* (derived from (brand, type, size))
        and the supplier key.  These two int64 columns are transferred to
        PyTorch tensors and the distinct‑count per group is computed by a fused
        CUDA + Thrust kernel (`_query_core`).  This eliminates the multiple
        Python‑level kernel launches of the reference implementation and reduces
        the number of HBM passes to a single coalesced scan, yielding a faster
        execution on H100.
    Params:
        excluded_brand (str): brand value to exclude.
        excluded_type_prefix (str): prefix for p_type to exclude (LIKE 'prefix%').
        sizes (tuple[int, ...]): allowed p_size values.
        bad_supplier_comment_pattern (str): LIKE pattern for supplier comments to exclude.
    Returns:
        cudf.DataFrame with columns:
            p_brand (object), p_type (object), p_size (int32), supplier_cnt (int64)
        sorted as specified by the query.
    """
    df_part = tables["part"]
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]

    # ------------------------------------------------------------------
    # 1) Filter `part`
    # ------------------------------------------------------------------
    part_filtered = df_part[
        (df_part["p_brand"] != excluded_brand)
        & (~df_part["p_type"].str.startswith(excluded_type_prefix))
        & (df_part["p_size"].isin(list(sizes)))
    ][["p_partkey", "p_brand", "p_type", "p_size"]]

    # ------------------------------------------------------------------
    # 2) Identify bad suppliers (sub‑query)
    # ------------------------------------------------------------------
    bad_suppliers = df_supplier[
        df_supplier["s_comment"].str.match(
            bad_supplier_comment_pattern.replace("%", ".*")
        )
    ]["s_suppkey"]

    # ------------------------------------------------------------------
    # 3) Filter `partsupp` to exclude bad suppliers
    # ------------------------------------------------------------------
    ps_filtered = df_partsupp[
        ~df_partsupp["ps_suppkey"].isin(bad_suppliers)
    ][["ps_partkey", "ps_suppkey"]]

    # ------------------------------------------------------------------
    # 4) Join the filtered tables
    # ------------------------------------------------------------------
    joined = part_filtered.merge(ps_filtered,
                                 left_on="p_partkey",
                                 right_on="ps_partkey")

    # Empty result fast‑path
    if len(joined) == 0:
        return cudf.DataFrame({
            "p_brand": cudf.Series([], dtype="object"),
            "p_type":  cudf.Series([], dtype="object"),
            "p_size":  cudf.Series([], dtype="int32"),
            "supplier_cnt": cudf.Series([], dtype="int64"),
        })

    # ------------------------------------------------------------------
    # 5) Build integer group identifiers (brand, type, size) → [_gid]
    # ------------------------------------------------------------------
    group_df = (joined[["p_brand", "p_type", "p_size"]]
                .drop_duplicates()
                .reset_index(drop=True))
    group_df["_gid"] = cudf.Series(range(len(group_df)), dtype="int64")

    joined_with_gid = joined.merge(group_df, on=["p_brand", "p_type", "p_size"])

    num_groups = len(group_df)

    # ------------------------------------------------------------------
    # 6) Transfer required integer columns to GPU tensors
    # ------------------------------------------------------------------
    group_ids_t = torch.as_tensor(joined_with_gid["_gid"].to_cupy(),
                                  dtype=torch.int64, device="cuda")
    supp_ids_t = torch.as_tensor(joined_with_gid["ps_suppkey"].to_cupy(),
                                 dtype=torch.int64, device="cuda")

    # ------------------------------------------------------------------
    # 7) Distinct‑count per group via fused CUDA kernel
    # ------------------------------------------------------------------
    counts_t = _query_core(group_ids_t, supp_ids_t, num_groups)

    # ------------------------------------------------------------------
    # 8) Assemble final result DataFrame and order as required
    # ------------------------------------------------------------------
    result = cudf.DataFrame({
        "p_brand": group_df["p_brand"],
        "p_type":  group_df["p_type"],
        "p_size":  group_df["p_size"],
        "supplier_cnt": cudf.Series(counts_t.cpu(), dtype="int64"),
    })

    result = result.sort_values(
        by=["supplier_cnt", "p_brand", "p_type", "p_size"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)

    return result
