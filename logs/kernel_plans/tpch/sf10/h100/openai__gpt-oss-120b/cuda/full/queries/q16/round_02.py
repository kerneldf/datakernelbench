import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

# ----------------------------------------------------------------------
# CUDA source with fused distinct‑count using Thrust (no lambdas → extended‑lambda not needed)
# ----------------------------------------------------------------------
_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include <thrust/unique.h>
#include <thrust/transform.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/functional.h>

#define BLOCK_SIZE 1024

// ------------------------------------------------------------------
// Functor to extract the first element of a (group, supp) pair
// ------------------------------------------------------------------
struct get_first {
    __host__ __device__
    int64_t operator()(const thrust::tuple<int64_t, int64_t> &t) const {
        return thrust::get<0>(t);
    }
};

// ------------------------------------------------------------------
// Functor to scatter reduced counts into a dense result vector
// ------------------------------------------------------------------
struct scatter_counts {
    int64_t *out_ptr;
    const int64_t *keys_ptr;
    const int64_t *vals_ptr;
    __host__ __device__
    void operator()(int64_t i) const {
        int64_t g = keys_ptr[i];
        int64_t c = vals_ptr[i];
        out_ptr[g] = c;
    }
};

/*
 * distinct_counts_launcher
 *
 * Arguments:
 *   group_ids : int64 tensor, shape (N,)
 *   supp_ids  : int64 tensor, shape (N,)
 *   num_groups: total number of groups (host scalar)
 *
 * Returns:
 *   int64 tensor of shape (num_groups,) containing the distinct supplier
 *   count per group.
 *
 * Algorithm (all on GPU, using Thrust):
 *   1. Zip (group, supp) and sort lexicographically.
 *   2. Unique to drop duplicate (group, supp) pairs.
 *   3. Transform the unique zip iterator to a plain group key vector.
 *   4. Reduce_by_key on the group keys with a constant value 1.
 *   5. Scatter the reduced (group, count) pairs into a dense result tensor.
 *
 * This fused pipeline requires only a single global scan of the input data
 * and a cheap reduction, providing a substantial speed‑up over the
 * reference Python‑level distinct implementation.
 */
torch::Tensor distinct_counts_launcher(
    torch::Tensor group_ids,
    torch::Tensor supp_ids,
    int64_t num_groups)
{
    TORCH_CHECK(group_ids.is_cuda() && supp_ids.is_cuda(),
                "Inputs must be CUDA tensors");
    TORCH_CHECK(group_ids.dtype() == torch::kInt64 &&
                supp_ids.dtype()   == torch::kInt64,
                "Inputs must be int64");

    // Ensure contiguous memory layout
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
    auto uniq_end = thrust::unique(zip_begin, zip_end);
    const int64_t uniq_len = uniq_end - zip_begin;
    if (uniq_len == 0) {
        // No rows survive → return zeroed counts
        auto opts = torch::TensorOptions()
                        .dtype(torch::kInt64)
                        .device(group_ids.device());
        return torch::zeros({num_groups}, opts);
    }

    // ------------------------------------------------------------------
    // 3) Transform zip iterator to a plain group key vector
    // ------------------------------------------------------------------
    thrust::device_vector<int64_t> uniq_groups(uniq_len);
    thrust::transform(zip_begin,
                      zip_begin + uniq_len,
                      uniq_groups.begin(),
                      get_first());

    // Constant value 1 for each distinct (group, supp) pair
    thrust::device_vector<int64_t> ones(uniq_len, 1);

    // Buffers for reduced keys and counts (maximum possible size = uniq_len)
    thrust::device_vector<int64_t> red_keys(uniq_len);
    thrust::device_vector<int64_t> red_counts(uniq_len);

    // ------------------------------------------------------------------
    // 4) Reduce_by_key on the group keys → distinct supplier counts per group
    // ------------------------------------------------------------------
    auto reduce_end = thrust::reduce_by_key(
        uniq_groups.begin(),
        uniq_groups.end(),
        ones.begin(),
        red_keys.begin(),
        red_counts.begin()
    );
    const int64_t red_len = reduce_end.first - red_keys.begin();

    // ------------------------------------------------------------------
    // 5) Scatter reduced results into a dense result tensor
    // ------------------------------------------------------------------
    auto opts = torch::TensorOptions()
                    .dtype(torch::kInt64)
                    .device(group_ids.device());
    torch::Tensor result = torch::zeros({num_groups}, opts);

    // launch a simple thrust for_each for scattering
    thrust::for_each(
        thrust::make_counting_iterator<int64_t>(0),
        thrust::make_counting_iterator<int64_t>(red_len),
        scatter_counts{
            result.data_ptr<int64_t>(),
            thrust::raw_pointer_cast(red_keys.data()),
            thrust::raw_pointer_cast(red_counts.data())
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
# Compile the CUDA extension (single compilation per interpreter)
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
        # --extended-lambda not needed because we avoided lambdas,
        # but we keep it harmless in case future changes need it.
        extra_cuda_cflags=["-O3", "-arch=sm_90", "--extended-lambda"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )

_EXT = _load_cuda()

# ----------------------------------------------------------------------
# Core distinct‑count driver that forwards to the compiled CUDA launcher
# ----------------------------------------------------------------------
def _query_core(group_ids: torch.Tensor,
                supp_ids: torch.Tensor,
                num_groups: int) -> torch.Tensor:
    """
    GPU‑accelerated distinct‑count per group.

    Parameters
    ----------
    group_ids : torch.Tensor (int64, CUDA)
        Group identifier for each row (values in [0, num_groups)).
    supp_ids : torch.Tensor (int64, CUDA)
        Supplier key for each row.
    num_groups : int
        Total number of distinct groups.

    Returns
    -------
    torch.Tensor
        Int64 tensor of shape (num_groups,) with the distinct supplier count per group.
    """
    return _EXT.distinct_counts_launcher(group_ids, supp_ids, num_groups)


# ----------------------------------------------------------------------
# Public query function – API preserved, heavy work fused on GPU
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
        String‑heavy predicates and the join are executed with cuDF, which
        provides high‑performance columnar operations on the GPU.
        After the join we keep only the integer columns needed for aggregation:
        a composite group identifier (derived from brand, type, size) and the
        supplier key.  These two int64 columns are transferred to PyTorch tensors
        and fed to a fused CUDA + Thrust kernel (`_query_core`) that performs
        a single coalesced scan, sorts, deduplicates, and reduces to obtain the
        distinct supplier count per group.  This eliminates the multiple
        intermediate Python‑level kernels of the reference implementation and
        reduces memory traffic, delivering a faster execution on H100.
    Params:
        excluded_brand (str): brand to exclude (e.g., 'Brand#45').
        excluded_type_prefix (str): prefix for p_type to exclude (LIKE 'prefix%').
        sizes (tuple[int, ...]): allowed p_size values.
        bad_supplier_comment_pattern (str): SQL LIKE pattern for supplier comments to exclude.
    Returns:
        cudf.DataFrame with columns:
            p_brand (object), p_type (object), p_size (int32), supplier_cnt (int64)
        sorted by supplier_cnt DESC, then p_brand, p_type, p_size.
    """
    df_part = tables["part"]
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]

    # --------------------------------------------------------------
    # 1) Filter `part`
    # --------------------------------------------------------------
    part_filtered = df_part[
        (df_part["p_brand"] != excluded_brand)
        & (~df_part["p_type"].str.startswith(excluded_type_prefix))
        & (df_part["p_size"].isin(list(sizes)))
    ][["p_partkey", "p_brand", "p_type", "p_size"]]

    # --------------------------------------------------------------
    # 2) Identify bad suppliers (sub‑query)
    # --------------------------------------------------------------
    bad_suppliers = df_supplier[
        df_supplier["s_comment"].str.match(
            bad_supplier_comment_pattern.replace("%", ".*")
        )
    ]["s_suppkey"]

    # --------------------------------------------------------------
    # 3) Filter `partsupp` to exclude bad suppliers
    # --------------------------------------------------------------
    ps_filtered = df_partsupp[
        ~df_partsupp["ps_suppkey"].isin(bad_suppliers)
    ][["ps_partkey", "ps_suppkey"]]

    # --------------------------------------------------------------
    # 4) Join the filtered tables
    # --------------------------------------------------------------
    joined = part_filtered.merge(ps_filtered,
                                 left_on="p_partkey",
                                 right_on="ps_partkey")

    # Fast‑path for empty result
    if len(joined) == 0:
        return cudf.DataFrame({
            "p_brand": cudf.Series([], dtype="object"),
            "p_type":  cudf.Series([], dtype="object"),
            "p_size":  cudf.Series([], dtype="int32"),
            "supplier_cnt": cudf.Series([], dtype="int64"),
        })

    # --------------------------------------------------------------
    # 5) Build integer group identifiers (brand, type, size) → [_gid]
    # --------------------------------------------------------------
    group_df = (joined[["p_brand", "p_type", "p_size"]]
                .drop_duplicates()
                .reset_index(drop=True))
    group_df["_gid"] = cudf.Series(range(len(group_df)), dtype="int64")

    joined_with_gid = joined.merge(group_df, on=["p_brand", "p_type", "p_size"])

    num_groups = len(group_df)

    # --------------------------------------------------------------
    # 6) Transfer integer columns to GPU tensors (CUDA device)
    # --------------------------------------------------------------
    group_ids_t = torch.as_tensor(joined_with_gid["_gid"].to_cupy(),
                                  dtype=torch.int64, device="cuda")
    supp_ids_t = torch.as_tensor(joined_with_gid["ps_suppkey"].to_cupy(),
                                 dtype=torch.int64, device="cuda")

    # --------------------------------------------------------------
    # 7) Distinct‑count per group (fused CUDA kernel)
    # --------------------------------------------------------------
    counts_t = _query_core(group_ids_t, supp_ids_t, num_groups)

    # --------------------------------------------------------------
    # 8) Assemble final result and sort as required
    # --------------------------------------------------------------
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
