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
#include <thrust/reduce.h>
#include <thrust/execution_policy.h>
#include <thrust/device_ptr.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/permutation_iterator.h>
#include <thrust/copy.h>
#include <thrust/scan.h>
#include <c10/cuda/CUDAStream.h>

#define BLOCK_SIZE 256

// Functor for comparing pairs (gid, supp) via indices
struct PairComparator {
    const int64_t* gids;
    const int64_t* supps;
    
    PairComparator(const int64_t* g, const int64_t* s) : gids(g), supps(s) {}
    
    __device__ bool operator()(int32_t a, int32_t b) const {
        int64_t ga = gids[a];
        int64_t gb = gids[b];
        if (ga != gb) return ga < gb;
        return supps[a] < supps[b];
    }
};

// Kernel to compute flags for unique pairs in sorted data
// flags[i] = 1 if (gid[i], supp[i]) is different from (gid[i-1], supp[i-1]), else 0
__global__ void compute_unique_flags_kernel(
    const int64_t* __restrict__ gids,
    const int64_t* __restrict__ supps,
    const int32_t* __restrict__ indices,
    int8_t* __restrict__ flags,
    int64_t n
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        if (idx == 0) {
            flags[idx] = 1;
        } else {
            int64_t curr_idx = indices[idx];
            int64_t prev_idx = indices[idx - 1];
            bool gid_diff = gids[curr_idx] != gids[prev_idx];
            bool supp_diff = supps[curr_idx] != supps[prev_idx];
            flags[idx] = (gid_diff || supp_diff) ? 1 : 0;
        }
    }
}

// Kernel to scatter counts to the final output array
__global__ void scatter_counts_kernel(
    const int64_t* __restrict__ unique_gids,
    const int64_t* __restrict__ counts,
    int64_t* __restrict__ out_counts,
    int64_t num_unique
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_unique) {
        int64_t gid = unique_gids[idx];
        out_counts[gid] = counts[idx];
    }
}

void q16_launcher(
    torch::Tensor gids,
    torch::Tensor supps,
    torch::Tensor out_counts,
    int64_t num_groups
) {
    TORCH_CHECK(gids.is_cuda(), "gids must be CUDA");
    TORCH_CHECK(supps.is_cuda(), "supps must be CUDA");
    TORCH_CHECK(out_counts.is_cuda(), "out_counts must be CUDA");
    TORCH_CHECK(gids.scalar_type() == torch::kInt64, "gids must be int64");
    TORCH_CHECK(supps.scalar_type() == torch::kInt64, "supps must be int64");
    TORCH_CHECK(out_counts.scalar_type() == torch::kInt64, "out_counts must be int64");
    TORCH_CHECK(gids.is_contiguous(), "gids must be contiguous");
    TORCH_CHECK(supps.is_contiguous(), "supps must be contiguous");

    int64_t n = gids.numel();
    if (n == 0) return;

    auto stream = c10::cuda::getCurrentCUDAStream(gids.get_device());
    auto device = gids.device();

    // Step 1: Create indices [0, 1, ..., n-1]
    torch::Tensor indices = torch::arange(n, torch::dtype(torch::kInt32).device(device));
    
    // Step 2: Sort indices by (gids[i], supps[i])
    auto gids_ptr = gids.data_ptr<int64_t>();
    auto supps_ptr = supps.data_ptr<int64_t>();
    auto indices_ptr = indices.data_ptr<int32_t>();

    PairComparator comp(gids_ptr, supps_ptr);
    thrust::sort(
        thrust::cuda::par.on(stream),
        indices_ptr,
        indices_ptr + n,
        comp
    );

    // Step 3: Compute flags for unique (gid, supp) pairs
    torch::Tensor flags = torch::empty(n, torch::dtype(torch::kInt8).device(device));
    int num_blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    compute_unique_flags_kernel<<<num_blocks, BLOCK_SIZE, 0, stream>>>(
        gids_ptr, supps_ptr, indices_ptr, flags.data_ptr<int8_t>(), n
    );

    // Step 4: Count total unique pairs (sum of flags)
    auto flags_ptr = flags.data_ptr<int8_t>();
    int64_t num_unique_pairs = thrust::reduce(
        thrust::cuda::par.on(stream),
        flags_ptr,
        flags_ptr + n,
        (int64_t)0
    );

    if (num_unique_pairs == 0) return;

    // Step 5: Compact gids to only include those where flag = 1
    // First, compute prefix sum of flags to get output positions
    torch::Tensor flag_prefix = torch::empty(n, torch::dtype(torch::kInt64).device(device));
    thrust::exclusive_scan(
        thrust::cuda::par.on(stream),
        flags_ptr,
        flags_ptr + n,
        flag_prefix.data_ptr<int64_t>()
    );

    // Step 6: Scatter gids to compacted array where flag = 1
    torch::Tensor unique_gids = torch::empty(num_unique_pairs, torch::dtype(torch::kInt64).device(device));
    
    // Kernel to scatter gids where flag = 1
    auto unique_gids_ptr = unique_gids.data_ptr<int64_t>();
    auto flag_prefix_ptr = flag_prefix.data_ptr<int64_t>();
    
    // We need to scatter gids[indices[i]] to unique_gids[flag_prefix[i]] where flags[i] = 1
    // Use a kernel for this
    auto scatter_kernel = []<<<num_blocks, BLOCK_SIZE, 0, stream>>>(
        const int64_t* gids,
        const int32_t* indices,
        const int8_t* flags,
        const int64_t* flag_prefix,
        int64_t* out_gids,
        int64_t n
    ) {
        int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < n && flags[idx] == 1) {
            int64_t out_idx = flag_prefix[idx];
            int64_t gid = gids[indices[idx]];
            out_gids[out_idx] = gid;
        }
    };
    // Can't use lambda kernel directly, need named kernel
    // Let's use thrust copy_if instead
    
    // Actually, let's use a simpler approach with thrust::copy_if
    // Create a stencil iterator for flags
    auto gid_perm_iter = thrust::make_permutation_iterator(
        thrust::device_pointer_cast(gids_ptr), indices_ptr
    );
    
    auto end_iter = thrust::copy_if(
        thrust::cuda::par.on(stream),
        gid_perm_iter,
        gid_perm_iter + n,
        flags_ptr,
        unique_gids_ptr,
        [] __device__ (int8_t flag) { return flag == 1; }
    );

    // Step 7: Sort the unique gids
    thrust::sort(
        thrust::cuda::par.on(stream),
        unique_gids_ptr,
        unique_gids_ptr + num_unique_pairs
    );

    // Step 8: Reduce by key to count occurrences of each gid
    torch::Tensor final_gids = torch::empty(num_unique_pairs, torch::dtype(torch::kInt64).device(device));
    torch::Tensor final_counts = torch::empty(num_unique_pairs, torch::dtype(torch::kInt64).device(device));
    
    auto final_gids_ptr = final_gids.data_ptr<int64_t>();
    auto final_counts_ptr = final_counts.data_ptr<int64_t>();
    
    auto end_reduce = thrust::reduce_by_key(
        thrust::cuda::par.on(stream),
        unique_gids_ptr,
        unique_gids_ptr + num_unique_pairs,
        thrust::constant_iterator<int64_t>((int64_t)1),
        final_gids_ptr,
        final_counts_ptr
    );
    
    int64_t num_final_groups = end_reduce.first - final_gids_ptr;

    // Step 9: Scatter counts to final output (size num_groups)
    int num_blocks_scatter = (num_final_groups + BLOCK_SIZE - 1) / BLOCK_SIZE;
    scatter_counts_kernel<<<num_blocks_scatter, BLOCK_SIZE, 0, stream>>>(
        final_gids_ptr, final_counts_ptr, out_counts.data_ptr<int64_t>(), num_final_groups
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q16_launcher", &q16_launcher, "TPC-H Q16 distinct count (CUDA)");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q16_cuda_")
    cu_path = os.path.join(tmpdir, "_q16_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    
    # H100 is sm_90, need --extended-lambda for device lambdas/functors
    return load(
        name="q16_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90", "--extended-lambda"],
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
    group_ids: int64 tensor in [0, num_groups)
    supp_ids: int64 tensor of ps_suppkey values.
    """
    if len(group_ids) == 0:
        return torch.zeros(num_groups, dtype=torch.int64, device=group_ids.device)
    
    out_counts = torch.zeros(num_groups, dtype=torch.int64, device=group_ids.device)
    _EXT.q16_launcher(group_ids, supp_ids, out_counts, num_groups)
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
    Description: TPC-H Q16 — count distinct suppliers per (brand, type, size) with
                 filters on part attributes and excluding suppliers whose comment
                 matches a complaint pattern.
                 Optimized: Uses cuDF for string filtering/joins, CUDA (Thrust) for 
                 distinct count aggregation to reduce Python overhead and fuse operations.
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
    ][["p_partkey", "p_brand", "p_type", "p_size"]].reset_index(drop=True)

    if len(part_filtered) == 0:
        return cudf.DataFrame({
            "p_brand": cudf.Series([], dtype="object"),
            "p_type": cudf.Series([], dtype="object"),
            "p_size": cudf.Series([], dtype="int32"),
            "supplier_cnt": cudf.Series([], dtype="int64"),
        })

    # --- Assign Group IDs early to avoid string join later ---
    # This maps (brand, type, size) -> gid
    part_filtered["_gid"] = part_filtered.groupby(
        ["p_brand", "p_type", "p_size"], dropna=False
    ).ngroup().astype("int64")

    # Create mapping for final output
    gid_map = part_filtered[["p_brand", "p_type", "p_size", "_gid"]].drop_duplicates().reset_index(drop=True)
    num_groups = len(gid_map)

    # --- Bad suppliers (subquery) ---
    # Convert SQL LIKE to regex for cuDF
    regex_pattern = bad_supplier_comment_pattern.replace("%", ".*")
    bad_suppliers = df_supplier[
        df_supplier["s_comment"].str.match(regex_pattern)
    ]["s_suppkey"]

    # --- Filter partsupp: exclude bad suppliers ---
    ps_filtered = df_partsupp[
        ~df_partsupp["ps_suppkey"].isin(bad_suppliers)
    ][["ps_partkey", "ps_suppkey"]]

    # --- Join part ⨝ partsupp ---
    # Join on p_partkey. part_filtered has _gid.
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

    # --- Prepare tensors for CUDA ---
    group_ids_t = torch.as_tensor(joined["_gid"].to_cupy(), dtype=torch.int64)
    supp_ids_t = torch.as_tensor(joined["ps_suppkey"].to_cupy(), dtype=torch.int64)

    # --- CUDA Aggregation ---
    counts_t = _query_core(group_ids_t, supp_ids_t, num_groups)

    # --- Assemble result ---
    result = cudf.DataFrame({
        "p_brand": gid_map["p_brand"],
        "p_type": gid_map["p_type"],
        "p_size": gid_map["p_size"],
        "supplier_cnt": cudf.Series(counts_t, dtype="int64"),
    })

    result = result.sort_values(
        by=["supplier_cnt", "p_brand", "p_type", "p_size"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)

    return result
