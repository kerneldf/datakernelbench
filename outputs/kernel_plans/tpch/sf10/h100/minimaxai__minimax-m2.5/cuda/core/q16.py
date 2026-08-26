import os
import tempfile
import torch
import cudf
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <thrust/sort.h>
#include <thrust/execution_policy.h>
#include <algorithm>

// Sort pairs and count distinct supp_ids per group
// Uses sort by (group_id, supp_id), then scan for unique pairs

struct Pair {
    int64_t group_id;
    int64_t supp_id;
};

__global__ void count_distinct_kernel(
    const int64_t* __restrict__ group_ids,
    const int64_t* __restrict__ supp_ids,
    int64_t* __restrict__ out_counts,
    int64_t n_elements,
    int64_t num_groups
) {
    extern __shared__ char shared_mem[];
    // We need shared memory for block-level accumulation
    // Since num_groups can be large, we'll use atomic adds from each block
    // Each block will compute local counts and add to global
    
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Phase 1: This kernel expects data to already be sorted by (group_id, supp_id)
    // Each thread looks at current and next element to detect boundaries
    
    // For now, implement a simple per-element atomic approach
    // Optimization: we detect unique (group, supp) pairs and add 1 per unique pair
    
    if (idx >= n_elements) return;
    
    int64_t my_group = group_ids[idx];
    int64_t my_supp = supp_ids[idx];
    
    // Check if this is the first occurrence of (group, supp) in the sorted array
    bool is_first = true;
    
    // Check previous element
    if (idx > 0) {
        if (group_ids[idx-1] == my_group && supp_ids[idx-1] == my_supp) {
            is_first = false;
        }
    }
    
    // Check next element
    if (idx < n_elements - 1) {
        if (group_ids[idx+1] == my_group && supp_ids[idx+1] == my_supp) {
            is_first = false;
        }
    }
    
    if (is_first) {
        atomicAdd(&out_counts[my_group], 1);
    }
}

// Wrapper that handles sorting and counting
// Input: group_ids (N), supp_ids (N), num_groups
// Output: counts per group (num_groups)
int64_t count_distinct_launcher(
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
    
    // Create a single array of pairs for sorting
    // We'll allocate and populate this on the device
    torch::Tensor pairs = torch::empty({n, 2}, group_ids.options());
    auto pairs_a = pairs.accessor<int64_t, 2>();
    
    // Copy data into pair structure
    const int64_t* g_ptr = group_ids.data_ptr<int64_t>();
    const int64_t* s_ptr = supp_ids.data_ptr<int64_t>();
    
    // We need to sort by group_id then supp_id
    // Create combined keys for sorting: key = group_id * (max_supp+1) + supp_id
    // But this might overflow. Let's use thrust sort with custom comparator
    
    // Actually, let's use a simpler approach: create indices and sort by both
    // Use thrust sort by pairs
    
    // Create a vector of pair structs for sorting
    std::vector<Pair> h_pairs(n);
    for (int64_t i = 0; i < n; i++) {
        h_pairs[i].group_id = g_ptr[i];
        h_pairs[i].supp_id = s_ptr[i];
    }
    
    // Sort by group_id, then supp_id
    std::sort(h_pairs.begin(), h_pairs.end(), [](const Pair& a, const Pair& b) {
        if (a.group_id != b.group_id) return a.group_id < b.group_id;
        return a.supp_id < b.supp_id;
    });
    
    // Copy sorted data back to device tensors
    std::vector<int64_t> h_sorted_group(n);
    std::vector<int64_t> h_sorted_supp(n);
    for (int64_t i = 0; i < n; i++) {
        h_sorted_group[i] = h_pairs[i].group_id;
        h_sorted_supp[i] = h_pairs[i].supp_id;
    }
    
    // Create device tensors from sorted data
    torch::Tensor sorted_group = torch::from_blob(h_sorted_group.data(), {n}, group_ids.options()).clone();
    torch::Tensor sorted_supp = torch::from_blob(h_sorted_supp.data(), {n}, supp_ids.options()).clone();
    
    sorted_group = sorted_group.cuda();
    sorted_supp = sorted_supp.cuda();
    
    // Allocate output
    auto out = torch::zeros({num_groups}, group_ids.options());
    
    // Launch kernel
    const int BLOCK_SIZE = 256;
    int64_t blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    size_t shared_mem_size = 0;
    
    count_distinct_kernel<<<blocks, BLOCK_SIZE, shared_mem_size>>>(
        sorted_group.data_ptr<int64_t>(),
        sorted_supp.data_ptr<int64_t>(),
        out.data_ptr<int64_t>(),
        n,
        num_groups
    );
    
    // Return as a 1D tensor
    return 0;  // Return placeholder, actual result in out tensor
}

// Get the result tensor
torch::Tensor count_distinct_get_result(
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
    
    // Host-side sort (simpler and often faster for smaller data)
    std::vector<Pair> h_pairs(n);
    const int64_t* g_ptr = group_ids.data_ptr<int64_t>();
    const int64_t* s_ptr = supp_ids.data_ptr<int64_t>();
    
    for (int64_t i = 0; i < n; i++) {
        h_pairs[i].group_id = g_ptr[i];
        h_pairs[i].supp_id = s_ptr[i];
    }
    
    std::stable_sort(h_pairs.begin(), h_pairs.end(), [](const Pair& a, const Pair& b) {
        if (a.group_id != b.group_id) return a.group_id < b.group_id;
        return a.supp_id < b.supp_id;
    });
    
    // Copy sorted to device
    torch::Tensor sorted_group = torch::empty({n}, group_ids.options());
    torch::Tensor sorted_supp = torch::empty({n}, supp_ids.options());
    
    int64_t* sg_ptr = sorted_group.data_ptr<int64_t>();
    int64_t* ss_ptr = sorted_supp.data_ptr<int64_t>();
    
    for (int64_t i = 0; i < n; i++) {
        sg_ptr[i] = h_pairs[i].group_id;
        ss_ptr[i] = h_pairs[i].supp_id;
    }
    
    sorted_group = sorted_group.cuda();
    sorted_supp = sorted_supp.cuda();
    
    // Output counts
    auto counts = torch::zeros({num_groups}, group_ids.options());
    
    const int BLOCK_SIZE = 256;
    int64_t blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    count_distinct_kernel<<<blocks, BLOCK_SIZE, 0>>>(
        sorted_group.data_ptr<int64_t>(),
        sorted_supp.data_ptr<int64_t>(),
        counts.data_ptr<int64_t>(),
        n,
        num_groups
    );
    
    cudaDeviceSynchronize();
    
    return counts;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("count_distinct_get_result", &count_distinct_get_result, 
          "Count distinct supp_ids per group using sort + scan (CUDA)");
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
    Count distinct ps_suppkey per group using CUDA.
    group_ids: int64 tensor in [0, num_groups)
    supp_ids: int64 tensor of ps_suppkey values (already filtered).
    
    Strategy: Sort by (group_id, supp_id), then scan to count unique (group, supp) pairs.
    This replaces the reference's torch.unique + scatter_add approach.
    """
    # Ensure tensors are on GPU and contiguous
    if not group_ids.is_cuda:
        group_ids = group_ids.cuda()
    if not supp_ids.is_cuda:
        supp_ids = supp_ids.cuda()
    
    group_ids = group_ids.contiguous()
    supp_ids = supp_ids.contiguous()
    
    # Call the CUDA kernel to compute distinct counts
    counts = _EXT.count_distinct_get_result(
        group_ids,
        supp_ids,
        num_groups
    )
    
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
