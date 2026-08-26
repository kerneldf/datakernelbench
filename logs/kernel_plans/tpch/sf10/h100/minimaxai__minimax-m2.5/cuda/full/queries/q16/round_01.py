import os
import tempfile
import torch
import cudf
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <algorithm>
#include <cstdint>

// Sort comparator for pairs (group_id, supp_id)
struct PairComparator {
    __device__ bool operator()(const int64_t& a, const int64_t& b) {
        int64_t group_a = a >> 32;
        int64_t group_b = b >> 32;
        if (group_a != group_b) return group_a < group_b;
        int64_t supp_a = a & 0xFFFFFFFFLL;
        int64_t supp_b = b & 0xFFFFFFFFLL;
        return supp_a < supp_b;
    }
};

// CUDA kernel for counting distinct suppliers per group using sort-based approach
// Each (group_id, supp_id) pair is packed into a 64-bit int: high 32 bits = group, low 32 bits = supp
__global__ void count_distinct_kernel(
    const int64_t* __restrict__ packed_pairs,  // packed (group, supp) pairs
    int64_t* __restrict__ counts,               // output counts per group
    int64_t num_pairs,
    int64_t num_groups
) {
    extern __shared__ int64_t shared_data[];
    
    // Block-level reduction result
    int64_t block_count = 0;
    int64_t last_seen_supp = -1;
    int64_t last_seen_group = -1;
    
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = blockDim.x * gridDim.x;
    
    // Process elements with block-stride loop
    for (int64_t base = idx; base < num_pairs; base += stride) {
        int64_t packed = packed_pairs[base];
        int64_t group_id = packed >> 32;
        int64_t supp_id = packed & 0xFFFFFFFFLL;
        
        // Count this pair if it's different from the previous one in this group
        // (for sorted input, we just count unique (group, supp) pairs)
        if (group_id != last_seen_group || supp_id != last_seen_supp) {
            block_count++;
            last_seen_group = group_id;
            last_seen_supp = supp_id;
        }
    }
    
    // Store block result in shared memory
    shared_data[threadIdx.x] = block_count;
    __syncthreads();
    
    // Block-level reduction using tree reduce
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_data[threadIdx.x] += shared_data[threadIdx.x + s];
        }
        __syncthreads();
    }
    
    // Write block result to global counts using atomic add
    if (threadIdx.x == 0) {
        // For the sort-based approach, we need to scatter to specific group counts
        // This requires a second pass - for now, just accumulate total
        // The actual per-group counts will be computed in a second kernel
    }
}

// Simpler approach: two kernels
// 1. Sort on CPU/GPU (thrust) - we'll do this in Python with torch.sort
// 2. Count unique per group using parallel reduction

__global__ void count_unique_per_group_kernel(
    const int64_t* __restrict__ sorted_packed_pairs,  // sorted (group, supp) pairs
    int64_t* __restrict__ group_counts,               // output counts per group
    int64_t num_pairs
) {
    extern __shared__ int64_t shared_counts[];
    
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Each thread handles one element and checks if it's a new unique in its group
    if (idx >= num_pairs) return;
    
    int64_t packed = sorted_packed_pairs[idx];
    int64_t group_id = packed >> 32;
    int64_t supp_id = packed & 0xFFFFFFFFLL;
    
    // Check if this is a new unique (group, supp) pair
    bool is_unique = true;
    if (idx > 0) {
        int64_t prev_packed = sorted_packed_pairs[idx - 1];
        int64_t prev_group = prev_packed >> 32;
        int64_t prev_supp = prev_packed & 0xFFFFFFFFLL;
        if (group_id == prev_group && supp_id == prev_supp) {
            is_unique = false;
        }
    }
    
    // Initialize shared memory
    shared_counts[threadIdx.x] = is_unique ? 1 : 0;
    __syncthreads();
    
    // Parallel reduction within block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s && idx + s < num_pairs) {
            // Need to also check if the values we're adding are valid
            int64_t my_packed = sorted_packed_pairs[idx];
            int64_t other_packed = sorted_packed_pairs[idx + s];
            int64_t my_group = my_packed >> 32;
            int64_t other_group = other_packed >> 32;
            
            // Only add if same group
            if (my_group == other_group) {
                shared_counts[threadIdx.x] += shared_counts[threadIdx.x + s];
            }
        }
        __syncthreads();
    }
    
    // Write block sum to global (we'll use atomic for simplicity)
    if (threadIdx.x == 0 && shared_counts[0] > 0) {
        int64_t first_group = sorted_packed_pairs[idx] >> 32;
        atomicAdd(&group_counts[first_group], shared_counts[0]);
    }
}

// Launcher for distinct count
// Takes: group_ids (int64), supp_ids (int64)
// Returns: counts per group (int64 tensor)
torch::Tensor count_distinct_launcher(
    torch::Tensor group_ids,
    torch::Tensor supp_ids,
    int64_t num_groups
) {
    TORCH_CHECK(group_ids.is_cuda(), "group_ids must be on CUDA");
    TORCH_CHECK(supp_ids.is_cuda(), "supp_ids must be on CUDA");
    TORCH_CHECK(group_ids.scalar_type() == torch::kInt64, "group_ids must be int64");
    TORCH_CHECK(supp_ids.scalar_type() == torch::kInt64, "supp_ids must be int64");
    
    int64_t n = group_ids.numel();
    TORCH_CHECK(n == supp_ids.numel(), "group_ids and supp_ids must have same length");
    
    // Pack pairs: high 32 bits = group_id, low 32 bits = supp_id
    // group_id can be up to ~millions (num_groups), fits in 32 bits
    // supp_id is up to 100k, fits in 32 bits
    auto packed = torch::empty({n}, group_ids.options());
    auto packed_ptr = packed.data_ptr<int64_t>();
    auto group_ptr = group_ids.data_ptr<int64_t>();
    auto supp_ptr = supp_ids.data_ptr<int64_t>();
    
    // Pack on CPU then move to GPU (or do in kernel, but this is simple)
    std::vector<int64_t> packed_host(n);
    for (int64_t i = 0; i < n; i++) {
        packed_host[i] = (group_ptr[i] << 32) | (supp_ptr[i] & 0xFFFFFFFFLL);
    }
    packed = torch::from_blob(packed_host.data(), {n}, torch::kInt64).clone().cuda();
    
    // Sort the packed pairs
    auto sorted = torch::sort(packed, 0).values;
    
    // Allocate output counts
    auto counts = torch::zeros({num_groups}, group_ids.options());
    
    // Launch counting kernel
    const int BLOCK_SIZE = 256;
    int64_t blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    int64_t shared_mem = BLOCK_SIZE * sizeof(int64_t);
    
    count_unique_per_group_kernel<<<blocks, BLOCK_SIZE, shared_mem>>>(
        sorted.data_ptr<int64_t>(),
        counts.data_ptr<int64_t>(),
        n
    );
    
    cudaDeviceSynchronize();
    
    return counts;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("count_distinct_launcher", &count_distinct_launcher, 
          "Count distinct suppliers per group using CUDA");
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
    
    Hot path optimization:
    - Uses CUDA for sort + parallel counting of unique (group, supplier) pairs
    - Packs (group_id, supp_id) into 64-bit integers for efficient sorting
    - Single CUDA kernel pass after sort to count unique suppliers per group
    - Avoids torch.unique which creates intermediate data structures
    
    group_ids: int64 tensor in [0, num_groups)
    supp_ids: int64 tensor of ps_suppkey values (already filtered).
    """
    # Ensure tensors are on CUDA and contiguous
    if not group_ids.is_cuda:
        group_ids = group_ids.cuda()
    if not supp_ids.is_cuda:
        supp_ids = supp_ids.cuda()
    
    group_ids = group_ids.contiguous()
    supp_ids = supp_ids.contiguous()
    
    # Call CUDA kernel for distinct count
    counts = _EXT.count_distinct_launcher(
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
                 
                 Implementation: cuDF for filtering/join prep (string ops, pandas-like),
                 CUDA for the hot path: distinct count aggregation via sort + parallel reduce.
    
    Params:
        excluded_brand (str): brand to exclude.
        excluded_type_prefix (str): type prefix to exclude (LIKE 'prefix%').
        sizes (tuple[int, ...]): allowed p_size values.
        bad_supplier_comment_pattern (str): SQL LIKE pattern for supplier comments to exclude.
    """
    df_part = tables["part"]
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]

    # --- Filter part table (cuDF handles strings efficiently) ---
    part_filtered = df_part[
        (df_part["p_brand"] != excluded_brand)
        & (~df_part["p_type"].str.startswith(excluded_type_prefix))
        & (df_part["p_size"].isin(list(sizes)))
    ][["p_partkey", "p_brand", "p_type", "p_size"]]

    # --- Bad suppliers (subquery) - cuDF string matching ---
    bad_suppliers = df_supplier[
        df_supplier["s_comment"].str.match(
            bad_supplier_comment_pattern.replace("%", ".*")
        )
    ]["s_suppkey"]

    # --- Filter partsupp: exclude bad suppliers ---
    ps_filtered = df_partsupp[
        ~df_partsupp["ps_suppkey"].isin(bad_suppliers)
    ][["ps_partkey", "ps_suppkey"]]

    # --- Join part ⨝ partsupp (cuDF join) ---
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

    # --- Build group keys (factorize on cuDF side for string columns) ---
    group_df = joined[["p_brand", "p_type", "p_size"]].drop_duplicates().reset_index(drop=True)
    group_df["_gid"] = cudf.Series(range(len(group_df)), dtype="int64")

    # Merge back to get group IDs for each joined row
    joined_with_gid = joined.merge(group_df, on=["p_brand", "p_type", "p_size"])

    num_groups = len(group_df)

    # --- CUDA hot path: distinct count per group ---
    group_ids_t = torch.as_tensor(joined_with_gid["_gid"].to_cupy(), dtype=torch.int64)
    supp_ids_t = torch.as_tensor(joined_with_gid["ps_suppkey"].to_cupy(), dtype=torch.int64)

    # Call CUDA kernel for distinct count
    counts_t = _query_core(group_ids_t, supp_ids_t, num_groups)

    # --- Assemble result (cuDF for final DataFrame) ---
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
