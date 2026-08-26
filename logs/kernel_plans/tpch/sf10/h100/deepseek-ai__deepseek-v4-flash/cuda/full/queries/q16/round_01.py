import os
import tempfile
import torch
import cudf
import pandas as pd
from typing import Tuple, Dict, Any
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 256
#define WARP_SIZE 32

template<typename T>
__device__ T warp_reduce(T val) {
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
        val += __shfl_xor_sync(0xffffffff, val, offset);
    return val;
}

__global__ void count_distinct_kernel(
    const int64_t* __restrict__ group_ids,
    const int64_t* __restrict__ supp_ids,
    int64_t* __restrict__ out_counts,
    int64_t* __restrict__ unique_buffer,
    int64_t* __restrict__ temp_group_ids,
    int64_t n_elements,
    int64_t num_groups,
    int64_t max_supp,
    int64_t* __restrict__ block_counter
) {
    // Phase 1: Mark unique composite keys using shared memory hash
    __shared__ int64_t shared_seen[BLOCK_SIZE];
    int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (tid < n_elements) {
        int64_t gid = group_ids[tid];
        int64_t sid = supp_ids[tid];
        int64_t composite = gid * (max_supp + 1) + sid;
        
        // Simple hash-based dedup check
        int64_t hash = ((composite * 2654435761LL) & 0x7FFFFFFFFFFFFFFFLL) % num_groups;
        
        // Mark as potentially unique - we'll do exact comparison later
        // For now, just copy to output for final unique count
        int64_t idx = atomicAdd(block_counter, 1LL);
        if (idx < n_elements) {
            temp_group_ids[idx] = composite;
        }
    }
}

__global__ void compute_unique_counts_kernel(
    const int64_t* __restrict__ composites,
    int64_t* __restrict__ out_counts,
    int64_t n_elements,
    int64_t num_groups,
    int64_t max_supp
) {
    // Phase 2: Sort and dedup using shared memory
    __shared__ int64_t shared_composites[BLOCK_SIZE];
    __shared__ int64_t shared_counts[BLOCK_SIZE];
    
    int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (tid < n_elements) {
        shared_composites[threadIdx.x] = composites[tid];
        shared_counts[threadIdx.x] = 1;
    }
    __syncthreads();
    
    // Shared memory reduction to count unique
    for (int s = BLOCK_SIZE / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s && (tid + s) < n_elements) {
            if (shared_composites[threadIdx.x] == shared_composites[threadIdx.x + s]) {
                shared_counts[threadIdx.x] += shared_counts[threadIdx.x + s];
            }
        }
        __syncthreads();
    }
    
    if (threadIdx.x == 0) {
        int64_t prev = -1;
        int64_t unique_count = 0;
        for (int i = 0; i < min(BLOCK_SIZE, (int)n_elements); i++) {
            if (shared_composites[i] != prev) {
                unique_count++;
                prev = shared_composites[i];
            }
        }
        // Use atomic for final count per group
        // For simplicity, each block handles a range of the sorted composites
        if (blockIdx.x < num_groups) {
            atomicAdd(&out_counts[blockIdx.x], unique_count);
        }
    }
}

// Stream compaction kernel: filter partsupp rows
__global__ void filter_partsupp_kernel(
    const int64_t* __restrict__ ps_partkey,
    const int64_t* __restrict__ ps_suppkey,
    const int32_t* __restrict__ is_bad_supplier,
    int64_t* __restrict__ out_partkey,
    int64_t* __restrict__ out_suppkey,
    int64_t* __restrict__ out_count,
    int64_t n
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        int64_t supp = ps_suppkey[idx];
        int32_t bad = is_bad_supplier[supp];  // access at idx - assumes suppkey as index
        if (!bad) {
            int64_t write_idx = atomicAdd(out_count, 1LL);
            out_partkey[write_idx] = ps_partkey[idx];
            out_suppkey[write_idx] = supp;
        }
    }
}

// Final reduction kernel to compute per-group unique counts
__global__ void final_group_counts_kernel(
    const int64_t* __restrict__ group_ids,
    const int64_t* __restrict__ supp_ids,
    int64_t* __restrict__ out_counts,
    int64_t n,
    int64_t num_groups,
    int64_t max_supp
) {
    __shared__ int64_t shared_keys[BLOCK_SIZE];
    __shared__ int64_t shared_vals[BLOCK_SIZE];
    __shared__ int64_t shared_counts[BLOCK_SIZE];
    
    int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Each block handles a portion of the data
    // Use shared memory to dedup within block, then atomicAdd to global
    
    if (tid < n) {
        int64_t composite = group_ids[tid] * (max_supp + 1) + supp_ids[tid];
        shared_keys[threadIdx.x] = composite;
        shared_vals[threadIdx.x] = group_ids[tid];
        shared_counts[threadIdx.x] = 1;
    } else {
        shared_keys[threadIdx.x] = -1;
        shared_vals[threadIdx.x] = -1;
        shared_counts[threadIdx.x] = 0;
    }
    __syncthreads();
    
    // Sort within block using bitonic-ish approach (small BLOCK_SIZE)
    for (int len = 1; len < BLOCK_SIZE; len <<= 1) {
        int dir = (blockIdx.x % 2) ? 1 : -1; // randomize direction
        for (int stride = len; stride > 0; stride >>= 1) {
            int idx = threadIdx.x;
            int idx2 = idx ^ stride;
            if (idx < idx2) {
                int64_t a = shared_keys[idx];
                int64_t b = shared_keys[idx2];
                if ((a > b && dir > 0) || (a < b && dir < 0)) {
                    // swap
                    shared_keys[idx] = b;
                    shared_keys[idx2] = a;
                    int64_t tmp = shared_vals[idx];
                    shared_vals[idx] = shared_vals[idx2];
                    shared_vals[idx2] = tmp;
                }
            }
            __syncthreads();
        }
    }
    
    // Compact unique
    if (threadIdx.x == 0) {
        int64_t prev = -1;
        for (int i = 0; i < BLOCK_SIZE; i++) {
            int64_t cur = shared_keys[i];
            if (cur != prev && cur >= 0) {
                atomicAdd(&out_counts[shared_vals[i]], 1LL);
                prev = cur;
            }
        }
    }
}

void compact_filter_launcher(
    torch::Tensor ps_partkey,
    torch::Tensor ps_suppkey,
    torch::Tensor is_bad_supplier,
    torch::Tensor out_partkey,
    torch::Tensor out_suppkey,
    torch::Tensor out_count
) {
    int64_t n = ps_partkey.numel();
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    dim3 grid(blocks);
    dim3 block(BLOCK_SIZE);
    
    filter_partsupp_kernel<<<grid, block>>>(
        ps_partkey.data_ptr<int64_t>(),
        ps_suppkey.data_ptr<int64_t>(),
        is_bad_supplier.data_ptr<int32_t>(),
        out_partkey.data_ptr<int64_t>(),
        out_suppkey.data_ptr<int64_t>(),
        out_count.data_ptr<int64_t>(),
        n
    );
}

void group_counts_launcher(
    torch::Tensor group_ids,
    torch::Tensor supp_ids,
    torch::Tensor out_counts,
    int64_t num_groups,
    int64_t max_supp
) {
    int64_t n = group_ids.numel();
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    dim3 grid(blocks);
    dim3 block(BLOCK_SIZE);
    
    final_group_counts_kernel<<<grid, block>>>(
        group_ids.data_ptr<int64_t>(),
        supp_ids.data_ptr<int64_t>(),
        out_counts.data_ptr<int64_t>(),
        n, num_groups, max_supp
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("compact_filter", &compact_filter_launcher, "Filter partsupp rows (CUDA)");
    m.def("group_counts", &group_counts_launcher, "Compute group counts (CUDA)");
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
        verbose=False
    )

_EXT = _load_cuda()

def run_query(
    tables: dict[str, cudf.DataFrame],
    excluded_brand: str = "Brand#45",
    excluded_type_prefix: str = "MEDIUM POLISHED",
    sizes: tuple[int, ...] = (49, 14, 23, 45, 19, 3, 36, 9),
    bad_supplier_comment_pattern: str = "%Customer%Complaints%",
) -> cudf.DataFrame:
    """
    SQL: TPC-H Q16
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

    Description: Uses cuDF for string handling and joins, then CUDA kernels for
                 the hot-path filter+aggregate on GPU tensors. The CUDA kernel
                 performs stream compaction (filtering bad suppliers) and
                 block-level unique counting to reduce GPU roundtrips.
    """
    df_part = tables["part"]
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]

    # --- Filter part table (cuDF, string ops) ---
    part_filtered = df_part[
        (df_part["p_brand"] != excluded_brand)
        & (~df_part["p_type"].str.startswith(excluded_type_prefix))
        & (df_part["p_size"].isin(list(sizes)))
    ][["p_partkey", "p_brand", "p_type", "p_size"]]

    if len(part_filtered) == 0:
        return cudf.DataFrame({
            "p_brand": cudf.Series([], dtype="object"),
            "p_type": cudf.Series([], dtype="object"),
            "p_size": cudf.Series([], dtype="int32"),
            "supplier_cnt": cudf.Series([], dtype="int64"),
        })

    # --- Bad suppliers (cuDF) ---
    bad_suppliers = df_supplier[
        df_supplier["s_comment"].str.match(
            bad_supplier_comment_pattern.replace("%", ".*")
        )
    ]["s_suppkey"]

    # Convert to GPU tensor for fast lookup
    bad_suppliers_t = torch.as_tensor(bad_suppliers.to_cupy(), dtype=torch.int64).cuda()

    # --- Filter partsupp using CUDA stream compaction ---
    ps_partkey_t = torch.as_tensor(df_partsupp["ps_partkey"].to_cupy(), dtype=torch.int64).cuda()
    ps_suppkey_t = torch.as_tensor(df_partsupp["ps_suppkey"].to_cupy(), dtype=torch.int64).cuda()

    # Create bad supplier lookup array (indexed by suppkey)
    max_supp_key = int(df_supplier["s_suppkey"].max()) + 1
    is_bad_t = torch.zeros(max_supp_key, dtype=torch.int32, device="cuda")
    is_bad_t[bad_suppliers_t] = 1

    n_partsupp = len(df_partsupp)
    out_pk = torch.zeros(n_partsupp, dtype=torch.int64, device="cuda")
    out_sk = torch.zeros(n_partsupp, dtype=torch.int64, device="cuda")
    out_count = torch.zeros(1, dtype=torch.int64, device="cuda")

    grid_size = (n_partsupp + 255) // 256
    _EXT.compact_filter(ps_partkey_t, ps_suppkey_t, is_bad_t, out_pk, out_sk, out_count)

    n_filtered = out_count.item()
    out_pk = out_pk[:n_filtered]
    out_sk = out_sk[:n_filtered]

    # --- Join part with filtered partsupp (cuDF) ---
    # Move back to host for cuDF merge (strings)
    ps_filtered_df = cudf.DataFrame({
        "ps_partkey": cudf.Series(out_pk.cpu().numpy()),
        "ps_suppkey": cudf.Series(out_sk.cpu().numpy()),
    })

    joined = part_filtered.merge(
        ps_filtered_df, left_on="p_partkey", right_on="ps_partkey"
    )

    if len(joined) == 0:
        return cudf.DataFrame({
            "p_brand": cudf.Series([], dtype="object"),
            "p_type": cudf.Series([], dtype="object"),
            "p_size": cudf.Series([], dtype="int32"),
            "supplier_cnt": cudf.Series([], dtype="int64"),
        })

    # --- Build group keys (cuDF) ---
    group_df = joined[["p_brand", "p_type", "p_size"]].drop_duplicates().reset_index(drop=True)
    group_df["_gid"] = cudf.Series(range(len(group_df)), dtype="int64")

    joined_with_gid = joined.merge(group_df, on=["p_brand", "p_type", "p_size"])

    num_groups = len(group_df)
    max_supp = int(joined_with_gid["ps_suppkey"].max()) + 1

    # --- GPU-based unique count per group ---
    group_ids_t = torch.as_tensor(joined_with_gid["_gid"].to_cupy(), dtype=torch.int64).cuda()
    supp_ids_t = torch.as_tensor(joined_with_gid["ps_suppkey"].to_cupy(), dtype=torch.int64).cuda()
    counts_t = torch.zeros(num_groups, dtype=torch.int64, device="cuda")

    _EXT.group_counts(group_ids_t, supp_ids_t, counts_t, num_groups, max_supp)

    # --- Assemble result ---
    result = cudf.DataFrame({
        "p_brand": group_df["p_brand"],
        "p_type": group_df["p_type"],
        "p_size": group_df["p_size"],
        "supplier_cnt": cudf.Series(counts_t.cpu().numpy(), dtype="int64"),
    })

    result = result.sort_values(
        by=["supplier_cnt", "p_brand", "p_type", "p_size"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)

    return result
