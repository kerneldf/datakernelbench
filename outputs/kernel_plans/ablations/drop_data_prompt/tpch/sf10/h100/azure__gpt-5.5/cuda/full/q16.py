import os
import tempfile
from typing import Any

import cudf
import torch
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cstdint>

#define BLOCK_SIZE 256

__device__ __forceinline__ unsigned long long q16_mix64(unsigned long long x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

__global__ void q16_insert_count_kernel(
    const int64_t* __restrict__ group_ids,
    const int64_t* __restrict__ supp_ids,
    int64_t n,
    int64_t num_groups,
    unsigned long long supp_stride,
    unsigned long long* __restrict__ table,
    int64_t capacity,
    int64_t* __restrict__ counts
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }

    int64_t gid_i = group_ids[idx];
    int64_t supp_i = supp_ids[idx];
    if (gid_i < 0 || gid_i >= num_groups || supp_i < 0) {
        return;
    }

    unsigned long long gid = static_cast<unsigned long long>(gid_i);
    unsigned long long supp = static_cast<unsigned long long>(supp_i);

    // Exact composite key for (group_id, supplier_id), shifted by 1 so 0 is empty.
    unsigned long long key = gid * supp_stride + supp + 1ULL;
    if (key == 0ULL) {
        return;
    }

    unsigned long long mask = static_cast<unsigned long long>(capacity - 1);
    unsigned long long pos = q16_mix64(key) & mask;

    for (int64_t probe = 0; probe < capacity; ++probe) {
        unsigned long long old = atomicCAS(&table[pos], 0ULL, key);
        if (old == 0ULL) {
            atomicAdd(reinterpret_cast<unsigned long long*>(&counts[gid_i]), 1ULL);
            return;
        }
        if (old == key) {
            return;
        }
        pos = (pos + 1ULL) & mask;
    }
}

torch::Tensor q16_distinct_count_launcher(
    torch::Tensor group_ids,
    torch::Tensor supp_ids,
    int64_t num_groups,
    int64_t capacity,
    int64_t supp_stride
) {
    TORCH_CHECK(group_ids.scalar_type() == torch::kInt64, "group_ids must be int64");
    TORCH_CHECK(supp_ids.scalar_type() == torch::kInt64, "supp_ids must be int64");
    TORCH_CHECK(group_ids.numel() == supp_ids.numel(), "group_ids and supp_ids length mismatch");
    TORCH_CHECK(num_groups >= 0, "num_groups must be non-negative");
    TORCH_CHECK(capacity >= 1, "capacity must be positive");
    TORCH_CHECK((capacity & (capacity - 1)) == 0, "capacity must be a power of two");
    TORCH_CHECK(supp_stride > 0, "supp_stride must be positive");

    if (!group_ids.is_cuda()) {
        group_ids = group_ids.to(torch::kCUDA);
    }
    if (!supp_ids.is_cuda()) {
        supp_ids = supp_ids.to(torch::kCUDA);
    }

    group_ids = group_ids.contiguous();
    supp_ids = supp_ids.contiguous();

    TORCH_CHECK(group_ids.is_cuda(), "group_ids must be CUDA after transfer");
    TORCH_CHECK(supp_ids.is_cuda(), "supp_ids must be CUDA after transfer");
    TORCH_CHECK(group_ids.get_device() == supp_ids.get_device(), "input tensors must be on the same CUDA device");

    c10::cuda::CUDAGuard device_guard(group_ids.device());

    auto opts = group_ids.options().dtype(torch::kInt64);
    torch::Tensor counts = torch::zeros({num_groups}, opts);

    int64_t n = group_ids.numel();
    if (n == 0 || num_groups == 0) {
        return counts;
    }

    TORCH_CHECK(capacity >= 2 * n, "hash capacity must be at least 2x input rows");

    torch::Tensor table = torch::zeros({capacity}, opts);

    int blocks = static_cast<int>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    q16_insert_count_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
        group_ids.data_ptr<int64_t>(),
        supp_ids.data_ptr<int64_t>(),
        n,
        num_groups,
        static_cast<unsigned long long>(supp_stride),
        reinterpret_cast<unsigned long long*>(table.data_ptr<int64_t>()),
        capacity,
        counts.data_ptr<int64_t>()
    );

    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "q16_insert_count_kernel launch failed: ", cudaGetErrorString(err));

    return counts;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q16_distinct_count_launcher", &q16_distinct_count_launcher,
          "TPC-H Q16 count distinct suppliers per group using a CUDA hash table");
}
'''


def _load_cuda() -> Any:
    """
    Compile the CUDA extension once for this Python process.

    The hot path in this module is the CUDA hash-table kernel embedded in
    ``_CUDA_SOURCE``. cuDF still handles string predicates and joins, while the
    extension replaces the eager PyTorch ``stack -> unique -> scatter_add`` path
    with one GPU pass over compact integer group/supplier ids.
    """
    base_dir = os.path.join(tempfile.gettempdir(), "q16_cuda_ext_src")
    build_dir = os.path.join(base_dir, "build")
    os.makedirs(build_dir, exist_ok=True)
    cu_path = os.path.join(base_dir, "q16_kernels.cu")
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)

    return load(
        name="q16_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


_EXT = _load_cuda()


def _next_power_of_two(x: int) -> int:
    """Return the next power-of-two integer, used for CUDA hash-table sizing."""
    if x <= 1:
        return 1
    return 1 << (x - 1).bit_length()


def _empty_result() -> cudf.DataFrame:
    """Build the required empty cuDF result with the reference column order/dtypes."""
    return cudf.DataFrame(
        {
            "p_brand": cudf.Series([], dtype="object"),
            "p_type": cudf.Series([], dtype="object"),
            "p_size": cudf.Series([], dtype="int32"),
            "supplier_cnt": cudf.Series([], dtype="int64"),
        }
    )


def _query_core(
    group_ids: torch.Tensor,
    supp_ids: torch.Tensor,
    num_groups: int,
) -> torch.Tensor:
    """
    Count distinct ``ps_suppkey`` per integer group on the GPU using CUDA.

    This replaces the reference eager PyTorch path:
    ``torch.stack([gid, supp]) -> torch.unique(dim=0) -> scatter_add``.
    The CUDA kernel inserts composite ``(group_id, supplier_id)`` keys into an
    open-addressed GPU hash table and atomically increments a group count only
    for the first insertion of each distinct pair. For this memory-bound
    distinct-count step, it avoids sort/unique temporaries and performs one
    compact pass over integer columns.
    """
    n = int(group_ids.numel())
    device = group_ids.device if group_ids.is_cuda else torch.device("cuda")
    if num_groups <= 0:
        return torch.zeros(0, dtype=torch.int64, device=device)
    if n == 0:
        return torch.zeros(num_groups, dtype=torch.int64, device=device)

    if not group_ids.is_cuda:
        group_ids = group_ids.to(device="cuda")
    if not supp_ids.is_cuda:
        supp_ids = supp_ids.to(device=group_ids.device)

    group_ids = group_ids.contiguous().to(dtype=torch.int64)
    supp_ids = supp_ids.contiguous().to(dtype=torch.int64)

    max_supp = int(torch.max(supp_ids).item())
    supp_stride = max_supp + 1
    if supp_stride <= 0:
        supp_stride = 1

    capacity = _next_power_of_two(max(16, n * 2))
    return _EXT.q16_distinct_count_launcher(
        group_ids,
        supp_ids,
        int(num_groups),
        int(capacity),
        int(supp_stride),
    )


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
        TPC-H Q16. cuDF performs string filtering, supplier anti-filtering, and
        hash joins, which are a good fit for variable-length columns and table
        reshaping. The integer distinct-count hot path then runs in a custom
        CUDA kernel: filtered/joined rows are represented as compact
        ``(_gid, ps_suppkey)`` tensors, and a fused GPU hash-table pass counts
        distinct suppliers per group. This avoids the reference PyTorch
        ``torch.unique(dim=0)`` materialization/sort path and reduces temporary
        tensor traffic for the memory-bound aggregation step.

    Params:
        tables (dict[str, cudf.DataFrame]): Input tables containing ``part``,
            ``partsupp``, and ``supplier``.
        excluded_brand (str): Brand excluded by ``p_brand <> excluded_brand``.
        excluded_type_prefix (str): Prefix excluded by
            ``p_type NOT LIKE '<prefix>%'``.
        sizes (tuple[int, ...]): Allowed ``p_size`` values.
        bad_supplier_comment_pattern (str): SQL LIKE-style pattern used by the
            supplier exclusion subquery; matched with the same simple
            ``'%' -> '.*'`` regex conversion as the reference.
    """
    df_part = tables["part"]
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]

    part_mask = (
        (df_part["p_brand"] != excluded_brand)
        & (~df_part["p_type"].str.startswith(excluded_type_prefix))
        & (df_part["p_size"].isin(list(sizes)))
    )
    part_filtered = df_part.loc[
        part_mask, ["p_partkey", "p_brand", "p_type", "p_size"]
    ]

    if len(part_filtered) == 0:
        return _empty_result()

    group_df = (
        part_filtered[["p_brand", "p_type", "p_size"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    if len(group_df) == 0:
        return _empty_result()

    group_df["_gid"] = cudf.Series(range(len(group_df)), dtype="int64")

    part_with_gid = part_filtered.merge(
        group_df, on=["p_brand", "p_type", "p_size"]
    )[["p_partkey", "_gid"]]

    bad_regex = bad_supplier_comment_pattern.replace("%", ".*")
    bad_suppliers = df_supplier[
        df_supplier["s_comment"].str.match(bad_regex)
    ]["s_suppkey"]

    ps_filtered = df_partsupp[
        ~df_partsupp["ps_suppkey"].isin(bad_suppliers)
    ][["ps_partkey", "ps_suppkey"]]

    joined_ids = part_with_gid.merge(
        ps_filtered,
        left_on="p_partkey",
        right_on="ps_partkey",
    )[["_gid", "ps_suppkey"]]

    if len(joined_ids) == 0:
        return _empty_result()

    group_ids_t = torch.as_tensor(joined_ids["_gid"].to_cupy(), dtype=torch.int64)
    supp_ids_t = torch.as_tensor(joined_ids["ps_suppkey"].to_cupy(), dtype=torch.int64)

    counts_t = _query_core(group_ids_t, supp_ids_t, int(len(group_df)))

    result = cudf.DataFrame(
        {
            "p_brand": group_df["p_brand"],
            "p_type": group_df["p_type"],
            "p_size": group_df["p_size"],
            "supplier_cnt": cudf.Series(counts_t, dtype="int64"),
        }
    )

    result = result[result["supplier_cnt"] > 0]
    if len(result) == 0:
        return _empty_result()

    result = result.sort_values(
        by=["supplier_cnt", "p_brand", "p_type", "p_size"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)

    return result
