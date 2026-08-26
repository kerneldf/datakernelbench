import os
import re
import tempfile
from typing import Any

import cupy as cp
import cudf
import dask_cudf
import torch
from torch.utils.cpp_extension import load
from torch.utils.dlpack import to_dlpack


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/ATen.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>

#define BLOCK_SIZE 256

__device__ __forceinline__ uint64_t _mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

__device__ __forceinline__ uint64_t _pack_q16_key(
    int64_t brand_code,
    int64_t type_code,
    int64_t p_size,
    int64_t suppkey
) {
    uint64_t s = ((uint64_t)suppkey) & 0xffffffffULL;
    uint64_t sz = ((uint64_t)p_size) & 0x3ffULL;
    uint64_t ty = ((uint64_t)(type_code + 1)) & 0x7ffULL;
    uint64_t br = ((uint64_t)(brand_code + 1)) & 0x3ffULL;
    return (br << 53) | (ty << 42) | (sz << 32) | s;
}

__global__ void q16_count_kernel(
    const int64_t* __restrict__ brand,
    const int64_t* __restrict__ type,
    const int64_t* __restrict__ size,
    const int64_t* __restrict__ supp,
    unsigned long long* __restrict__ table,
    unsigned long long* __restrict__ counts,
    int64_t n,
    uint64_t hash_mask,
    int64_t type_stride
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }

    int64_t b = brand[idx];
    int64_t t = type[idx];
    int64_t sz_raw = size[idx];
    int64_t s = supp[idx];

    uint64_t key64 = _pack_q16_key(b, t, sz_raw, s);
    unsigned long long key = (unsigned long long)key64;
    unsigned long long slot = (unsigned long long)(_mix64(key64) & hash_mask);
    const unsigned long long EMPTY = 0xffffffffffffffffULL;

    bool is_new = false;
    for (uint64_t probe = 0; probe <= hash_mask; ++probe) {
        unsigned long long old = atomicCAS(&table[slot], EMPTY, key);
        if (old == EMPTY) {
            is_new = true;
            break;
        }
        if (old == key) {
            break;
        }
        slot = (slot + 1ULL) & (unsigned long long)hash_mask;
    }

    if (is_new) {
        int64_t group_idx = (((b + 1) * type_stride) + (t + 1)) * 64 + sz_raw;
        atomicAdd(&counts[group_idx], 1ULL);
    }
}

__global__ void q16_dedup_kernel(
    const int64_t* __restrict__ brand,
    const int64_t* __restrict__ type,
    const int64_t* __restrict__ size,
    const int64_t* __restrict__ supp,
    unsigned long long* __restrict__ table,
    bool* __restrict__ keep,
    int64_t n,
    uint64_t mask
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }

    uint64_t key64 = _pack_q16_key(brand[idx], type[idx], size[idx], supp[idx]);
    unsigned long long key = (unsigned long long)key64;
    unsigned long long slot = (unsigned long long)(_mix64(key64) & mask);
    const unsigned long long EMPTY = 0xffffffffffffffffULL;

    bool is_new = false;
    for (uint64_t probe = 0; probe <= mask; ++probe) {
        unsigned long long old = atomicCAS(&table[slot], EMPTY, key);
        if (old == EMPTY) {
            is_new = true;
            break;
        }
        if (old == key) {
            break;
        }
        slot = (slot + 1ULL) & (unsigned long long)mask;
    }

    keep[idx] = is_new;
}

torch::Tensor q16_count_launcher(
    torch::Tensor brand,
    torch::Tensor type,
    torch::Tensor size,
    torch::Tensor supp,
    int64_t brand_count,
    int64_t type_count
) {
    TORCH_CHECK(brand.is_cuda(), "brand must be CUDA");
    TORCH_CHECK(type.is_cuda(), "type must be CUDA");
    TORCH_CHECK(size.is_cuda(), "size must be CUDA");
    TORCH_CHECK(supp.is_cuda(), "supp must be CUDA");
    TORCH_CHECK(brand.scalar_type() == torch::kInt64, "brand must be int64");
    TORCH_CHECK(type.scalar_type() == torch::kInt64, "type must be int64");
    TORCH_CHECK(size.scalar_type() == torch::kInt64, "size must be int64");
    TORCH_CHECK(supp.scalar_type() == torch::kInt64, "supp must be int64");
    TORCH_CHECK(brand.numel() == type.numel(), "brand/type length mismatch");
    TORCH_CHECK(brand.numel() == size.numel(), "brand/size length mismatch");
    TORCH_CHECK(brand.numel() == supp.numel(), "brand/supp length mismatch");

    brand = brand.contiguous();
    type = type.contiguous();
    size = size.contiguous();
    supp = supp.contiguous();

    int64_t n = (int64_t)supp.numel();
    int64_t type_stride = type_count + 1;
    int64_t count_len = (brand_count + 1) * type_stride * 64;
    auto counts = torch::zeros({count_len}, supp.options().dtype(torch::kInt64));

    if (n == 0) {
        return counts;
    }

    uint64_t table_size = 1ULL;
    uint64_t need = (uint64_t)n * 2ULL;
    while (table_size < need) {
        table_size <<= 1;
    }

    auto table_i64 = torch::full(
        {(int64_t)table_size},
        (int64_t)-1,
        supp.options().dtype(torch::kInt64)
    );

    int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    q16_count_kernel<<<blocks, BLOCK_SIZE>>>(
        brand.data_ptr<int64_t>(),
        type.data_ptr<int64_t>(),
        size.data_ptr<int64_t>(),
        supp.data_ptr<int64_t>(),
        reinterpret_cast<unsigned long long*>(table_i64.data_ptr<int64_t>()),
        reinterpret_cast<unsigned long long*>(counts.data_ptr<int64_t>()),
        n,
        table_size - 1ULL,
        type_stride
    );

    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "q16_count_kernel launch failed: ", cudaGetErrorString(err));

    return counts;
}

torch::Tensor q16_dedup_launcher(
    torch::Tensor brand,
    torch::Tensor type,
    torch::Tensor size,
    torch::Tensor supp
) {
    TORCH_CHECK(brand.is_cuda(), "brand must be CUDA");
    TORCH_CHECK(type.is_cuda(), "type must be CUDA");
    TORCH_CHECK(size.is_cuda(), "size must be CUDA");
    TORCH_CHECK(supp.is_cuda(), "supp must be CUDA");
    TORCH_CHECK(brand.scalar_type() == torch::kInt64, "brand must be int64");
    TORCH_CHECK(type.scalar_type() == torch::kInt64, "type must be int64");
    TORCH_CHECK(size.scalar_type() == torch::kInt64, "size must be int64");
    TORCH_CHECK(supp.scalar_type() == torch::kInt64, "supp must be int64");

    brand = brand.contiguous();
    type = type.contiguous();
    size = size.contiguous();
    supp = supp.contiguous();

    int64_t n = (int64_t)supp.numel();
    auto keep = torch::empty({n}, supp.options().dtype(torch::kBool));
    if (n == 0) {
        return keep;
    }

    uint64_t table_size = 1ULL;
    uint64_t need = (uint64_t)n * 2ULL;
    while (table_size < need) {
        table_size <<= 1;
    }

    auto table_i64 = torch::full(
        {(int64_t)table_size},
        (int64_t)-1,
        supp.options().dtype(torch::kInt64)
    );

    int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    q16_dedup_kernel<<<blocks, BLOCK_SIZE>>>(
        brand.data_ptr<int64_t>(),
        type.data_ptr<int64_t>(),
        size.data_ptr<int64_t>(),
        supp.data_ptr<int64_t>(),
        reinterpret_cast<unsigned long long*>(table_i64.data_ptr<int64_t>()),
        keep.data_ptr<bool>(),
        n,
        table_size - 1ULL
    );

    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "q16_dedup_kernel launch failed: ", cudaGetErrorString(err));

    return keep;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q16_count_launcher", &q16_count_launcher, "TPC-H Q16 partition count-distinct groups (CUDA)");
    m.def("q16_dedup_launcher", &q16_dedup_launcher, "TPC-H Q16 partition-local distinct rows (CUDA)");
}
'''


_EXT: Any = None


def _load_cuda() -> Any:
    """Compile the CUDA extension lazily on the worker that first processes a partition."""
    tmpdir = tempfile.mkdtemp(prefix="q16_cuda_")
    cu_path = os.path.join(tmpdir, "_q16_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q16_cuda_ext_v2",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


def _get_ext() -> Any:
    """Return the cached compiled CUDA extension; only kernels/handles are cached, never data."""
    global _EXT
    if _EXT is None:
        _EXT = _load_cuda()
    return _EXT


def _torch_to_cupy(t: torch.Tensor) -> cp.ndarray:
    """Convert a CUDA Torch tensor to a CuPy array through DLPack without host transfer."""
    try:
        return cp.from_dlpack(t)
    except TypeError:
        return cp.from_dlpack(to_dlpack(t))


def _query_core_count(
    p_brand_code: torch.Tensor,
    p_type_code: torch.Tensor,
    p_size: torch.Tensor,
    ps_suppkey: torch.Tensor,
    brand_count: int,
    type_count: int,
) -> torch.Tensor:
    """
    GPU tensor core for the single-partition Q16 COUNT(DISTINCT).

    Runs on CUDA tensors and fuses duplicate elimination of
    (brand_code, type_code, size, suppkey) with per-group supplier counting.  A single
    open-addressing hash table determines first occurrences; only first occurrences
    perform one atomic add to the compact group-count array.
    """
    return _get_ext().q16_count_launcher(
        p_brand_code.contiguous(),
        p_type_code.contiguous(),
        p_size.contiguous(),
        ps_suppkey.contiguous(),
        int(brand_count),
        int(type_count),
    )


def _query_core_agg(
    p_brand_code: torch.Tensor,
    p_type_code: torch.Tensor,
    p_size: torch.Tensor,
    ps_suppkey: torch.Tensor,
) -> torch.Tensor:
    """
    GPU tensor core for optional partition-local DISTINCT.

    Runs entirely on CUDA tensors.  It marks the first occurrence of each
    partition-local (brand_code, type_code, size, suppkey) tuple, avoiding the reference
    Torch stack/unique/scatter sequence when a multi-partition fallback needs local
    pre-distinct before dask-cuDF's global reduce.
    """
    if int(ps_suppkey.numel()) == 0:
        return torch.empty((0,), dtype=torch.bool, device=ps_suppkey.device)
    return _get_ext().q16_dedup_launcher(
        p_brand_code.contiguous(),
        p_type_code.contiguous(),
        p_size.contiguous(),
        ps_suppkey.contiguous(),
    )


def _empty_count_frame() -> cudf.DataFrame:
    """Return an empty result-like cuDF frame for empty partitions."""
    return cudf.DataFrame(
        {
            "p_brand": cudf.Series(dtype="object"),
            "p_type": cudf.Series(dtype="object"),
            "p_size": cudf.Series(dtype="int64"),
            "supplier_cnt": cudf.Series(dtype="int64"),
        }
    )


def _process_partition_count(df_part: cudf.DataFrame) -> cudf.DataFrame:
    """
    Partition cuDF wrapper for fused CUDA count-distinct aggregation.

    dask-cuDF supplies the already-filtered joined partition.  cuDF converts strings to
    partition-local categorical codes and builds the small group-label table; Torch
    tensors feed a CUDA kernel that counts distinct suppliers per coded group in one
    pass.  The wrapper gathers the compact CUDA count array back into a cuDF DataFrame
    with the SQL output columns, so no large global drop_duplicates/groupby is needed
    for the benchmark's single-partition layout.
    """
    if df_part.shape[0] == 0:
        return _empty_count_frame()

    df_work = df_part.reset_index(drop=True)

    p_brand_cat = df_work["p_brand"].astype("category")
    p_type_cat = df_work["p_type"].astype("category")
    brand_count = int(len(p_brand_cat.cat.categories))
    type_count = int(len(p_type_cat.cat.categories))

    brand_codes = p_brand_cat.cat.codes.astype("int64")
    type_codes = p_type_cat.cat.codes.astype("int64")

    counts_t = _query_core_count(
        torch.as_tensor(brand_codes.to_cupy(), dtype=torch.int64),
        torch.as_tensor(type_codes.to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_work["p_size"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_work["ps_suppkey"].to_cupy(), dtype=torch.int64),
        brand_count,
        type_count,
    )

    group_labels = cudf.DataFrame(
        {
            "p_brand": df_work["p_brand"],
            "p_type": df_work["p_type"],
            "p_size": df_work["p_size"],
            "_b": brand_codes,
            "_t": type_codes,
        }
    ).drop_duplicates(subset=["_b", "_t", "p_size"])
    group_labels = group_labels.reset_index(drop=True)

    type_stride = type_count + 1
    group_idx = (
        ((group_labels["_b"] + 1) * type_stride + (group_labels["_t"] + 1)) * 64
        + group_labels["p_size"]
    ).astype("int64")

    counts_cp = _torch_to_cupy(counts_t)
    idx_cp = group_idx.to_cupy()
    group_labels["supplier_cnt"] = cudf.Series(counts_cp[idx_cp])

    out = group_labels[["p_brand", "p_type", "p_size", "supplier_cnt"]]
    out = out[out["supplier_cnt"] > 0]
    return out


def _process_partition_agg(df_part: cudf.DataFrame) -> cudf.DataFrame:
    """
    Partition cuDF wrapper for optional CUDA pre-distinct.

    dask-cuDF passes one joined partition here.  cuDF string columns are converted to
    partition-local categorical codes, numeric columns become Torch CUDA tensors, and
    the CUDA kernel emits a boolean keep mask for a later global dask-cuDF distinct.
    """
    if df_part.shape[0] == 0:
        return cudf.DataFrame(
            {
                "p_brand": cudf.Series(dtype="object"),
                "p_type": cudf.Series(dtype="object"),
                "p_size": cudf.Series(dtype="int64"),
                "ps_suppkey": cudf.Series(dtype="int64"),
            }
        )

    df_work = df_part.reset_index(drop=True)
    p_brand_cat = df_work["p_brand"].astype("category")
    p_type_cat = df_work["p_type"].astype("category")

    keep_t = _query_core_agg(
        torch.as_tensor(p_brand_cat.cat.codes.to_cupy(), dtype=torch.int64),
        torch.as_tensor(p_type_cat.cat.codes.to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_work["p_size"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_work["ps_suppkey"].to_cupy(), dtype=torch.int64),
    )

    return df_work[cudf.Series(keep_t)][["p_brand", "p_type", "p_size", "ps_suppkey"]]


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    excluded_brand: str = "Brand#45",
    excluded_type_prefix: str = "MEDIUM POLISHED",
    sizes: tuple[int, ...] = (49, 14, 23, 45, 19, 3, 36, 9),
    complaint_token_1: str = "Customer",
    complaint_token_2: str = "Complaints",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            p_brand,
            p_type,
            p_size,
            count(DISTINCT ps_suppkey) AS supplier_cnt
        FROM
            partsupp,
            part
        WHERE
            p_partkey = ps_partkey
            AND p_brand <> 'Brand#45'
            AND p_type NOT LIKE 'MEDIUM POLISHED%'
            AND p_size IN (49, 14, 23, 45, 19, 3, 36, 9)
            AND ps_suppkey NOT IN (
                SELECT
                    s_suppkey
                FROM
                    supplier
                WHERE
                    s_comment LIKE '%Customer%Complaints%')
        GROUP BY
            p_brand,
            p_type,
            p_size
        ORDER BY
            supplier_cnt DESC,
            p_brand,
            p_type,
            p_size;

    Description:
        dask-cuDF performs lazy supplier filtering, part filtering, and the
        partsupp/part join.  For the benchmark's single-partition layout, the joined
        partition is aggregated by a fused hand-written CUDA hash kernel: each row
        probes a distinct (p_brand, p_type, p_size, ps_suppkey) hash set and first
        occurrences increment compact per-group counters.  This replaces the reference
        local Torch unique plus global cuDF drop_duplicates/groupby over millions of
        string-bearing rows with one GPU pass and a small group-label projection.  A
        correct multi-partition fallback keeps CUDA partition pre-distinct followed by
        dask-cuDF global distinct/groupby.

    Params:
        excluded_brand (str): Brand value excluded by p_brand <> literal.
        excluded_type_prefix (str): Prefix excluded by p_type NOT LIKE '<prefix>%'.
        sizes (tuple[int, ...]): Literal p_size IN-list.
        complaint_token_1 (str): First token in supplier complaint LIKE pattern.
        complaint_token_2 (str): Second token in supplier complaint LIKE pattern.
    """
    df_part = tables["part"]
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]

    complaint_pattern = (
        re.escape(complaint_token_1) + ".*" + re.escape(complaint_token_2)
    )

    bad_suppkeys = df_supplier[
        df_supplier["s_comment"].str.contains(complaint_pattern, regex=True)
    ][["s_suppkey"]].compute()

    df_part_filtered = df_part[
        (df_part["p_brand"] != excluded_brand)
        & (~df_part["p_type"].str.startswith(excluded_type_prefix))
        & (df_part["p_size"].isin(list(sizes)))
    ][["p_partkey", "p_brand", "p_type", "p_size"]]

    df_partsupp_filtered = df_partsupp[["ps_partkey", "ps_suppkey"]]
    if bad_suppkeys.shape[0] > 0:
        df_partsupp_filtered = df_partsupp_filtered[
            ~df_partsupp_filtered["ps_suppkey"].isin(bad_suppkeys["s_suppkey"])
        ]

    joined = df_partsupp_filtered.merge(
        df_part_filtered,
        left_on="ps_partkey",
        right_on="p_partkey",
    )[["p_brand", "p_type", "p_size", "ps_suppkey"]]

    if int(joined.npartitions) == 1:
        meta_count = _empty_count_frame()
        result_ddf = joined.map_partitions(_process_partition_count, meta=meta_count)
        result = result_ddf.compute()
    else:
        meta_distinct = cudf.DataFrame(
            {
                "p_brand": cudf.Series(dtype="object"),
                "p_type": cudf.Series(dtype="object"),
                "p_size": cudf.Series(dtype="int64"),
                "ps_suppkey": cudf.Series(dtype="int64"),
            }
        )
        partial_distinct = joined.map_partitions(
            _process_partition_agg,
            meta=meta_distinct,
        )
        global_distinct = partial_distinct.drop_duplicates(
            subset=["p_brand", "p_type", "p_size", "ps_suppkey"]
        )
        grouped = (
            global_distinct.groupby(["p_brand", "p_type", "p_size"])["ps_suppkey"]
            .count()
            .reset_index()
            .rename(columns={"ps_suppkey": "supplier_cnt"})
        )
        result = grouped.compute()

    result = result.sort_values(
        by=["supplier_cnt", "p_brand", "p_type", "p_size"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)

    return result
