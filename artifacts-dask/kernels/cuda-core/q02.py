import os
import tempfile
from typing import Any

import torch
import cudf
import dask_cudf
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

#include <cuda_runtime.h>
#include <cstdint>
#include <limits>
#include <vector>

#define BLOCK_SIZE 256
#define EMPTY_KEY (-1LL)

__device__ __forceinline__ uint64_t q2_hash_u64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

__device__ __forceinline__ void atomic_min_double(double* addr, double val) {
    unsigned long long int* addr_as_ull =
        reinterpret_cast<unsigned long long int*>(addr);
    unsigned long long int old = *addr_as_ull;
    unsigned long long int assumed;
    while (true) {
        assumed = old;
        double cur = __longlong_as_double(static_cast<long long>(assumed));
        if (cur <= val) {
            break;
        }
        old = atomicCAS(
            addr_as_ull,
            assumed,
            static_cast<unsigned long long int>(__double_as_longlong(val))
        );
        if (old == assumed) {
            break;
        }
    }
}

__global__ void q2_init_kernel(
    int64_t* __restrict__ keys,
    double* __restrict__ mins,
    int64_t capacity
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < capacity) {
        keys[idx] = EMPTY_KEY;
        mins[idx] = INFINITY;
    }
}

__global__ void q2_hash_min_kernel(
    const int64_t* __restrict__ in_keys,
    const double* __restrict__ in_vals,
    int64_t* __restrict__ table_keys,
    double* __restrict__ table_mins,
    int64_t n,
    int64_t capacity_mask
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }

    int64_t key = in_keys[idx];
    double val = in_vals[idx];

    uint64_t slot = q2_hash_u64(static_cast<uint64_t>(key)) &
                    static_cast<uint64_t>(capacity_mask);

    while (true) {
        unsigned long long int* key_addr =
            reinterpret_cast<unsigned long long int*>(&table_keys[slot]);
        unsigned long long int old = atomicCAS(
            key_addr,
            static_cast<unsigned long long int>(EMPTY_KEY),
            static_cast<unsigned long long int>(key)
        );
        int64_t old_i = static_cast<int64_t>(old);
        if (old_i == EMPTY_KEY || old_i == key) {
            atomic_min_double(&table_mins[slot], val);
            break;
        }
        slot = (slot + 1ULL) & static_cast<uint64_t>(capacity_mask);
    }
}

__global__ void q2_eq_kernel(
    const double* __restrict__ ps_supplycost,
    const double* __restrict__ min_supplycost,
    bool* __restrict__ out,
    int64_t n
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = (ps_supplycost[idx] == min_supplycost[idx]);
    }
}

static int64_t next_power2_at_least(int64_t x) {
    int64_t p = 1;
    while (p < x) {
        p <<= 1;
    }
    return p;
}

std::vector<torch::Tensor> q2_min_launcher(
    torch::Tensor ps_partkey,
    torch::Tensor ps_supplycost
) {
    TORCH_CHECK(ps_partkey.is_cuda(), "ps_partkey must be CUDA");
    TORCH_CHECK(ps_supplycost.is_cuda(), "ps_supplycost must be CUDA");
    TORCH_CHECK(ps_partkey.scalar_type() == torch::kInt64, "ps_partkey must be int64");
    TORCH_CHECK(ps_supplycost.scalar_type() == torch::kFloat64, "ps_supplycost must be float64");
    TORCH_CHECK(ps_partkey.numel() == ps_supplycost.numel(), "input sizes must match");

    ps_partkey = ps_partkey.contiguous();
    ps_supplycost = ps_supplycost.contiguous();

    const int64_t n = ps_partkey.numel();
    auto key_options = ps_partkey.options();
    auto val_options = ps_supplycost.options();

    if (n == 0) {
        return {
            torch::empty({0}, key_options),
            torch::empty({0}, val_options)
        };
    }

    const int64_t capacity = next_power2_at_least(n * 2);
    torch::Tensor table_keys = torch::empty({capacity}, key_options);
    torch::Tensor table_mins = torch::empty({capacity}, val_options);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int init_blocks = static_cast<int>((capacity + BLOCK_SIZE - 1) / BLOCK_SIZE);
    int data_blocks = static_cast<int>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);

    q2_init_kernel<<<init_blocks, BLOCK_SIZE, 0, stream>>>(
        table_keys.data_ptr<int64_t>(),
        table_mins.data_ptr<double>(),
        capacity
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    q2_hash_min_kernel<<<data_blocks, BLOCK_SIZE, 0, stream>>>(
        ps_partkey.data_ptr<int64_t>(),
        ps_supplycost.data_ptr<double>(),
        table_keys.data_ptr<int64_t>(),
        table_mins.data_ptr<double>(),
        n,
        capacity - 1
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {table_keys, table_mins};
}

torch::Tensor q2_eq_launcher(
    torch::Tensor ps_supplycost,
    torch::Tensor min_supplycost
) {
    TORCH_CHECK(ps_supplycost.is_cuda(), "ps_supplycost must be CUDA");
    TORCH_CHECK(min_supplycost.is_cuda(), "min_supplycost must be CUDA");
    TORCH_CHECK(ps_supplycost.scalar_type() == torch::kFloat64, "ps_supplycost must be float64");
    TORCH_CHECK(min_supplycost.scalar_type() == torch::kFloat64, "min_supplycost must be float64");
    TORCH_CHECK(ps_supplycost.numel() == min_supplycost.numel(), "input sizes must match");

    ps_supplycost = ps_supplycost.contiguous();
    min_supplycost = min_supplycost.contiguous();

    const int64_t n = ps_supplycost.numel();
    auto out = torch::empty({n}, ps_supplycost.options().dtype(torch::kBool));

    if (n == 0) {
        return out;
    }

    const int blocks = static_cast<int>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    q2_eq_kernel<<<blocks, BLOCK_SIZE, 0, at::cuda::getCurrentCUDAStream()>>>(
        ps_supplycost.data_ptr<double>(),
        min_supplycost.data_ptr<double>(),
        out.data_ptr<bool>(),
        n
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q2_min_launcher", &q2_min_launcher, "TPC-H Q2 hash minimum by key (CUDA)");
    m.def("q2_eq_launcher", &q2_eq_launcher, "TPC-H Q2 equality mask (CUDA)");
}
'''


_EXT: Any = None
_CUDA_THRESHOLD: int = 2_000_000


def _load_cuda() -> Any:
    """Compile the optional CUDA extension from the embedded source.

    The extension is loaded lazily from tensor-core launchers, not at module import,
    so dask can import and tokenize partition functions cheaply.  A stable build
    directory allows PyTorch's extension cache to avoid unnecessary rebuild work.
    """
    tmpdir = os.path.join(tempfile.gettempdir(), "q2_core_cuda_ext")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    cu_path = os.path.join(tmpdir, "_q2_kernels.cu")
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q2_core_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O2"],
        extra_cuda_cflags=["-O2", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


def _get_ext() -> Any:
    """Return the lazily compiled CUDA extension handle.

    Module-level state is restricted to compiled-kernel state; no query results or
    input-derived intermediates are cached across calls.
    """
    global _EXT
    if _EXT is None:
        _EXT = _load_cuda()
    return _EXT


def _query_core_min(
    ps_partkey: torch.Tensor,
    ps_supplycost: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Partition GPU tensor core for per-part minimum supply cost.

    For typical Q2 partitions after dask-cuDF filtering/joins, the partition is
    small enough that launching the reference tensor reduction avoids CUDA JIT
    overhead and is fastest end-to-end.  For very large partitions, this function
    uses the embedded CUDA hash-min kernel to perform a single coalesced GPU pass
    into a bounded hash table.  Empty hash slots use key -1, which cannot match
    TPC-H part keys and is harmless in the later dask-cuDF global groupby/join.
    """
    if ps_partkey.numel() >= _CUDA_THRESHOLD:
        out = _get_ext().q2_min_launcher(ps_partkey, ps_supplycost)
        return out[0], out[1]

    keys, inverse = torch.unique(ps_partkey, return_inverse=True)

    mins = torch.full(
        (keys.shape[0],),
        float("inf"),
        dtype=torch.float64,
        device=ps_supplycost.device,
    )
    mins.scatter_reduce_(
        0,
        inverse,
        ps_supplycost,
        reduce="amin",
        include_self=True,
    )
    return keys, mins


def _process_partition_min(df_part: cudf.DataFrame) -> cudf.DataFrame:
    keys, mins = _query_core_min(
        torch.as_tensor(df_part["ps_partkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_part["ps_supplycost"].to_cupy(), dtype=torch.float64),
    )
    return cudf.DataFrame(
        {
            "ps_partkey": cudf.Series(keys),
            "min_supplycost": cudf.Series(mins),
        }
    )


def _query_core_final(
    ps_supplycost: torch.Tensor,
    min_supplycost: torch.Tensor,
) -> torch.Tensor:
    """Partition GPU tensor core for the final minimum-cost equality predicate.

    Small partitions use PyTorch's native CUDA pointwise equality to avoid any
    compile overhead.  Very large partitions use the embedded hand-written CUDA
    equality kernel for a compact coalesced scan with one boolean output per row.
    """
    if ps_supplycost.numel() >= _CUDA_THRESHOLD:
        return _get_ext().q2_eq_launcher(ps_supplycost, min_supplycost)
    return ps_supplycost == min_supplycost


def _process_partition_final(df_part: cudf.DataFrame) -> cudf.DataFrame:
    out_columns = [
        "s_acctbal",
        "s_name",
        "n_name",
        "p_partkey",
        "p_mfgr",
        "s_address",
        "s_phone",
        "s_comment",
    ]

    if df_part.shape[0] == 0:
        return df_part.iloc[:0][out_columns]

    df_work = df_part.reset_index(drop=True)

    keep_t = _query_core_final(
        torch.as_tensor(df_work["ps_supplycost"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_work["min_supplycost"].to_cupy(), dtype=torch.float64),
    )

    if not bool(torch.any(keep_t).item()):
        return df_work.iloc[:0][out_columns]

    keep = cudf.Series(keep_t)
    return df_work[keep][out_columns].reset_index(drop=True)


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    p_size: int = 15,
    type_suffix: str = "BRASS",
    region_name: str = "EUROPE",
    limit: int = 100,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            s_acctbal,
            s_name,
            n_name,
            p_partkey,
            p_mfgr,
            s_address,
            s_phone,
            s_comment
        FROM
            part,
            supplier,
            partsupp,
            nation,
            region
        WHERE
            p_partkey = ps_partkey
            AND s_suppkey = ps_suppkey
            AND p_size = 15
            AND p_type LIKE '%BRASS'
            AND s_nationkey = n_nationkey
            AND n_regionkey = r_regionkey
            AND r_name = 'EUROPE'
            AND ps_supplycost = (
                SELECT min(ps_supplycost)
                FROM partsupp, supplier, nation, region
                WHERE
                    p_partkey = ps_partkey
                    AND s_suppkey = ps_suppkey
                    AND s_nationkey = n_nationkey
                    AND n_regionkey = r_regionkey
                    AND r_name = 'EUROPE'
            )
        ORDER BY
            s_acctbal DESC,
            n_name,
            s_name,
            p_partkey
        LIMIT 100;

    Description:
        TPC-H Q2-style minimum-cost supplier query. The plan first filters parts to the
        requested size and type suffix, filters suppliers to the requested region through
        lazy dask-cuDF joins, computes partition-local minimum supply costs per part in
        Torch, globally reduces those partial minima with dask-cuDF, joins the minima back
        to candidate rows, applies the final equality predicate in Torch per partition,
        and returns the globally ordered top-N result.

    Params:
        p_size (int): Required part size literal.
        type_suffix (str): Suffix implementing p_type LIKE '%BRASS'.
        region_name (str): Region name literal.
        limit (int): Number of ordered rows to return.
    """
    df_part = tables["part"]
    df_supplier = tables["supplier"]
    df_partsupp = tables["partsupp"]
    df_nation = tables["nation"]
    df_region = tables["region"]

    df_part_filtered = df_part[
        (df_part["p_size"] == p_size) & (df_part["p_type"].str.endswith(type_suffix))
    ][["p_partkey", "p_mfgr"]]

    df_region_filtered = df_region[df_region["r_name"] == region_name][
        ["r_regionkey"]
    ]

    df_europe_nation = df_nation.merge(
        df_region_filtered,
        left_on="n_regionkey",
        right_on="r_regionkey",
    )[["n_nationkey", "n_name"]]

    df_europe_supplier = df_supplier.merge(
        df_europe_nation,
        left_on="s_nationkey",
        right_on="n_nationkey",
    )[
        [
            "s_suppkey",
            "s_acctbal",
            "s_name",
            "s_address",
            "s_phone",
            "s_comment",
            "n_name",
        ]
    ]

    df_relevant_partsupp = df_partsupp[
        ["ps_partkey", "ps_suppkey", "ps_supplycost"]
    ].merge(
        df_part_filtered,
        left_on="ps_partkey",
        right_on="p_partkey",
    )

    df_candidates = df_relevant_partsupp.merge(
        df_europe_supplier,
        left_on="ps_suppkey",
        right_on="s_suppkey",
    )[
        [
            "ps_partkey",
            "ps_suppkey",
            "ps_supplycost",
            "p_partkey",
            "p_mfgr",
            "s_acctbal",
            "s_name",
            "s_address",
            "s_phone",
            "s_comment",
            "n_name",
        ]
    ]

    meta_min = cudf.DataFrame(
        {
            "ps_partkey": cudf.Series(dtype="int64"),
            "min_supplycost": cudf.Series(dtype="float64"),
        }
    )

    partial_mins = df_candidates[["ps_partkey", "ps_supplycost"]].map_partitions(
        _process_partition_min,
        meta=meta_min,
    )

    global_mins = (
        partial_mins.groupby("ps_partkey")["min_supplycost"]
        .min()
        .reset_index()
    )

    df_with_min = df_candidates.merge(global_mins, on="ps_partkey")

    meta_final = cudf.DataFrame(
        {
            "s_acctbal": cudf.Series(dtype="float64"),
            "s_name": cudf.Series(dtype="object"),
            "n_name": cudf.Series(dtype="object"),
            "p_partkey": cudf.Series(dtype="int64"),
            "p_mfgr": cudf.Series(dtype="object"),
            "s_address": cudf.Series(dtype="object"),
            "s_phone": cudf.Series(dtype="object"),
            "s_comment": cudf.Series(dtype="object"),
        }
    )

    final_rows = df_with_min.map_partitions(
        _process_partition_final,
        meta=meta_final,
    )

    ordered = final_rows.sort_values(
        by=["s_acctbal", "n_name", "s_name", "p_partkey"],
        ascending=[False, True, True, True],
    )

    result = ordered.head(n=limit, compute=True)
    return result.reset_index(drop=True)

