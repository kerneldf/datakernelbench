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

#include <cstdint>
#include <vector>
#include <limits>

#define REDUCE_BLOCK_SIZE 1024
#define HASH_BLOCK_SIZE 256
#define EMPTY_KEY_I64 (-1LL)

__device__ __forceinline__ unsigned long long _hash_i64(long long x) {
    unsigned long long z = static_cast<unsigned long long>(x);
    z ^= z >> 33;
    z *= 0xff51afd7ed558ccdULL;
    z ^= z >> 33;
    z *= 0xc4ceb9fe1a85ec53ULL;
    z ^= z >> 33;
    return z;
}

__global__ void q17_avg_insert_kernel(
    const long long* __restrict__ key_in,
    const double* __restrict__ qty_in,
    long long* __restrict__ table_keys,
    double* __restrict__ table_sums,
    long long* __restrict__ table_counts,
    long long n,
    long long hash_size
) {
    long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }

    long long k = key_in[idx];
    double q = qty_in[idx];
    unsigned long long slot = _hash_i64(k) & static_cast<unsigned long long>(hash_size - 1);

    for (long long probe = 0; probe < hash_size; ++probe) {
        long long pos = static_cast<long long>((slot + static_cast<unsigned long long>(probe)) & static_cast<unsigned long long>(hash_size - 1));
        unsigned long long* addr = reinterpret_cast<unsigned long long*>(&table_keys[pos]);
        unsigned long long old = atomicCAS(
            addr,
            static_cast<unsigned long long>(EMPTY_KEY_I64),
            static_cast<unsigned long long>(k)
        );

        if (static_cast<long long>(old) == EMPTY_KEY_I64 || static_cast<long long>(old) == k) {
            atomicAdd(&table_sums[pos], q);
            atomicAdd(reinterpret_cast<unsigned long long*>(&table_counts[pos]), 1ULL);
            return;
        }
    }
}

__global__ void q17_count_occupied_kernel(
    const long long* __restrict__ table_keys,
    long long* __restrict__ out_count,
    long long hash_size
) {
    long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < hash_size && table_keys[idx] != EMPTY_KEY_I64) {
        atomicAdd(reinterpret_cast<unsigned long long*>(out_count), 1ULL);
    }
}

__global__ void q17_compact_kernel(
    const long long* __restrict__ table_keys,
    const double* __restrict__ table_sums,
    const long long* __restrict__ table_counts,
    long long* __restrict__ out_keys,
    double* __restrict__ out_sums,
    long long* __restrict__ out_counts,
    long long* __restrict__ write_pos,
    long long hash_size
) {
    long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < hash_size) {
        long long k = table_keys[idx];
        if (k != EMPTY_KEY_I64) {
            unsigned long long pos_u = atomicAdd(reinterpret_cast<unsigned long long*>(write_pos), 1ULL);
            long long pos = static_cast<long long>(pos_u);
            out_keys[pos] = k;
            out_sums[pos] = table_sums[idx];
            out_counts[pos] = table_counts[idx];
        }
    }
}

__global__ void q17_main_sum_kernel(
    const double* __restrict__ qty,
    const double* __restrict__ price,
    const double* __restrict__ threshold,
    double* __restrict__ out,
    long long n
) {
    __shared__ double block_sum[REDUCE_BLOCK_SIZE];

    long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    double local = 0.0;

    if (idx < n) {
        double q = qty[idx];
        double th = threshold[idx];
        if (q < th) {
            local = price[idx];
        }
    }

    block_sum[threadIdx.x] = local;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            block_sum[threadIdx.x] += block_sum[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(out, block_sum[0]);
    }
}

static long long _next_power_of_two(long long x) {
    long long p = 1;
    while (p < x) {
        p <<= 1;
    }
    return p;
}

std::vector<torch::Tensor> q17_avg_launcher(torch::Tensor l_partkey, torch::Tensor l_quantity) {
    TORCH_CHECK(l_partkey.is_cuda(), "l_partkey must be a CUDA tensor");
    TORCH_CHECK(l_quantity.is_cuda(), "l_quantity must be a CUDA tensor");
    TORCH_CHECK(l_partkey.scalar_type() == torch::kInt64, "l_partkey must be int64");
    TORCH_CHECK(l_quantity.scalar_type() == torch::kFloat64, "l_quantity must be float64");
    TORCH_CHECK(l_partkey.numel() == l_quantity.numel(), "l_partkey and l_quantity length mismatch");

    l_partkey = l_partkey.contiguous();
    l_quantity = l_quantity.contiguous();

    const long long n = static_cast<long long>(l_partkey.numel());
    auto key_opts = l_partkey.options().dtype(torch::kInt64);
    auto val_opts = l_quantity.options().dtype(torch::kFloat64);

    if (n == 0) {
        return {
            torch::empty({0}, key_opts),
            torch::empty({0}, val_opts),
            torch::empty({0}, key_opts)
        };
    }

    long long desired = n * 2;
    if (desired < 1024) {
        desired = 1024;
    }
    const long long hash_size = _next_power_of_two(desired);

    auto table_keys = torch::full({hash_size}, EMPTY_KEY_I64, key_opts);
    auto table_sums = torch::zeros({hash_size}, val_opts);
    auto table_counts = torch::zeros({hash_size}, key_opts);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    int insert_blocks = static_cast<int>((n + HASH_BLOCK_SIZE - 1) / HASH_BLOCK_SIZE);
    q17_avg_insert_kernel<<<insert_blocks, HASH_BLOCK_SIZE, 0, stream>>>(
        reinterpret_cast<const long long*>(l_partkey.data_ptr<int64_t>()),
        l_quantity.data_ptr<double>(),
        reinterpret_cast<long long*>(table_keys.data_ptr<int64_t>()),
        table_sums.data_ptr<double>(),
        reinterpret_cast<long long*>(table_counts.data_ptr<int64_t>()),
        n,
        hash_size
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    auto occupied_count = torch::zeros({1}, key_opts);
    int scan_blocks = static_cast<int>((hash_size + HASH_BLOCK_SIZE - 1) / HASH_BLOCK_SIZE);
    q17_count_occupied_kernel<<<scan_blocks, HASH_BLOCK_SIZE, 0, stream>>>(
        reinterpret_cast<const long long*>(table_keys.data_ptr<int64_t>()),
        reinterpret_cast<long long*>(occupied_count.data_ptr<int64_t>()),
        hash_size
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    long long out_n = occupied_count.item<int64_t>();

    auto out_keys = torch::empty({out_n}, key_opts);
    auto out_sums = torch::empty({out_n}, val_opts);
    auto out_counts = torch::empty({out_n}, key_opts);
    auto write_pos = torch::zeros({1}, key_opts);

    if (out_n > 0) {
        q17_compact_kernel<<<scan_blocks, HASH_BLOCK_SIZE, 0, stream>>>(
            reinterpret_cast<const long long*>(table_keys.data_ptr<int64_t>()),
            table_sums.data_ptr<double>(),
            reinterpret_cast<const long long*>(table_counts.data_ptr<int64_t>()),
            reinterpret_cast<long long*>(out_keys.data_ptr<int64_t>()),
            out_sums.data_ptr<double>(),
            reinterpret_cast<long long*>(out_counts.data_ptr<int64_t>()),
            reinterpret_cast<long long*>(write_pos.data_ptr<int64_t>()),
            hash_size
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return {out_keys, out_sums, out_counts};
}

torch::Tensor q17_main_launcher(
    torch::Tensor l_quantity,
    torch::Tensor l_extendedprice,
    torch::Tensor qty_threshold
) {
    TORCH_CHECK(l_quantity.is_cuda(), "l_quantity must be a CUDA tensor");
    TORCH_CHECK(l_extendedprice.is_cuda(), "l_extendedprice must be a CUDA tensor");
    TORCH_CHECK(qty_threshold.is_cuda(), "qty_threshold must be a CUDA tensor");
    TORCH_CHECK(l_quantity.scalar_type() == torch::kFloat64, "l_quantity must be float64");
    TORCH_CHECK(l_extendedprice.scalar_type() == torch::kFloat64, "l_extendedprice must be float64");
    TORCH_CHECK(qty_threshold.scalar_type() == torch::kFloat64, "qty_threshold must be float64");
    TORCH_CHECK(l_quantity.numel() == l_extendedprice.numel(), "quantity/price length mismatch");
    TORCH_CHECK(l_quantity.numel() == qty_threshold.numel(), "quantity/threshold length mismatch");

    l_quantity = l_quantity.contiguous();
    l_extendedprice = l_extendedprice.contiguous();
    qty_threshold = qty_threshold.contiguous();

    auto out = torch::zeros({1}, l_extendedprice.options().dtype(torch::kFloat64));
    const long long n = static_cast<long long>(l_quantity.numel());

    if (n == 0) {
        return out;
    }

    int blocks = static_cast<int>((n + REDUCE_BLOCK_SIZE - 1) / REDUCE_BLOCK_SIZE);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    q17_main_sum_kernel<<<blocks, REDUCE_BLOCK_SIZE, 0, stream>>>(
        l_quantity.data_ptr<double>(),
        l_extendedprice.data_ptr<double>(),
        qty_threshold.data_ptr<double>(),
        out.data_ptr<double>(),
        n
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q17_avg_launcher", &q17_avg_launcher, "TPC-H Q17 partition-local quantity hash aggregation (CUDA)");
    m.def("q17_main_launcher", &q17_main_launcher, "TPC-H Q17 thresholded extended-price sum (CUDA)");
}
'''


_EXT: Any | None = None


def _load_cuda() -> Any:
    """Compile the handwritten CUDA extension from an in-module .cu string.

    This runs on the importing process/worker only when a partition first calls the
    tensor core path. The compiled kernels implement the GPU tensor hot path so the
    dask/cuDF orchestration in run_query stays unchanged.
    """
    tmpdir = tempfile.mkdtemp(prefix="q17_cuda_")
    cu_path = os.path.join(tmpdir, "_q17_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q17_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


def _get_ext() -> Any:
    """Return the lazily compiled CUDA extension without caching query results."""
    global _EXT
    if _EXT is None:
        _EXT = _load_cuda()
    return _EXT


def _query_core_avg(
    l_partkey: torch.Tensor,
    l_quantity: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """GPU tensor hot path for partition-local Q17 averages.

    Runs inside each dask-cuDF partition after columns have been converted to
    PyTorch CUDA tensors. A handwritten CUDA hash aggregation fuses key lookup,
    SUM(l_quantity), and COUNT(*) into one insert pass plus compacting kernels,
    avoiding the reference torch.unique + scatter temporary pipeline.
    """
    keys_t, qty_sums_t, row_counts_t = _get_ext().q17_avg_launcher(
        l_partkey,
        l_quantity,
    )
    return keys_t, qty_sums_t, row_counts_t


def _process_partition_avg(
    df_part: cudf.DataFrame,
) -> cudf.DataFrame:
    l_partkey_t = torch.as_tensor(df_part["l_partkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_part["l_quantity"].to_cupy(), dtype=torch.float64)

    keys_t, qty_sums_t, row_counts_t = _query_core_avg(l_partkey_t, l_quantity_t)

    return cudf.DataFrame(
        {
            "l_partkey": cudf.Series(keys_t),
            "qty_sum": cudf.Series(qty_sums_t),
            "row_count": cudf.Series(row_counts_t),
        }
    )


def _query_core_main(
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    qty_threshold: torch.Tensor,
) -> torch.Tensor:
    """GPU tensor hot path for the final Q17 filtered sum.

    Runs inside each dask-cuDF partition on CUDA tensors. A single CUDA kernel
    fuses threshold comparison and SUM(l_extendedprice), using block reductions
    and one global atomic add per block to reduce temporary masks and HBM traffic.
    """
    return _get_ext().q17_main_launcher(
        l_quantity,
        l_extendedprice,
        qty_threshold,
    )


def _process_partition_main(
    df_part: cudf.DataFrame,
) -> float:
    if df_part.shape[0] == 0:
        return 0.0

    result_t = _query_core_main(
        torch.as_tensor(df_part["l_quantity"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["qty_threshold"].to_cupy(), dtype=torch.float64),
    )
    return float(result_t.item())


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    brand: str = "Brand#23",
    container: str = "MED BOX",
    avg_factor: float = 0.2,
    yearly_divisor: float = 7.0,
) -> float:
    """
    SQL:
        SELECT
            sum(l_extendedprice) / 7.0 AS avg_yearly
        FROM
            lineitem,
            part
        WHERE
            p_partkey = l_partkey
            AND p_brand = 'Brand#23'
            AND p_container = 'MED BOX'
            AND l_quantity < (
                SELECT
                    0.2 * avg(l_quantity)
                FROM
                    lineitem
                WHERE
                    l_partkey = p_partkey
            );

    Description:
        Implements TPC-H Q17-style correlated average filtering. The filtered part table is
        joined lazily with lineitem to restrict to qualifying part keys. A first Torch
        map_partitions stage computes partition-local SUM(l_quantity) and COUNT(*) per
        l_partkey. Dask reduces those partials into a small per-part threshold table.
        A second lazy join attaches the threshold to qualifying lineitems, and a second
        Torch map_partitions stage computes the filtered extended-price sum. The final
        scalar is divided by 7.0.

    Params:
        brand (str): p_brand literal, default 'Brand#23'.
        container (str): p_container literal, default 'MED BOX'.
        avg_factor (float): correlated average multiplier, default 0.2.
        yearly_divisor (float): final divisor, default 7.0.
    """
    df_part = tables["part"]
    df_lineitem = tables["lineitem"]

    df_part_keys = df_part[
        (df_part["p_brand"] == brand) & (df_part["p_container"] == container)
    ][["p_partkey"]]
    df_part_keys = df_part_keys.rename(columns={"p_partkey": "l_partkey"})
    df_part_keys = df_part_keys.assign(
        l_partkey=df_part_keys["l_partkey"].astype("int64")
    )

    df_lineitem_pruned = df_lineitem[["l_partkey", "l_quantity", "l_extendedprice"]]
    df_lineitem_pruned = df_lineitem_pruned.assign(
        l_partkey=df_lineitem_pruned["l_partkey"].astype("int64")
    )

    df_joined = df_lineitem_pruned.merge(df_part_keys, on="l_partkey", how="inner")[
        ["l_partkey", "l_quantity", "l_extendedprice"]
    ]

    meta_avg = cudf.DataFrame(
        {
            "l_partkey": cudf.Series(dtype="int64"),
            "qty_sum": cudf.Series(dtype="float64"),
            "row_count": cudf.Series(dtype="int64"),
        }
    )

    partials_avg = df_joined[["l_partkey", "l_quantity"]].map_partitions(
        _process_partition_avg,
        meta=meta_avg,
    )

    avg_stats = (
        partials_avg.groupby("l_partkey")
        .agg({"qty_sum": "sum", "row_count": "sum"})
        .compute()
        .reset_index()
    )

    if avg_stats.shape[0] == 0:
        return 0.0

    avg_stats["qty_threshold"] = avg_factor * (
        avg_stats["qty_sum"] / avg_stats["row_count"].astype("float64")
    )

    df_threshold = dask_cudf.from_cudf(
        avg_stats[["l_partkey", "qty_threshold"]],
        npartitions=1,
    )

    df_main = df_joined.merge(df_threshold, on="l_partkey", how="inner")[
        ["l_quantity", "l_extendedprice", "qty_threshold"]
    ]

    partials_main = df_main.map_partitions(
        _process_partition_main,
        meta=float,
    )

    total_extendedprice = float(partials_main.sum().compute())
    return total_extendedprice / yearly_divisor

