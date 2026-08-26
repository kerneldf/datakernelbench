import os
import tempfile
from typing import Any

import torch
import cudf
import dask_cudf
import pandas as pd
import cupy as cp
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <vector>
#include <cstdint>

#define BLOCK_SIZE 256

__global__ void lineitem_count_kernel(
    const int32_t* __restrict__ shipday,
    int32_t start_day,
    int32_t end_day,
    unsigned long long* __restrict__ counter,
    int64_t n
) {
    __shared__ int counts[BLOCK_SIZE];
    int tid = threadIdx.x;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + tid;

    int keep = 0;
    if (idx < n) {
        int32_t sd = shipday[idx];
        keep = (sd >= start_day) && (sd < end_day);
    }

    counts[tid] = keep;
    __syncthreads();

    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            counts[tid] += counts[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0 && counts[0] > 0) {
        atomicAdd(counter, (unsigned long long)counts[0]);
    }
}

__global__ void lineitem_compact_kernel(
    const int64_t* __restrict__ partkey,
    const int64_t* __restrict__ suppkey,
    const int32_t* __restrict__ shipday,
    const double* __restrict__ quantity,
    int32_t start_day,
    int32_t end_day,
    int64_t* __restrict__ part_out,
    int64_t* __restrict__ supp_out,
    double* __restrict__ qty_out,
    unsigned long long* __restrict__ counter,
    int64_t n
) {
    __shared__ int scan[BLOCK_SIZE];
    __shared__ unsigned long long block_base;

    int tid = threadIdx.x;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + tid;

    int keep = 0;
    if (idx < n) {
        int32_t sd = shipday[idx];
        keep = (sd >= start_day) && (sd < end_day);
    }

    scan[tid] = keep;
    __syncthreads();

    for (int offset = 1; offset < blockDim.x; offset <<= 1) {
        int v = 0;
        if (tid >= offset) {
            v = scan[tid - offset];
        }
        __syncthreads();
        scan[tid] += v;
        __syncthreads();
    }

    int block_total = scan[blockDim.x - 1];
    if (tid == 0) {
        if (block_total > 0) {
            block_base = atomicAdd(counter, (unsigned long long)block_total);
        } else {
            block_base = 0ULL;
        }
    }
    __syncthreads();

    if (keep) {
        unsigned long long out_idx = block_base + (unsigned long long)(scan[tid] - 1);
        part_out[out_idx] = partkey[idx];
        supp_out[out_idx] = suppkey[idx];
        qty_out[out_idx] = quantity[idx];
    }
}

__global__ void avail_count_kernel(
    const double* __restrict__ availqty,
    const double* __restrict__ qty_sum,
    double quantity_factor,
    unsigned long long* __restrict__ counter,
    int64_t n
) {
    __shared__ int counts[BLOCK_SIZE];
    int tid = threadIdx.x;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + tid;

    int keep = 0;
    if (idx < n) {
        keep = availqty[idx] > (quantity_factor * qty_sum[idx]);
    }

    counts[tid] = keep;
    __syncthreads();

    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            counts[tid] += counts[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0 && counts[0] > 0) {
        atomicAdd(counter, (unsigned long long)counts[0]);
    }
}

__global__ void avail_compact_kernel(
    const int64_t* __restrict__ suppkey,
    const double* __restrict__ availqty,
    const double* __restrict__ qty_sum,
    double quantity_factor,
    int64_t* __restrict__ supp_out,
    unsigned long long* __restrict__ counter,
    int64_t n
) {
    __shared__ int scan[BLOCK_SIZE];
    __shared__ unsigned long long block_base;

    int tid = threadIdx.x;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + tid;

    int keep = 0;
    if (idx < n) {
        keep = availqty[idx] > (quantity_factor * qty_sum[idx]);
    }

    scan[tid] = keep;
    __syncthreads();

    for (int offset = 1; offset < blockDim.x; offset <<= 1) {
        int v = 0;
        if (tid >= offset) {
            v = scan[tid - offset];
        }
        __syncthreads();
        scan[tid] += v;
        __syncthreads();
    }

    int block_total = scan[blockDim.x - 1];
    if (tid == 0) {
        if (block_total > 0) {
            block_base = atomicAdd(counter, (unsigned long long)block_total);
        } else {
            block_base = 0ULL;
        }
    }
    __syncthreads();

    if (keep) {
        unsigned long long out_idx = block_base + (unsigned long long)(scan[tid] - 1);
        supp_out[out_idx] = suppkey[idx];
    }
}

static unsigned long long copy_counter_to_host(torch::Tensor counter, cudaStream_t stream) {
    unsigned long long h_count = 0ULL;
    AT_CUDA_CHECK(cudaMemcpyAsync(
        &h_count,
        counter.data_ptr<int64_t>(),
        sizeof(unsigned long long),
        cudaMemcpyDeviceToHost,
        stream
    ));
    AT_CUDA_CHECK(cudaStreamSynchronize(stream));
    return h_count;
}

std::vector<torch::Tensor> lineitem_filter_project_launcher(
    torch::Tensor l_partkey,
    torch::Tensor l_suppkey,
    torch::Tensor l_shipday,
    torch::Tensor l_quantity,
    int32_t start_day,
    int32_t end_day
) {
    TORCH_CHECK(l_partkey.is_cuda(), "l_partkey must be CUDA");
    TORCH_CHECK(l_suppkey.is_cuda(), "l_suppkey must be CUDA");
    TORCH_CHECK(l_shipday.is_cuda(), "l_shipday must be CUDA");
    TORCH_CHECK(l_quantity.is_cuda(), "l_quantity must be CUDA");
    TORCH_CHECK(l_partkey.scalar_type() == torch::kInt64, "l_partkey must be int64");
    TORCH_CHECK(l_suppkey.scalar_type() == torch::kInt64, "l_suppkey must be int64");
    TORCH_CHECK(l_shipday.scalar_type() == torch::kInt32, "l_shipday must be int32");
    TORCH_CHECK(l_quantity.scalar_type() == torch::kFloat64, "l_quantity must be float64");

    c10::cuda::CUDAGuard device_guard(l_partkey.device());

    l_partkey = l_partkey.contiguous();
    l_suppkey = l_suppkey.contiguous();
    l_shipday = l_shipday.contiguous();
    l_quantity = l_quantity.contiguous();

    int64_t n = l_shipday.numel();
    TORCH_CHECK(l_partkey.numel() == n && l_suppkey.numel() == n && l_quantity.numel() == n,
                "lineitem tensors must have equal lengths");

    auto part_empty = torch::empty({0}, l_partkey.options().dtype(torch::kInt64));
    auto supp_empty = torch::empty({0}, l_suppkey.options().dtype(torch::kInt64));
    auto qty_empty = torch::empty({0}, l_quantity.options().dtype(torch::kFloat64));
    if (n == 0) {
        return {part_empty, supp_empty, qty_empty};
    }

    auto stream = at::cuda::getCurrentCUDAStream();
    int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);

    auto counter = torch::empty({1}, l_partkey.options().dtype(torch::kInt64));
    AT_CUDA_CHECK(cudaMemsetAsync(counter.data_ptr<int64_t>(), 0, sizeof(int64_t), stream.stream()));

    lineitem_count_kernel<<<blocks, BLOCK_SIZE, 0, stream.stream()>>>(
        l_shipday.data_ptr<int32_t>(),
        start_day,
        end_day,
        reinterpret_cast<unsigned long long*>(counter.data_ptr<int64_t>()),
        n
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    unsigned long long h_count = copy_counter_to_host(counter, stream.stream());
    if (h_count == 0ULL) {
        return {part_empty, supp_empty, qty_empty};
    }

    auto part_out = torch::empty({(int64_t)h_count}, l_partkey.options().dtype(torch::kInt64));
    auto supp_out = torch::empty({(int64_t)h_count}, l_suppkey.options().dtype(torch::kInt64));
    auto qty_out = torch::empty({(int64_t)h_count}, l_quantity.options().dtype(torch::kFloat64));

    AT_CUDA_CHECK(cudaMemsetAsync(counter.data_ptr<int64_t>(), 0, sizeof(int64_t), stream.stream()));

    lineitem_compact_kernel<<<blocks, BLOCK_SIZE, 0, stream.stream()>>>(
        l_partkey.data_ptr<int64_t>(),
        l_suppkey.data_ptr<int64_t>(),
        l_shipday.data_ptr<int32_t>(),
        l_quantity.data_ptr<double>(),
        start_day,
        end_day,
        part_out.data_ptr<int64_t>(),
        supp_out.data_ptr<int64_t>(),
        qty_out.data_ptr<double>(),
        reinterpret_cast<unsigned long long*>(counter.data_ptr<int64_t>()),
        n
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {part_out, supp_out, qty_out};
}

torch::Tensor avail_filter_launcher(
    torch::Tensor ps_suppkey,
    torch::Tensor ps_availqty,
    torch::Tensor qty_sum,
    double quantity_factor
) {
    TORCH_CHECK(ps_suppkey.is_cuda(), "ps_suppkey must be CUDA");
    TORCH_CHECK(ps_availqty.is_cuda(), "ps_availqty must be CUDA");
    TORCH_CHECK(qty_sum.is_cuda(), "qty_sum must be CUDA");
    TORCH_CHECK(ps_suppkey.scalar_type() == torch::kInt64, "ps_suppkey must be int64");
    TORCH_CHECK(ps_availqty.scalar_type() == torch::kFloat64, "ps_availqty must be float64");
    TORCH_CHECK(qty_sum.scalar_type() == torch::kFloat64, "qty_sum must be float64");

    c10::cuda::CUDAGuard device_guard(ps_suppkey.device());

    ps_suppkey = ps_suppkey.contiguous();
    ps_availqty = ps_availqty.contiguous();
    qty_sum = qty_sum.contiguous();

    int64_t n = ps_suppkey.numel();
    TORCH_CHECK(ps_availqty.numel() == n && qty_sum.numel() == n,
                "availability tensors must have equal lengths");

    auto empty = torch::empty({0}, ps_suppkey.options().dtype(torch::kInt64));
    if (n == 0) {
        return empty;
    }

    auto stream = at::cuda::getCurrentCUDAStream();
    int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);

    auto counter = torch::empty({1}, ps_suppkey.options().dtype(torch::kInt64));
    AT_CUDA_CHECK(cudaMemsetAsync(counter.data_ptr<int64_t>(), 0, sizeof(int64_t), stream.stream()));

    avail_count_kernel<<<blocks, BLOCK_SIZE, 0, stream.stream()>>>(
        ps_availqty.data_ptr<double>(),
        qty_sum.data_ptr<double>(),
        quantity_factor,
        reinterpret_cast<unsigned long long*>(counter.data_ptr<int64_t>()),
        n
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    unsigned long long h_count = copy_counter_to_host(counter, stream.stream());
    if (h_count == 0ULL) {
        return empty;
    }

    auto supp_out = torch::empty({(int64_t)h_count}, ps_suppkey.options().dtype(torch::kInt64));
    AT_CUDA_CHECK(cudaMemsetAsync(counter.data_ptr<int64_t>(), 0, sizeof(int64_t), stream.stream()));

    avail_compact_kernel<<<blocks, BLOCK_SIZE, 0, stream.stream()>>>(
        ps_suppkey.data_ptr<int64_t>(),
        ps_availqty.data_ptr<double>(),
        qty_sum.data_ptr<double>(),
        quantity_factor,
        supp_out.data_ptr<int64_t>(),
        reinterpret_cast<unsigned long long*>(counter.data_ptr<int64_t>()),
        n
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return supp_out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("lineitem_filter_project_launcher", &lineitem_filter_project_launcher,
          "Filter lineitem date window and project raw (partkey, suppkey, quantity) rows");
    m.def("avail_filter_launcher", &avail_filter_launcher,
          "Filter partsupp availability rows and project supplier keys");
}
'''


_EXT: Any = None


def _load_cuda() -> Any:
    """Compile the CUDA extension lazily on each worker.

    The device code performs the core GPU tensor work: fused predicate evaluation and
    compaction. Compilation state is cached only as a module handle, never query data.
    """
    tmpdir = tempfile.mkdtemp(prefix="q20_cuda_")
    cu_path = os.path.join(tmpdir, "_q20_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q20_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )


def _get_ext() -> Any:
    """Return the lazily compiled CUDA extension for this process."""
    global _EXT
    if _EXT is None:
        _EXT = _load_cuda()
    return _EXT


def _tensor_to_cudf_series(t: torch.Tensor) -> cudf.Series:
    arr = cp.from_dlpack(torch.utils.dlpack.to_dlpack(t.detach().contiguous()))
    return cudf.Series(arr)


def _query_core_lineitem_agg(
    l_partkey: torch.Tensor,
    l_suppkey: torch.Tensor,
    l_shipday: torch.Tensor,
    l_quantity: torch.Tensor,
    start_day: int,
    end_day: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """GPU tensor core for the lineitem stage.

    Runs inside each eager cudf partition after columns are converted to Torch CUDA
    tensors. Instead of materializing a Torch boolean mask and performing an expensive
    per-partition unique/scatter aggregation, a hand-written CUDA kernel fuses the
    date predicate with projection/compaction and returns raw qualifying quantities.
    The unchanged dask-cudf global groupby in ``run_query`` then sums these rows,
    which is semantically equivalent to summing per-partition partial aggregates.
    """
    partkey, suppkey, qty_sum = _get_ext().lineitem_filter_project_launcher(
        l_partkey,
        l_suppkey,
        l_shipday,
        l_quantity,
        int(start_day),
        int(end_day),
    )
    return partkey, suppkey, qty_sum


def _process_partition_lineitem_agg(
    df_part: cudf.DataFrame,
    start_day: int,
    end_day: int,
) -> cudf.DataFrame:
    ship_day = (df_part["l_shipdate"].astype("int64") // 86400).astype("int32")

    partkey, suppkey, qty_sum = _query_core_lineitem_agg(
        torch.as_tensor(df_part["l_partkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_part["l_suppkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(ship_day.to_cupy(), dtype=torch.int32),
        torch.as_tensor(df_part["l_quantity"].to_cupy(), dtype=torch.float64),
        start_day,
        end_day,
    )

    return cudf.DataFrame(
        {
            "l_partkey": _tensor_to_cudf_series(partkey),
            "l_suppkey": _tensor_to_cudf_series(suppkey),
            "qty_sum": _tensor_to_cudf_series(qty_sum),
        }
    )


def _query_core_avail_filter(
    ps_suppkey: torch.Tensor,
    ps_availqty: torch.Tensor,
    qty_sum: torch.Tensor,
    quantity_factor: float,
) -> torch.Tensor:
    """GPU tensor core for the availability semi-join key stage.

    Runs on Torch CUDA tensors produced from a cudf partition. A CUDA kernel fuses
    the availability comparison with supplier-key compaction and intentionally
    returns possibly duplicated supplier keys; the unchanged dask-cudf
    ``drop_duplicates`` that follows in ``run_query`` provides the same SQL IN
    semantics while avoiding Torch ``unique`` temporaries in the hot path.
    """
    return _get_ext().avail_filter_launcher(
        ps_suppkey,
        ps_availqty,
        qty_sum,
        float(quantity_factor),
    )


def _process_partition_avail_filter(
    df_part: cudf.DataFrame,
    quantity_factor: float,
) -> cudf.DataFrame:
    suppkeys = _query_core_avail_filter(
        torch.as_tensor(df_part["ps_suppkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_part["ps_availqty"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["qty_sum"].to_cupy(), dtype=torch.float64),
        quantity_factor,
    )

    return cudf.DataFrame({"s_suppkey": _tensor_to_cudf_series(suppkeys)})


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    part_name_prefix: str = "forest",
    start_date: str = "1994-01-01",
    end_date: str = "1995-01-01",
    quantity_factor: float = 0.5,
    nation_name: str = "CANADA",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            s_name,
            s_address
        FROM
            supplier,
            nation
        WHERE
            s_suppkey IN (
                SELECT
                    ps_suppkey
                FROM
                    partsupp
                WHERE
                    ps_partkey IN (
                        SELECT
                            p_partkey
                        FROM
                            part
                        WHERE
                            p_name LIKE 'forest%')
                    AND ps_availqty > (
                        SELECT
                            0.5 * sum(l_quantity)
                        FROM
                            lineitem
                        WHERE
                            l_partkey = ps_partkey
                            AND l_suppkey = ps_suppkey
                            AND l_shipdate >= CAST('1994-01-01' AS date)
                            AND l_shipdate < CAST('1995-01-01' AS date)))
            AND s_nationkey = n_nationkey
            AND n_name = 'CANADA'
        ORDER BY
            s_name;

    Description:
        Implements the supplier selection query using lazy dask-cudf joins and Torch
        partition kernels. Lineitem rows are aggregated per (partkey, suppkey) in Torch
        for the requested shipdate window, then dask-cudf performs the global reduction.
        Parts are filtered by the forest-name prefix, joined to partsupp and quantity
        totals, and a second Torch kernel applies the availability threshold. The
        qualifying supplier keys are semi-joined with Canadian suppliers and sorted.

    Params:
        part_name_prefix (str): Prefix for p_name LIKE '<prefix>%'.
        start_date (str): Inclusive lower l_shipdate bound.
        end_date (str): Exclusive upper l_shipdate bound.
        quantity_factor (float): Multiplier applied to SUM(l_quantity).
        nation_name (str): Nation name filter.
    """
    start_day = int(pd.to_datetime(start_date).timestamp() // 86400)
    end_day = int(pd.to_datetime(end_date).timestamp() // 86400)

    df_lineitem = tables["lineitem"][["l_partkey", "l_suppkey", "l_shipdate", "l_quantity"]]

    meta_lineitem = cudf.DataFrame(
        {
            "l_partkey": cudf.Series(dtype="int64"),
            "l_suppkey": cudf.Series(dtype="int64"),
            "qty_sum": cudf.Series(dtype="float64"),
        }
    )

    lineitem_partials = df_lineitem.map_partitions(
        _process_partition_lineitem_agg,
        start_day,
        end_day,
        meta=meta_lineitem,
    )

    lineitem_sums = (
        lineitem_partials.groupby(["l_partkey", "l_suppkey"])["qty_sum"]
        .sum()
        .reset_index()
    )

    df_part = tables["part"]
    forest_parts = df_part[df_part["p_name"].str.startswith(part_name_prefix)][["p_partkey"]]

    df_partsupp = tables["partsupp"][["ps_partkey", "ps_suppkey", "ps_availqty"]]

    candidate_partsupp = df_partsupp.merge(
        forest_parts,
        left_on="ps_partkey",
        right_on="p_partkey",
        how="inner",
    )[["ps_partkey", "ps_suppkey", "ps_availqty"]]

    joined_partsupp_qty = candidate_partsupp.merge(
        lineitem_sums,
        left_on=["ps_partkey", "ps_suppkey"],
        right_on=["l_partkey", "l_suppkey"],
        how="inner",
    )[["ps_suppkey", "ps_availqty", "qty_sum"]]

    meta_suppkeys = cudf.DataFrame({"s_suppkey": cudf.Series(dtype="int64")})

    qualifying_suppkeys = (
        joined_partsupp_qty.map_partitions(
            _process_partition_avail_filter,
            quantity_factor,
            meta=meta_suppkeys,
        )
        .drop_duplicates()
    )

    df_nation = tables["nation"]
    canada_nation = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]

    df_supplier = tables["supplier"][["s_suppkey", "s_name", "s_address", "s_nationkey"]]

    canada_suppliers = df_supplier.merge(
        canada_nation,
        left_on="s_nationkey",
        right_on="n_nationkey",
        how="inner",
    )[["s_suppkey", "s_name", "s_address"]]

    result = canada_suppliers.merge(
        qualifying_suppkeys,
        on="s_suppkey",
        how="inner",
    )[["s_name", "s_address"]]

    out = result.sort_values("s_name").compute()
    return out.reset_index(drop=True)
