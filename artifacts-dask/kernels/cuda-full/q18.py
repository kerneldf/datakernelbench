import os
import tempfile
from typing import Any

import cudf
import dask_cudf
import torch
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <climits>
#include <vector>

#define BLOCK_SIZE 1024

__global__ void max_reduce_i64_kernel(
    const int64_t* __restrict__ in_ptr,
    int64_t* __restrict__ out_ptr,
    int64_t n
) {
    __shared__ int64_t smem[BLOCK_SIZE];

    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t v = (idx < n) ? in_ptr[idx] : LLONG_MIN;
    smem[threadIdx.x] = v;
    __syncthreads();

    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            int64_t other = smem[threadIdx.x + s];
            if (other > smem[threadIdx.x]) {
                smem[threadIdx.x] = other;
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        out_ptr[blockIdx.x] = smem[0];
    }
}

__global__ void scatter_sum_by_dense_key_kernel(
    const int64_t* __restrict__ key_ptr,
    const double* __restrict__ qty_ptr,
    double* __restrict__ sums_ptr,
    int64_t n,
    int64_t max_key
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        int64_t k = key_ptr[idx];
        if (k >= 0 && k <= max_key) {
            atomicAdd(sums_ptr + k, qty_ptr[idx]);
        }
    }
}

__global__ void count_emit_kernel(
    const double* __restrict__ sums_ptr,
    int64_t* __restrict__ count_ptr,
    int64_t n_sums,
    double emit_threshold
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_sums) {
        double v = sums_ptr[idx];
        if (v > emit_threshold) {
            atomicAdd(reinterpret_cast<unsigned long long int*>(count_ptr), 1ULL);
        }
    }
}

__global__ void fill_emit_kernel(
    const double* __restrict__ sums_ptr,
    int64_t* __restrict__ out_key_ptr,
    double* __restrict__ out_sum_ptr,
    int64_t* __restrict__ count_ptr,
    int64_t n_sums,
    double emit_threshold
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_sums) {
        double v = sums_ptr[idx];
        if (v > emit_threshold) {
            unsigned long long int pos =
                atomicAdd(reinterpret_cast<unsigned long long int*>(count_ptr), 1ULL);
            out_key_ptr[static_cast<int64_t>(pos)] = idx;
            out_sum_ptr[static_cast<int64_t>(pos)] = v;
        }
    }
}

static inline int grid_for(int64_t n) {
    if (n <= 0) {
        return 1;
    }
    int64_t blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    TORCH_CHECK(blocks <= static_cast<int64_t>(INT_MAX), "grid too large");
    return static_cast<int>(blocks);
}

static inline void check_cuda_launch() {
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, cudaGetErrorString(err));
}

std::vector<torch::Tensor> q18_dense_agg_launcher(
    torch::Tensor orderkey,
    torch::Tensor quantity,
    double emit_threshold
) {
    TORCH_CHECK(orderkey.is_cuda(), "orderkey must be a CUDA tensor");
    TORCH_CHECK(quantity.is_cuda(), "quantity must be a CUDA tensor");
    TORCH_CHECK(orderkey.scalar_type() == torch::kInt64, "orderkey must be int64");
    TORCH_CHECK(quantity.scalar_type() == torch::kFloat64, "quantity must be float64");
    TORCH_CHECK(orderkey.numel() == quantity.numel(), "orderkey/quantity length mismatch");

    orderkey = orderkey.contiguous();
    quantity = quantity.contiguous();

    int64_t n = orderkey.numel();
    auto key_opts = orderkey.options();
    auto qty_opts = quantity.options();

    if (n == 0) {
        return {
            torch::empty({0}, key_opts),
            torch::empty({0}, qty_opts)
        };
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    int blocks = grid_for(n);
    torch::Tensor cur = torch::empty({blocks}, key_opts);

    max_reduce_i64_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
        orderkey.data_ptr<int64_t>(),
        cur.data_ptr<int64_t>(),
        n
    );
    check_cuda_launch();

    while (cur.numel() > 1) {
        int64_t m = cur.numel();
        int b = grid_for(m);
        torch::Tensor nxt = torch::empty({b}, key_opts);
        max_reduce_i64_kernel<<<b, BLOCK_SIZE, 0, stream>>>(
            cur.data_ptr<int64_t>(),
            nxt.data_ptr<int64_t>(),
            m
        );
        check_cuda_launch();
        cur = nxt;
    }

    int64_t max_key = cur.cpu().item<int64_t>();
    if (max_key < 0) {
        return {
            torch::empty({0}, key_opts),
            torch::empty({0}, qty_opts)
        };
    }

    int64_t n_sums = max_key + 1;
    torch::Tensor sums = torch::zeros({n_sums}, qty_opts);

    scatter_sum_by_dense_key_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
        orderkey.data_ptr<int64_t>(),
        quantity.data_ptr<double>(),
        sums.data_ptr<double>(),
        n,
        max_key
    );
    check_cuda_launch();

    int scan_blocks = grid_for(n_sums);
    torch::Tensor count = torch::zeros({1}, key_opts);

    count_emit_kernel<<<scan_blocks, BLOCK_SIZE, 0, stream>>>(
        sums.data_ptr<double>(),
        count.data_ptr<int64_t>(),
        n_sums,
        emit_threshold
    );
    check_cuda_launch();

    int64_t out_n = count.cpu().item<int64_t>();
    torch::Tensor out_keys = torch::empty({out_n}, key_opts);
    torch::Tensor out_sums = torch::empty({out_n}, qty_opts);

    if (out_n > 0) {
        count.zero_();
        fill_emit_kernel<<<scan_blocks, BLOCK_SIZE, 0, stream>>>(
            sums.data_ptr<double>(),
            out_keys.data_ptr<int64_t>(),
            out_sums.data_ptr<double>(),
            count.data_ptr<int64_t>(),
            n_sums,
            emit_threshold
        );
        check_cuda_launch();
    }

    return {out_keys, out_sums};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "q18_dense_agg_launcher",
        &q18_dense_agg_launcher,
        "TPC-H Q18 dense orderkey quantity aggregation and threshold compaction (CUDA)"
    );
}
'''


_EXT: Any = None


def _load_cuda() -> Any:
    """Compile the CUDA extension lazily on each worker process that needs it."""
    tmpdir = tempfile.mkdtemp(prefix="q18_cuda_")
    cu_path = os.path.join(tmpdir, "_q18_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)

    return load(
        name="q18_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


def _get_ext() -> Any:
    """Return the lazily compiled CUDA extension; only compiled kernels are cached."""
    global _EXT
    if _EXT is None:
        _EXT = _load_cuda()
    return _EXT


def _query_core_agg(
    l_orderkey: torch.Tensor,
    l_quantity: torch.Tensor,
    emit_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    GPU tensor core for lineitem aggregation.

    Runs a hand-written CUDA dense-key aggregation: first reduces the maximum
    order key, then scatters l_quantity into a dense double sum array with
    atomicAdd, and finally compacts keys whose local sum is above emit_threshold.
    On the benchmark layout this replaces the reference torch.unique + inverse
    scatter path, avoiding a large sort-like unique operation and emitting only
    qualifying orders for the single-partition case.
    """
    outs = _get_ext().q18_dense_agg_launcher(
        l_orderkey.contiguous(),
        l_quantity.contiguous(),
        float(emit_threshold),
    )
    return outs[0], outs[1]


def _process_partition_agg(
    df_part: cudf.DataFrame,
    emit_threshold: float,
) -> cudf.DataFrame:
    """
    Partition cuDF wrapper for the CUDA aggregation.

    Dask calls this on each lineitem partition. The wrapper converts only the two
    needed cuDF columns to GPU tensors, launches the CUDA dense aggregation, and
    returns a compact cuDF frame of order keys and quantity sums. For a single
    lineitem partition emit_threshold is the SQL HAVING threshold, so the CUDA
    compaction removes non-qualifying orders before joins. For multiple partitions
    run_query passes zero and performs the global dask-cuDF reduction afterward.
    """
    l_orderkey = torch.as_tensor(df_part["l_orderkey"].to_cupy(), dtype=torch.int64)
    l_quantity = torch.as_tensor(df_part["l_quantity"].to_cupy(), dtype=torch.float64)

    keys, sums = _query_core_agg(l_orderkey, l_quantity, emit_threshold)

    return cudf.DataFrame(
        {
            "l_orderkey": cudf.Series(keys),
            "quantity_sum": cudf.Series(sums),
        }
    )


def _query_core_top(
    o_totalprice: torch.Tensor,
    o_orderday: torch.Tensor,
    top_n: int,
) -> torch.Tensor:
    """
    GPU tensor top-k candidate selector.

    This small post-join stage runs on GPU tensors inside a dask partition. It
    keeps only local ORDER BY candidates so the final host-visible cuDF sort sees
    at most top_n rows per partition.
    """
    n = int(o_totalprice.shape[0])
    if top_n <= 0 or n == 0:
        return torch.empty((0,), dtype=torch.int64, device=o_totalprice.device)

    if n <= top_n:
        return torch.arange(n, dtype=torch.int64, device=o_totalprice.device)

    idx_by_date = torch.argsort(o_orderday, descending=False, stable=True)
    idx = idx_by_date[
        torch.argsort(o_totalprice[idx_by_date], descending=True, stable=True)
    ]
    return idx[:top_n]


def _process_partition_top_orders(
    df_part: cudf.DataFrame,
    top_n: int,
) -> cudf.DataFrame:
    """
    Partition-local ORDER BY/LIMIT pruning.

    Runs after qualifying orders have been joined with orders but before the
    customer string join. It converts o_orderdate to int32 epoch days for tensor
    comparison, selects local top candidates on GPU, and returns those cuDF rows.
    """
    if df_part.shape[0] == 0 or top_n <= 0:
        return df_part.head(0)

    df_work = df_part.reset_index(drop=True)
    o_orderday = (df_work["o_orderdate"].astype("int64") // 86400).astype("int32")

    idx = _query_core_top(
        torch.as_tensor(df_work["o_totalprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(o_orderday.to_cupy(), dtype=torch.int32),
        top_n,
    )

    return df_work.take(cudf.Series(idx))


def _empty_result_frame() -> cudf.DataFrame:
    """Create an empty result frame with the SQL output columns and dtypes."""
    return cudf.DataFrame(
        {
            "c_name": cudf.Series([], dtype="str"),
            "c_custkey": cudf.Series([], dtype="int64"),
            "o_orderkey": cudf.Series([], dtype="int64"),
            "o_orderdate": cudf.Series([], dtype="datetime64[s]"),
            "o_totalprice": cudf.Series([], dtype="float64"),
            "sum(l_quantity)": cudf.Series([], dtype="float64"),
        }
    )


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    quantity_threshold: float = 300.0,
    output_limit: int = 100,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            c_name,
            c_custkey,
            o_orderkey,
            o_orderdate,
            o_totalprice,
            sum(l_quantity)
        FROM
            customer,
            orders,
            lineitem
        WHERE
            o_orderkey IN (
                SELECT
                    l_orderkey
                FROM
                    lineitem
                GROUP BY
                    l_orderkey
                HAVING
                    sum(l_quantity) > 300)
            AND c_custkey = o_custkey
            AND o_orderkey = l_orderkey
        GROUP BY
            c_name,
            c_custkey,
            o_orderkey,
            o_orderdate,
            o_totalprice
        ORDER BY
            o_totalprice DESC,
            o_orderdate
        LIMIT 100;

    Description:
        Dask-cuDF orchestrates table pruning, joins, partition mapping, and final
        materialization. The lineitem hot path runs inside _process_partition_agg:
        cuDF columns are converted to GPU tensors and a hand-written CUDA kernel
        performs dense l_orderkey aggregation plus compaction. On the benchmark's
        single-partition layout this emits only orders whose SUM(l_quantity)
        already satisfies the HAVING threshold, removing the reference
        torch.unique/scatter temporary and greatly shrinking the rows entering
        joins. If lineitem has multiple partitions, the same CUDA stage emits all
        positive local order sums and dask-cuDF performs the required global
        groupby before the HAVING filter. The pipeline then joins qualifying
        orders to orders, applies local GPU top-k pruning, globally sorts the
        small candidate set, and only then scans/joins customer to fetch c_name
        for the final top rows.

    Params:
        quantity_threshold (float): HAVING SUM(l_quantity) threshold; SQL literal 300.
        output_limit (int): final LIMIT count; SQL literal 100.
    """
    if output_limit <= 0:
        return _empty_result_frame()

    df_lineitem = tables["lineitem"][["l_orderkey", "l_quantity"]]
    single_lineitem_partition = int(getattr(df_lineitem, "npartitions", 0)) == 1

    meta_agg = cudf.DataFrame(
        {
            "l_orderkey": cudf.Series([], dtype="int64"),
            "quantity_sum": cudf.Series([], dtype="float64"),
        }
    )

    emit_threshold = float(quantity_threshold) if single_lineitem_partition else 0.0
    partials = df_lineitem.map_partitions(
        _process_partition_agg,
        emit_threshold,
        meta=meta_agg,
    )

    if single_lineitem_partition:
        df_qual_orders = partials.rename(
            columns={
                "l_orderkey": "o_orderkey",
                "quantity_sum": "sum(l_quantity)",
            }
        )
    else:
        df_order_qty = (
            partials.groupby("l_orderkey")["quantity_sum"]
            .sum()
            .reset_index()
        )
        df_qual_orders = df_order_qty[df_order_qty["quantity_sum"] > quantity_threshold]
        df_qual_orders = df_qual_orders.rename(
            columns={
                "l_orderkey": "o_orderkey",
                "quantity_sum": "sum(l_quantity)",
            }
        )

    df_orders = tables["orders"][
        ["o_orderkey", "o_custkey", "o_orderdate", "o_totalprice"]
    ]

    df_order_joined = df_qual_orders.merge(df_orders, on="o_orderkey", how="inner")
    df_order_rows = df_order_joined[
        [
            "o_custkey",
            "o_orderkey",
            "o_orderdate",
            "o_totalprice",
            "sum(l_quantity)",
        ]
    ]

    local_tops = df_order_rows.map_partitions(
        _process_partition_top_orders,
        output_limit,
        meta=df_order_rows._meta,
    )

    candidates = local_tops.compute()
    if candidates.shape[0] == 0:
        return _empty_result_frame()

    top_orders = (
        candidates.sort_values(
            ["o_totalprice", "o_orderdate"],
            ascending=[False, True],
        )
        .head(output_limit)
        .reset_index(drop=True)
    )

    if top_orders.shape[0] == 0:
        return _empty_result_frame()

    top_orders["__pos"] = cudf.Series(range(top_orders.shape[0]), dtype="int32")

    top_orders_ddf = dask_cudf.from_cudf(top_orders, npartitions=1)
    df_customer = tables["customer"][["c_custkey", "c_name"]]

    final_joined = top_orders_ddf.merge(
        df_customer,
        left_on="o_custkey",
        right_on="c_custkey",
        how="inner",
    )

    out = final_joined.compute()
    if out.shape[0] == 0:
        return _empty_result_frame()

    out = out.sort_values("__pos").reset_index(drop=True)
    out = out[
        [
            "c_name",
            "c_custkey",
            "o_orderkey",
            "o_orderdate",
            "o_totalprice",
            "sum(l_quantity)",
        ]
    ]

    return out.reset_index(drop=True)
