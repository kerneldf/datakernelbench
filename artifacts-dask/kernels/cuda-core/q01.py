import gc
import os
import tempfile

import torch
import cudf
import dask_cudf
import pandas as pd
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <vector>
#include <cstdint>

#define BLOCK_SIZE 1024
#define WARP_SIZE 32
#define WARP_COUNT (BLOCK_SIZE / WARP_SIZE)

__inline__ __device__ double warp_reduce_sum_double(double v) {
    unsigned mask = 0xffffffffu;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(mask, v, offset);
    }
    return v;
}

__inline__ __device__ int warp_reduce_sum_int(int v) {
    unsigned mask = 0xffffffffu;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(mask, v, offset);
    }
    return v;
}

__global__ void q1_kernel(
    const int32_t* __restrict__ l_shipday,
    const bool* __restrict__ is_return_a,
    const bool* __restrict__ is_return_n,
    const bool* __restrict__ is_return_r,
    const bool* __restrict__ is_status_f,
    const bool* __restrict__ is_status_o,
    const double* __restrict__ l_quantity,
    const double* __restrict__ l_extendedprice,
    const double* __restrict__ l_discount,
    const double* __restrict__ l_tax,
    int32_t cutoff_day,
    double* __restrict__ out_sum_qty,
    double* __restrict__ out_sum_base_price,
    double* __restrict__ out_sum_disc_price,
    double* __restrict__ out_sum_charge,
    double* __restrict__ out_sum_disc,
    int64_t* __restrict__ out_count_order,
    int64_t n
) {
    __shared__ double sh_qty[WARP_COUNT];
    __shared__ double sh_base[WARP_COUNT];
    __shared__ double sh_disc_price[WARP_COUNT];
    __shared__ double sh_charge[WARP_COUNT];
    __shared__ double sh_disc[WARP_COUNT];
    __shared__ int sh_count[WARP_COUNT];

    int tid = threadIdx.x;
    int lane = tid & (WARP_SIZE - 1);
    int warp = tid >> 5;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * BLOCK_SIZE + tid;

    int bucket = -1;
    double qty = 0.0;
    double base = 0.0;
    double disc = 0.0;
    double disc_price = 0.0;
    double charge = 0.0;

    if (idx < n) {
        int32_t sd = l_shipday[idx];
        if (sd <= cutoff_day) {
            if (is_return_a[idx]) {
                if (is_status_f[idx]) {
                    bucket = 0;
                } else if (is_status_o[idx]) {
                    bucket = 1;
                }
            } else if (is_return_n[idx]) {
                if (is_status_f[idx]) {
                    bucket = 2;
                } else if (is_status_o[idx]) {
                    bucket = 3;
                }
            } else if (is_return_r[idx]) {
                if (is_status_f[idx]) {
                    bucket = 4;
                } else if (is_status_o[idx]) {
                    bucket = 5;
                }
            }

            if (bucket >= 0) {
                qty = l_quantity[idx];
                base = l_extendedprice[idx];
                disc = l_discount[idx];
                double tax = l_tax[idx];
                disc_price = base * (1.0 - disc);
                charge = disc_price * (1.0 + tax);
            }
        }
    }

    #pragma unroll
    for (int g = 0; g < 6; ++g) {
        bool mine = (bucket == g);
        double v_qty = mine ? qty : 0.0;
        double v_base = mine ? base : 0.0;
        double v_disc_price = mine ? disc_price : 0.0;
        double v_charge = mine ? charge : 0.0;
        double v_disc = mine ? disc : 0.0;
        int v_count = mine ? 1 : 0;

        v_qty = warp_reduce_sum_double(v_qty);
        v_base = warp_reduce_sum_double(v_base);
        v_disc_price = warp_reduce_sum_double(v_disc_price);
        v_charge = warp_reduce_sum_double(v_charge);
        v_disc = warp_reduce_sum_double(v_disc);
        v_count = warp_reduce_sum_int(v_count);

        if (lane == 0) {
            sh_qty[warp] = v_qty;
            sh_base[warp] = v_base;
            sh_disc_price[warp] = v_disc_price;
            sh_charge[warp] = v_charge;
            sh_disc[warp] = v_disc;
            sh_count[warp] = v_count;
        }
        __syncthreads();

        if (warp == 0) {
            double b_qty = (lane < WARP_COUNT) ? sh_qty[lane] : 0.0;
            double b_base = (lane < WARP_COUNT) ? sh_base[lane] : 0.0;
            double b_disc_price = (lane < WARP_COUNT) ? sh_disc_price[lane] : 0.0;
            double b_charge = (lane < WARP_COUNT) ? sh_charge[lane] : 0.0;
            double b_disc = (lane < WARP_COUNT) ? sh_disc[lane] : 0.0;
            int b_count = (lane < WARP_COUNT) ? sh_count[lane] : 0;

            b_qty = warp_reduce_sum_double(b_qty);
            b_base = warp_reduce_sum_double(b_base);
            b_disc_price = warp_reduce_sum_double(b_disc_price);
            b_charge = warp_reduce_sum_double(b_charge);
            b_disc = warp_reduce_sum_double(b_disc);
            b_count = warp_reduce_sum_int(b_count);

            if (lane == 0 && b_count > 0) {
                atomicAdd(out_sum_qty + g, b_qty);
                atomicAdd(out_sum_base_price + g, b_base);
                atomicAdd(out_sum_disc_price + g, b_disc_price);
                atomicAdd(out_sum_charge + g, b_charge);
                atomicAdd(out_sum_disc + g, b_disc);
                atomicAdd(reinterpret_cast<unsigned long long*>(out_count_order + g),
                          static_cast<unsigned long long>(b_count));
            }
        }
        __syncthreads();
    }
}

std::vector<torch::Tensor> q1_launcher(
    torch::Tensor l_shipday,
    torch::Tensor is_return_a,
    torch::Tensor is_return_n,
    torch::Tensor is_return_r,
    torch::Tensor is_status_f,
    torch::Tensor is_status_o,
    torch::Tensor l_quantity,
    torch::Tensor l_extendedprice,
    torch::Tensor l_discount,
    torch::Tensor l_tax,
    int64_t cutoff_day
) {
    TORCH_CHECK(l_shipday.is_cuda(), "l_shipday must be CUDA");
    TORCH_CHECK(is_return_a.is_cuda(), "is_return_a must be CUDA");
    TORCH_CHECK(is_return_n.is_cuda(), "is_return_n must be CUDA");
    TORCH_CHECK(is_return_r.is_cuda(), "is_return_r must be CUDA");
    TORCH_CHECK(is_status_f.is_cuda(), "is_status_f must be CUDA");
    TORCH_CHECK(is_status_o.is_cuda(), "is_status_o must be CUDA");
    TORCH_CHECK(l_quantity.is_cuda(), "l_quantity must be CUDA");
    TORCH_CHECK(l_extendedprice.is_cuda(), "l_extendedprice must be CUDA");
    TORCH_CHECK(l_discount.is_cuda(), "l_discount must be CUDA");
    TORCH_CHECK(l_tax.is_cuda(), "l_tax must be CUDA");

    TORCH_CHECK(l_shipday.scalar_type() == torch::kInt32, "l_shipday must be int32");
    TORCH_CHECK(is_return_a.scalar_type() == torch::kBool, "is_return_a must be bool");
    TORCH_CHECK(is_return_n.scalar_type() == torch::kBool, "is_return_n must be bool");
    TORCH_CHECK(is_return_r.scalar_type() == torch::kBool, "is_return_r must be bool");
    TORCH_CHECK(is_status_f.scalar_type() == torch::kBool, "is_status_f must be bool");
    TORCH_CHECK(is_status_o.scalar_type() == torch::kBool, "is_status_o must be bool");
    TORCH_CHECK(l_quantity.scalar_type() == torch::kFloat64, "l_quantity must be float64");
    TORCH_CHECK(l_extendedprice.scalar_type() == torch::kFloat64, "l_extendedprice must be float64");
    TORCH_CHECK(l_discount.scalar_type() == torch::kFloat64, "l_discount must be float64");
    TORCH_CHECK(l_tax.scalar_type() == torch::kFloat64, "l_tax must be float64");

    l_shipday = l_shipday.contiguous();
    is_return_a = is_return_a.contiguous();
    is_return_n = is_return_n.contiguous();
    is_return_r = is_return_r.contiguous();
    is_status_f = is_status_f.contiguous();
    is_status_o = is_status_o.contiguous();
    l_quantity = l_quantity.contiguous();
    l_extendedprice = l_extendedprice.contiguous();
    l_discount = l_discount.contiguous();
    l_tax = l_tax.contiguous();

    int64_t n = l_shipday.numel();
    TORCH_CHECK(is_return_a.numel() == n && is_return_n.numel() == n && is_return_r.numel() == n, "returnflag sizes mismatch");
    TORCH_CHECK(is_status_f.numel() == n && is_status_o.numel() == n, "linestatus sizes mismatch");
    TORCH_CHECK(l_quantity.numel() == n && l_extendedprice.numel() == n && l_discount.numel() == n && l_tax.numel() == n, "numeric sizes mismatch");

    auto dopt = l_quantity.options().dtype(torch::kFloat64);
    auto iopt = l_shipday.options().dtype(torch::kInt64);

    torch::Tensor sum_qty = torch::zeros({6}, dopt);
    torch::Tensor sum_base_price = torch::zeros({6}, dopt);
    torch::Tensor sum_disc_price = torch::zeros({6}, dopt);
    torch::Tensor sum_charge = torch::zeros({6}, dopt);
    torch::Tensor sum_disc = torch::zeros({6}, dopt);
    torch::Tensor count_order = torch::zeros({6}, iopt);

    if (n > 0) {
        int blocks = static_cast<int>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        q1_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
            l_shipday.data_ptr<int32_t>(),
            is_return_a.data_ptr<bool>(),
            is_return_n.data_ptr<bool>(),
            is_return_r.data_ptr<bool>(),
            is_status_f.data_ptr<bool>(),
            is_status_o.data_ptr<bool>(),
            l_quantity.data_ptr<double>(),
            l_extendedprice.data_ptr<double>(),
            l_discount.data_ptr<double>(),
            l_tax.data_ptr<double>(),
            static_cast<int32_t>(cutoff_day),
            sum_qty.data_ptr<double>(),
            sum_base_price.data_ptr<double>(),
            sum_disc_price.data_ptr<double>(),
            sum_charge.data_ptr<double>(),
            sum_disc.data_ptr<double>(),
            count_order.data_ptr<int64_t>(),
            n
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return {sum_qty, sum_base_price, sum_disc_price, sum_charge, sum_disc, count_order};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q1_launcher", &q1_launcher, "TPC-H Q1 fixed-bucket aggregation CUDA launcher");
}
'''


_EXT = None


def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q1_cuda_")
    cu_path = os.path.join(tmpdir, "_q1_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q1_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


def _get_ext():
    """Lazily compiles and returns the CUDA extension on each dask worker.

    The module-level state stores only the compiled kernel handle, never query
    results or input-derived data, so every run still scans and aggregates the
    current partition data.
    """
    global _EXT
    if _EXT is None:
        _EXT = _load_cuda()
    return _EXT


def _launch_q1_cuda(
    l_shipday: torch.Tensor,
    is_return_a: torch.Tensor,
    is_return_n: torch.Tensor,
    is_return_r: torch.Tensor,
    is_status_f: torch.Tensor,
    is_status_o: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_tax: torch.Tensor,
    cutoff_day: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Run the fused CUDA hot path for one tensor chunk.

    Inputs are already GPU tensors produced by the partition cuDF layer.  The
    CUDA kernel performs date filtering, six fixed returnflag/linestatus bucket
    selection, projections, and FP64 reductions in one coalesced scan, reducing
    within each block before issuing global atomics.
    """
    outs = _get_ext().q1_launcher(
        l_shipday,
        is_return_a,
        is_return_n,
        is_return_r,
        is_status_f,
        is_status_o,
        l_quantity,
        l_extendedprice,
        l_discount,
        l_tax,
        int(cutoff_day),
    )
    return (outs[0], outs[1], outs[2], outs[3], outs[4], outs[5])


def _query_core(
    l_shipday: torch.Tensor,
    is_return_a: torch.Tensor,
    is_return_n: torch.Tensor,
    is_return_r: torch.Tensor,
    is_status_f: torch.Tensor,
    is_status_o: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_tax: torch.Tensor,
    cutoff_day: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """GPU tensor core for TPC-H Q1 aggregation.

    This replaces the reference Torch mask/materialize/sum loop with one
    hand-written CUDA launch over 1D tensors.  The partition and dask layers stay
    unchanged; only the tensor hot path is fused to avoid six boolean-mask passes
    and filtered temporary tensors.
    """
    return _launch_q1_cuda(
        l_shipday,
        is_return_a,
        is_return_n,
        is_return_r,
        is_status_f,
        is_status_o,
        l_quantity,
        l_extendedprice,
        l_discount,
        l_tax,
        cutoff_day,
    )


def _process_partition(
    df_part: cudf.DataFrame,
    cutoff_day: int,
    chunk_rows: int,
) -> cudf.DataFrame:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    total_sum_qty: torch.Tensor | None = None
    total_sum_base_price: torch.Tensor | None = None
    total_sum_disc_price: torch.Tensor | None = None
    total_sum_charge: torch.Tensor | None = None
    total_sum_disc: torch.Tensor | None = None
    total_count_order: torch.Tensor | None = None

    n_rows = int(df_part.shape[0])

    with torch.no_grad():
        for start in range(0, n_rows, chunk_rows):
            stop = min(start + chunk_rows, n_rows)
            df_chunk = df_part.iloc[start:stop]

            l_shipday = (df_chunk["l_shipdate"].astype("int64") // 86400).astype("int32")

            (
                sum_qty_t,
                sum_base_price_t,
                sum_disc_price_t,
                sum_charge_t,
                sum_disc_t,
                count_order_t,
            ) = _query_core(
                torch.as_tensor(l_shipday.to_cupy(), dtype=torch.int32),
                torch.as_tensor(
                    (df_chunk["l_returnflag"] == "A").astype("int8").to_cupy(),
                    dtype=torch.bool,
                ),
                torch.as_tensor(
                    (df_chunk["l_returnflag"] == "N").astype("int8").to_cupy(),
                    dtype=torch.bool,
                ),
                torch.as_tensor(
                    (df_chunk["l_returnflag"] == "R").astype("int8").to_cupy(),
                    dtype=torch.bool,
                ),
                torch.as_tensor(
                    (df_chunk["l_linestatus"] == "F").astype("int8").to_cupy(),
                    dtype=torch.bool,
                ),
                torch.as_tensor(
                    (df_chunk["l_linestatus"] == "O").astype("int8").to_cupy(),
                    dtype=torch.bool,
                ),
                torch.as_tensor(df_chunk["l_quantity"].to_cupy(), dtype=torch.float64),
                torch.as_tensor(df_chunk["l_extendedprice"].to_cupy(), dtype=torch.float64),
                torch.as_tensor(df_chunk["l_discount"].to_cupy(), dtype=torch.float64),
                torch.as_tensor(df_chunk["l_tax"].to_cupy(), dtype=torch.float64),
                cutoff_day,
            )

            if total_sum_qty is None:
                total_sum_qty = sum_qty_t
                total_sum_base_price = sum_base_price_t
                total_sum_disc_price = sum_disc_price_t
                total_sum_charge = sum_charge_t
                total_sum_disc = sum_disc_t
                total_count_order = count_order_t
            else:
                total_sum_qty += sum_qty_t
                total_sum_base_price += sum_base_price_t
                total_sum_disc_price += sum_disc_price_t
                total_sum_charge += sum_charge_t
                total_sum_disc += sum_disc_t
                total_count_order += count_order_t

            del (
                df_chunk,
                l_shipday,
                sum_qty_t,
                sum_base_price_t,
                sum_disc_price_t,
                sum_charge_t,
                sum_disc_t,
                count_order_t,
            )

    if total_sum_qty is None:
        total_sum_qty = torch.zeros(6, dtype=torch.float64)
        total_sum_base_price = torch.zeros(6, dtype=torch.float64)
        total_sum_disc_price = torch.zeros(6, dtype=torch.float64)
        total_sum_charge = torch.zeros(6, dtype=torch.float64)
        total_sum_disc = torch.zeros(6, dtype=torch.float64)
        total_count_order = torch.zeros(6, dtype=torch.int64)

    sum_qty_host = total_sum_qty.detach().cpu().numpy()
    sum_base_price_host = total_sum_base_price.detach().cpu().numpy()
    sum_disc_price_host = total_sum_disc_price.detach().cpu().numpy()
    sum_charge_host = total_sum_charge.detach().cpu().numpy()
    sum_disc_host = total_sum_disc.detach().cpu().numpy()
    count_order_host = total_count_order.detach().cpu().numpy()

    del (
        total_sum_qty,
        total_sum_base_price,
        total_sum_disc_price,
        total_sum_charge,
        total_sum_disc,
        total_count_order,
    )

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    return cudf.DataFrame(
        {
            "l_returnflag": cudf.Series(["A", "A", "N", "N", "R", "R"], dtype="object"),
            "l_linestatus": cudf.Series(["F", "O", "F", "O", "F", "O"], dtype="object"),
            "sum_qty_part": cudf.Series(sum_qty_host, dtype="float64"),
            "sum_base_price_part": cudf.Series(sum_base_price_host, dtype="float64"),
            "sum_disc_price_part": cudf.Series(sum_disc_price_host, dtype="float64"),
            "sum_charge_part": cudf.Series(sum_charge_host, dtype="float64"),
            "sum_disc_part": cudf.Series(sum_disc_host, dtype="float64"),
            "count_order_part": cudf.Series(count_order_host, dtype="int64"),
        }
    )


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    cutoff_date: str = "1998-09-02",
    chunk_rows: int = 1_048_576,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            l_returnflag,
            l_linestatus,
            sum(l_quantity) AS sum_qty,
            sum(l_extendedprice) AS sum_base_price,
            sum(l_extendedprice * (1 - l_discount)) AS sum_disc_price,
            sum(l_extendedprice * (1 - l_discount) * (1 + l_tax)) AS sum_charge,
            avg(l_quantity) AS avg_qty,
            avg(l_extendedprice) AS avg_price,
            avg(l_discount) AS avg_disc,
            count(*) AS count_order
        FROM lineitem
        WHERE l_shipdate <= CAST('1998-09-02' AS date)
        GROUP BY l_returnflag, l_linestatus
        ORDER BY l_returnflag, l_linestatus;

    Description:
        Memory-bounded Torch plan for TPC-H Q1. The dask layer only prunes required columns;
        the date predicate and six fixed returnflag/linestatus aggregate buckets are evaluated
        in Torch inside each partition. Each cuDF partition is processed in row chunks to avoid
        constructing full-partition Torch tensors or row-expanded intermediate aggregate columns.
        Each partition returns only six partial rows, which are materialized and reduced as a
        small cuDF result.

    Params:
        cutoff_date (str): inclusive upper bound for l_shipdate. Defaults to '1998-09-02'.
        chunk_rows (int): maximum rows converted to Torch at once per partition.
    """
    cutoff_day = int(pd.to_datetime(cutoff_date).value // 86_400_000_000_000)

    df_lineitem = tables["lineitem"][
        [
            "l_returnflag",
            "l_linestatus",
            "l_quantity",
            "l_extendedprice",
            "l_discount",
            "l_tax",
            "l_shipdate",
        ]
    ]

    meta = cudf.DataFrame(
        {
            "l_returnflag": cudf.Series([], dtype="object"),
            "l_linestatus": cudf.Series([], dtype="object"),
            "sum_qty_part": cudf.Series([], dtype="float64"),
            "sum_base_price_part": cudf.Series([], dtype="float64"),
            "sum_disc_price_part": cudf.Series([], dtype="float64"),
            "sum_charge_part": cudf.Series([], dtype="float64"),
            "sum_disc_part": cudf.Series([], dtype="float64"),
            "count_order_part": cudf.Series([], dtype="int64"),
        }
    )

    partials = df_lineitem.map_partitions(
        _process_partition,
        cutoff_day,
        chunk_rows,
        meta=meta,
    )

    partials_host = partials.compute()

    if partials_host.shape[0] == 0:
        return cudf.DataFrame(
            {
                "l_returnflag": cudf.Series([], dtype="object"),
                "l_linestatus": cudf.Series([], dtype="object"),
                "sum_qty": cudf.Series([], dtype="float64"),
                "sum_base_price": cudf.Series([], dtype="float64"),
                "sum_disc_price": cudf.Series([], dtype="float64"),
                "sum_charge": cudf.Series([], dtype="float64"),
                "avg_qty": cudf.Series([], dtype="float64"),
                "avg_price": cudf.Series([], dtype="float64"),
                "avg_disc": cudf.Series([], dtype="float64"),
                "count_order": cudf.Series([], dtype="int64"),
            }
        )

    totals = (
        partials_host.groupby(["l_returnflag", "l_linestatus"], sort=False)
        [
            [
                "sum_qty_part",
                "sum_base_price_part",
                "sum_disc_price_part",
                "sum_charge_part",
                "sum_disc_part",
                "count_order_part",
            ]
        ]
        .sum()
        .reset_index()
    )

    totals = totals[totals["count_order_part"] > 0].reset_index(drop=True)

    out = cudf.DataFrame()
    out["l_returnflag"] = totals["l_returnflag"]
    out["l_linestatus"] = totals["l_linestatus"]
    out["sum_qty"] = totals["sum_qty_part"]
    out["sum_base_price"] = totals["sum_base_price_part"]
    out["sum_disc_price"] = totals["sum_disc_price_part"]
    out["sum_charge"] = totals["sum_charge_part"]
    out["avg_qty"] = totals["sum_qty_part"] / totals["count_order_part"]
    out["avg_price"] = totals["sum_base_price_part"] / totals["count_order_part"]
    out["avg_disc"] = totals["sum_disc_part"] / totals["count_order_part"]
    out["count_order"] = totals["count_order_part"].astype("int64")

    return out.sort_values(["l_returnflag", "l_linestatus"]).reset_index(drop=True)
