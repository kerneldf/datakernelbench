import os
import tempfile
from typing import Any

import cudf
import dask_cudf
import pandas as pd
import torch
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <cstdint>
#include <vector>

#define BLOCK_SIZE 256
#define WARPS_PER_BLOCK (BLOCK_SIZE / 32)
#define GROUPS 6

__inline__ __device__ double warp_reduce_sum_double(double v) {
    unsigned mask = 0xffffffffu;
    v += __shfl_down_sync(mask, v, 16);
    v += __shfl_down_sync(mask, v, 8);
    v += __shfl_down_sync(mask, v, 4);
    v += __shfl_down_sync(mask, v, 2);
    v += __shfl_down_sync(mask, v, 1);
    return v;
}

__inline__ __device__ unsigned long long warp_reduce_sum_ull(unsigned long long v) {
    unsigned mask = 0xffffffffu;
    v += __shfl_down_sync(mask, v, 16);
    v += __shfl_down_sync(mask, v, 8);
    v += __shfl_down_sync(mask, v, 4);
    v += __shfl_down_sync(mask, v, 2);
    v += __shfl_down_sync(mask, v, 1);
    return v;
}

__global__ void q1_kernel(
    const int32_t* __restrict__ shipday,
    const int8_t* __restrict__ is_return_a,
    const int8_t* __restrict__ is_return_n,
    const int8_t* __restrict__ is_status_f,
    const double* __restrict__ quantity,
    const double* __restrict__ extendedprice,
    const double* __restrict__ discount,
    const double* __restrict__ tax,
    int32_t cutoff_day,
    int64_t n,
    double* __restrict__ out_qty,
    double* __restrict__ out_base,
    double* __restrict__ out_disc_price,
    double* __restrict__ out_charge,
    double* __restrict__ out_disc,
    int64_t* __restrict__ out_count
) {
    __shared__ double s_qty[WARPS_PER_BLOCK * GROUPS];
    __shared__ double s_base[WARPS_PER_BLOCK * GROUPS];
    __shared__ double s_disc_price[WARPS_PER_BLOCK * GROUPS];
    __shared__ double s_charge[WARPS_PER_BLOCK * GROUPS];
    __shared__ double s_disc[WARPS_PER_BLOCK * GROUPS];
    __shared__ unsigned long long s_count[WARPS_PER_BLOCK * GROUPS];

    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * BLOCK_SIZE + tid;

    int bucket = -1;
    double q = 0.0;
    double p = 0.0;
    double d = 0.0;
    double disc_price = 0.0;
    double charge = 0.0;

    if (idx < n) {
        int32_t sd = shipday[idx];
        if (sd <= cutoff_day) {
            bool ret_a = (is_return_a[idx] != 0);
            bool ret_n = (is_return_n[idx] != 0);
            bool stat_f = (is_status_f[idx] != 0);

            int ret_base = ret_a ? 0 : (ret_n ? 2 : 4);
            bucket = ret_base + (stat_f ? 0 : 1);

            q = quantity[idx];
            p = extendedprice[idx];
            d = discount[idx];
            double one_minus_disc = 1.0 - d;
            disc_price = p * one_minus_disc;
            charge = disc_price * (1.0 + tax[idx]);
        }
    }

    #pragma unroll
    for (int g = 0; g < GROUPS; ++g) {
        double v_qty = (bucket == g) ? q : 0.0;
        double v_base = (bucket == g) ? p : 0.0;
        double v_disc_price = (bucket == g) ? disc_price : 0.0;
        double v_charge = (bucket == g) ? charge : 0.0;
        double v_disc = (bucket == g) ? d : 0.0;
        unsigned long long v_count = (bucket == g) ? 1ull : 0ull;

        v_qty = warp_reduce_sum_double(v_qty);
        v_base = warp_reduce_sum_double(v_base);
        v_disc_price = warp_reduce_sum_double(v_disc_price);
        v_charge = warp_reduce_sum_double(v_charge);
        v_disc = warp_reduce_sum_double(v_disc);
        v_count = warp_reduce_sum_ull(v_count);

        if (lane == 0) {
            int pos = warp * GROUPS + g;
            s_qty[pos] = v_qty;
            s_base[pos] = v_base;
            s_disc_price[pos] = v_disc_price;
            s_charge[pos] = v_charge;
            s_disc[pos] = v_disc;
            s_count[pos] = v_count;
        }
    }

    __syncthreads();

    if (tid < GROUPS) {
        int g = tid;
        double b_qty = 0.0;
        double b_base = 0.0;
        double b_disc_price = 0.0;
        double b_charge = 0.0;
        double b_disc = 0.0;
        unsigned long long b_count = 0ull;

        #pragma unroll
        for (int w = 0; w < WARPS_PER_BLOCK; ++w) {
            int pos = w * GROUPS + g;
            b_qty += s_qty[pos];
            b_base += s_base[pos];
            b_disc_price += s_disc_price[pos];
            b_charge += s_charge[pos];
            b_disc += s_disc[pos];
            b_count += s_count[pos];
        }

        if (b_count != 0ull) {
            atomicAdd(out_qty + g, b_qty);
            atomicAdd(out_base + g, b_base);
            atomicAdd(out_disc_price + g, b_disc_price);
            atomicAdd(out_charge + g, b_charge);
            atomicAdd(out_disc + g, b_disc);
            atomicAdd(reinterpret_cast<unsigned long long*>(out_count + g), b_count);
        }
    }
}

std::vector<torch::Tensor> q1_launcher(
    torch::Tensor shipday,
    torch::Tensor is_return_a,
    torch::Tensor is_return_n,
    torch::Tensor is_status_f,
    torch::Tensor quantity,
    torch::Tensor extendedprice,
    torch::Tensor discount,
    torch::Tensor tax,
    int32_t cutoff_day
) {
    TORCH_CHECK(shipday.is_cuda(), "shipday must be a CUDA tensor");
    TORCH_CHECK(is_return_a.is_cuda() && is_return_n.is_cuda() && is_status_f.is_cuda(), "mask tensors must be CUDA tensors");
    TORCH_CHECK(quantity.is_cuda() && extendedprice.is_cuda() && discount.is_cuda() && tax.is_cuda(), "numeric tensors must be CUDA tensors");

    TORCH_CHECK(shipday.scalar_type() == torch::kInt32, "shipday must be int32");
    TORCH_CHECK(is_return_a.scalar_type() == torch::kInt8, "is_return_a must be int8");
    TORCH_CHECK(is_return_n.scalar_type() == torch::kInt8, "is_return_n must be int8");
    TORCH_CHECK(is_status_f.scalar_type() == torch::kInt8, "is_status_f must be int8");
    TORCH_CHECK(quantity.scalar_type() == torch::kFloat64, "quantity must be float64");
    TORCH_CHECK(extendedprice.scalar_type() == torch::kFloat64, "extendedprice must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(tax.scalar_type() == torch::kFloat64, "tax must be float64");

    int64_t n = quantity.numel();
    TORCH_CHECK(shipday.numel() == n, "shipday length mismatch");
    TORCH_CHECK(is_return_a.numel() == n, "is_return_a length mismatch");
    TORCH_CHECK(is_return_n.numel() == n, "is_return_n length mismatch");
    TORCH_CHECK(is_status_f.numel() == n, "is_status_f length mismatch");
    TORCH_CHECK(extendedprice.numel() == n, "extendedprice length mismatch");
    TORCH_CHECK(discount.numel() == n, "discount length mismatch");
    TORCH_CHECK(tax.numel() == n, "tax length mismatch");

    const at::cuda::CUDAGuard device_guard(quantity.device());

    shipday = shipday.contiguous();
    is_return_a = is_return_a.contiguous();
    is_return_n = is_return_n.contiguous();
    is_status_f = is_status_f.contiguous();
    quantity = quantity.contiguous();
    extendedprice = extendedprice.contiguous();
    discount = discount.contiguous();
    tax = tax.contiguous();

    auto opts_f64 = quantity.options().dtype(torch::kFloat64);
    auto opts_i64 = quantity.options().dtype(torch::kInt64);

    torch::Tensor out_qty = torch::zeros({GROUPS}, opts_f64);
    torch::Tensor out_base = torch::zeros({GROUPS}, opts_f64);
    torch::Tensor out_disc_price = torch::zeros({GROUPS}, opts_f64);
    torch::Tensor out_charge = torch::zeros({GROUPS}, opts_f64);
    torch::Tensor out_disc = torch::zeros({GROUPS}, opts_f64);
    torch::Tensor out_count = torch::zeros({GROUPS}, opts_i64);

    if (n > 0) {
        int blocks = static_cast<int>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
        q1_kernel<<<blocks, BLOCK_SIZE, 0, at::cuda::getCurrentCUDAStream()>>>(
            shipday.data_ptr<int32_t>(),
            is_return_a.data_ptr<int8_t>(),
            is_return_n.data_ptr<int8_t>(),
            is_status_f.data_ptr<int8_t>(),
            quantity.data_ptr<double>(),
            extendedprice.data_ptr<double>(),
            discount.data_ptr<double>(),
            tax.data_ptr<double>(),
            cutoff_day,
            n,
            out_qty.data_ptr<double>(),
            out_base.data_ptr<double>(),
            out_disc_price.data_ptr<double>(),
            out_charge.data_ptr<double>(),
            out_disc.data_ptr<double>(),
            out_count.data_ptr<int64_t>()
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return {out_qty, out_base, out_disc_price, out_charge, out_disc, out_count};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q1_launcher", &q1_launcher, "TPC-H Q1 fixed-group fused CUDA aggregate");
}
'''


_EXT: Any | None = None


def _load_cuda() -> Any:
    """Compile the CUDA extension lazily on the importing worker process."""
    tmpdir = tempfile.mkdtemp(prefix="q1_cuda_")
    cu_path = os.path.join(tmpdir, "_q1_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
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


def _get_ext() -> Any:
    """Return the per-process compiled CUDA extension; only compiled kernels are cached."""
    global _EXT
    if _EXT is None:
        _EXT = _load_cuda()
    return _EXT


def _query_core_main(
    l_shipday: torch.Tensor,
    is_return_a: torch.Tensor,
    is_return_n: torch.Tensor,
    is_status_f: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_tax: torch.Tensor,
    cutoff_day: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    GPU tensor level: launch one fused CUDA scan for a chunk.

    The kernel evaluates the date predicate, maps the three TPC-H return flags and two line
    statuses to six fixed buckets, computes all projected expressions in registers, and reduces
    per block before global accumulation. This replaces the reference's multiple Torch masks,
    gathers, and reductions with a single coalesced pass over tensor columns.
    """
    outs = _get_ext().q1_launcher(
        l_shipday,
        is_return_a,
        is_return_n,
        is_status_f,
        l_quantity,
        l_extendedprice,
        l_discount,
        l_tax,
        int(cutoff_day),
    )
    return outs[0], outs[1], outs[2], outs[3], outs[4], outs[5]


def _empty_partial_frame() -> cudf.DataFrame:
    """Create a six-row zero partial aggregate frame on the cuDF side."""
    zeros_f = [0.0] * 6
    zeros_i = [0] * 6
    return cudf.DataFrame(
        {
            "l_returnflag": cudf.Series(["A", "A", "N", "N", "R", "R"], dtype="object"),
            "l_linestatus": cudf.Series(["F", "O", "F", "O", "F", "O"], dtype="object"),
            "sum_qty_part": cudf.Series(zeros_f, dtype="float64"),
            "sum_base_price_part": cudf.Series(zeros_f, dtype="float64"),
            "sum_disc_price_part": cudf.Series(zeros_f, dtype="float64"),
            "sum_charge_part": cudf.Series(zeros_f, dtype="float64"),
            "sum_disc_part": cudf.Series(zeros_f, dtype="float64"),
            "count_order_part": cudf.Series(zeros_i, dtype="int64"),
        }
    )


def _process_partition(
    df_part: cudf.DataFrame,
    cutoff_day: int,
    chunk_rows: int,
    min_kernel_chunk_rows: int,
) -> cudf.DataFrame:
    """
    Partition cuDF level: convert only needed chunk columns to Torch CUDA tensors and call CUDA.

    Dask invokes this top-level function per cuDF partition. String work is limited to three
    partition-local cuDF comparisons (returnflag A/N and linestatus F); the fused CUDA kernel
    treats the remaining known TPC-H values as R/O buckets. Numeric filter/project/aggregate work
    stays in one CUDA pass per chunk, avoiding row-expanded intermediates.
    """
    n_rows = int(df_part.shape[0])
    if n_rows == 0:
        return _empty_partial_frame()

    rows_per_chunk = max(int(chunk_rows), int(min_kernel_chunk_rows), 1)

    total_sum_qty: torch.Tensor | None = None
    total_sum_base_price: torch.Tensor | None = None
    total_sum_disc_price: torch.Tensor | None = None
    total_sum_charge: torch.Tensor | None = None
    total_sum_disc: torch.Tensor | None = None
    total_count_order: torch.Tensor | None = None

    with torch.no_grad():
        for start in range(0, n_rows, rows_per_chunk):
            stop = min(start + rows_per_chunk, n_rows)
            df_chunk = df_part.iloc[start:stop]

            shipday_s = (df_chunk["l_shipdate"].astype("int64") // 86400).astype("int32")
            l_shipday = torch.as_tensor(shipday_s.to_cupy(), dtype=torch.int32)

            is_return_a = torch.as_tensor(
                (df_chunk["l_returnflag"] == "A").astype("int8").to_cupy(),
                dtype=torch.int8,
            )
            is_return_n = torch.as_tensor(
                (df_chunk["l_returnflag"] == "N").astype("int8").to_cupy(),
                dtype=torch.int8,
            )
            is_status_f = torch.as_tensor(
                (df_chunk["l_linestatus"] == "F").astype("int8").to_cupy(),
                dtype=torch.int8,
            )

            l_quantity = torch.as_tensor(df_chunk["l_quantity"].to_cupy(), dtype=torch.float64)
            l_extendedprice = torch.as_tensor(df_chunk["l_extendedprice"].to_cupy(), dtype=torch.float64)
            l_discount = torch.as_tensor(df_chunk["l_discount"].to_cupy(), dtype=torch.float64)
            l_tax = torch.as_tensor(df_chunk["l_tax"].to_cupy(), dtype=torch.float64)

            (
                sum_qty_t,
                sum_base_price_t,
                sum_disc_price_t,
                sum_charge_t,
                sum_disc_t,
                count_order_t,
            ) = _query_core_main(
                l_shipday,
                is_return_a,
                is_return_n,
                is_status_f,
                l_quantity,
                l_extendedprice,
                l_discount,
                l_tax,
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

    if total_sum_qty is None:
        return _empty_partial_frame()

    sum_qty_host = total_sum_qty.detach().cpu().numpy()
    sum_base_price_host = total_sum_base_price.detach().cpu().numpy()
    sum_disc_price_host = total_sum_disc_price.detach().cpu().numpy()
    sum_charge_host = total_sum_charge.detach().cpu().numpy()
    sum_disc_host = total_sum_disc.detach().cpu().numpy()
    count_order_host = total_count_order.detach().cpu().numpy()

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
    min_kernel_chunk_rows: int = 8_388_608,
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
        Full CUDA rewrite for TPC-H Q1. The dask layer prunes the lineitem columns and schedules
        one top-level partition function per cuDF partition. Inside each partition, cuDF performs
        only date normalization and three small string-to-mask conversions. The hot numeric path is
        a hand-written CUDA kernel that fuses shipdate filtering, fixed six-bucket grouping,
        projection, and all sums/counts into one coalesced scan with warp/block reductions. Each
        partition returns six partial rows, so the final dask/cuDF reduce is tiny.

    Params:
        tables (dict[str, dask_cudf.DataFrame]): input lazy tables; uses tables["lineitem"].
        cutoff_date (str): inclusive upper bound for l_shipdate. Defaults to '1998-09-02'.
        chunk_rows (int): reference-compatible chunk-size parameter.
        min_kernel_chunk_rows (int): optional lower bound for CUDA chunk size to reduce launch and
            cuDF slicing overhead while keeping per-chunk tensors bounded.
    """
    cutoff_day = int(pd.to_datetime(cutoff_date).timestamp() // 86400)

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
        int(cutoff_day),
        int(chunk_rows),
        int(min_kernel_chunk_rows),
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
        partials_host.groupby(["l_returnflag", "l_linestatus"], sort=False)[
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
