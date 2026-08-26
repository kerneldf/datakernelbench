import os
import sys
import glob
import tempfile
import importlib.util
import builtins
import torch
import cudf
import dask_cudf
import pandas as pd
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <pybind11/pybind11.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdexcept>
#include <string>
#include <algorithm>

#define BLOCK_SIZE 256
#define GRID_BLOCKS 1056

#define CUDA_CHECK(stmt)                                                     \
    do {                                                                     \
        cudaError_t err__ = (stmt);                                          \
        if (err__ != cudaSuccess) {                                          \
            throw std::runtime_error(std::string("CUDA error: ") +           \
                                     cudaGetErrorString(err__));             \
        }                                                                    \
    } while (0)

__inline__ __device__ double warp_reduce_sum(double v) {
    v += __shfl_down_sync(0xffffffff, v, 16);
    v += __shfl_down_sync(0xffffffff, v, 8);
    v += __shfl_down_sync(0xffffffff, v, 4);
    v += __shfl_down_sync(0xffffffff, v, 2);
    v += __shfl_down_sync(0xffffffff, v, 1);
    return v;
}

__global__ void q6_seconds_kernel(
    const int64_t* __restrict__ ship_sec,
    const double* __restrict__ extendedprice,
    const double* __restrict__ discount,
    const double* __restrict__ quantity,
    int64_t start_sec,
    int64_t end_sec,
    double discount_low,
    double discount_high,
    double quantity_limit,
    double* __restrict__ out,
    int64_t n
) {
    __shared__ double warp_sums[BLOCK_SIZE / 32];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int64_t grid_stride = static_cast<int64_t>(blockDim.x) * gridDim.x;

    double acc = 0.0;

    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;
         idx < n;
         idx += grid_stride) {
        const int64_t sd = ship_sec[idx];

        if (sd >= start_sec && sd < end_sec) {
            const double disc = discount[idx];

            if (disc >= discount_low && disc <= discount_high) {
                const double qty = quantity[idx];

                if (qty < quantity_limit) {
                    acc += extendedprice[idx] * disc;
                }
            }
        }
    }

    acc = warp_reduce_sum(acc);

    if (lane == 0) {
        warp_sums[warp_id] = acc;
    }

    __syncthreads();

    if (warp_id == 0) {
        acc = (lane < (BLOCK_SIZE / 32)) ? warp_sums[lane] : 0.0;
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            atomicAdd(out, acc);
        }
    }
}

__global__ void q6_days_kernel(
    const int32_t* __restrict__ ship_day,
    const double* __restrict__ extendedprice,
    const double* __restrict__ discount,
    const double* __restrict__ quantity,
    int32_t start_day,
    int32_t end_day,
    double discount_low,
    double discount_high,
    double quantity_limit,
    double* __restrict__ out,
    int64_t n
) {
    __shared__ double warp_sums[BLOCK_SIZE / 32];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int64_t grid_stride = static_cast<int64_t>(blockDim.x) * gridDim.x;

    double acc = 0.0;

    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;
         idx < n;
         idx += grid_stride) {
        const int32_t sd = ship_day[idx];

        if (sd >= start_day && sd < end_day) {
            const double disc = discount[idx];

            if (disc >= discount_low && disc <= discount_high) {
                const double qty = quantity[idx];

                if (qty < quantity_limit) {
                    acc += extendedprice[idx] * disc;
                }
            }
        }
    }

    acc = warp_reduce_sum(acc);

    if (lane == 0) {
        warp_sums[warp_id] = acc;
    }

    __syncthreads();

    if (warp_id == 0) {
        acc = (lane < (BLOCK_SIZE / 32)) ? warp_sums[lane] : 0.0;
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            atomicAdd(out, acc);
        }
    }
}

void q6_seconds_launcher(
    uint64_t ship_sec_ptr,
    uint64_t extendedprice_ptr,
    uint64_t discount_ptr,
    uint64_t quantity_ptr,
    uint64_t out_ptr,
    uint64_t stream_ptr,
    int64_t n,
    int64_t start_sec,
    int64_t end_sec,
    double discount_low,
    double discount_high,
    double quantity_limit
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    double* out = reinterpret_cast<double*>(out_ptr);

    CUDA_CHECK(cudaMemsetAsync(out, 0, sizeof(double), stream));

    if (n > 0) {
        const int64_t blocks_by_n_64 = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
        const int blocks = static_cast<int>(std::min<int64_t>(blocks_by_n_64, GRID_BLOCKS));

        q6_seconds_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
            reinterpret_cast<const int64_t*>(ship_sec_ptr),
            reinterpret_cast<const double*>(extendedprice_ptr),
            reinterpret_cast<const double*>(discount_ptr),
            reinterpret_cast<const double*>(quantity_ptr),
            start_sec,
            end_sec,
            discount_low,
            discount_high,
            quantity_limit,
            out,
            n
        );
    }

    CUDA_CHECK(cudaGetLastError());
}

void q6_days_launcher(
    uint64_t ship_day_ptr,
    uint64_t extendedprice_ptr,
    uint64_t discount_ptr,
    uint64_t quantity_ptr,
    uint64_t out_ptr,
    uint64_t stream_ptr,
    int64_t n,
    int32_t start_day,
    int32_t end_day,
    double discount_low,
    double discount_high,
    double quantity_limit
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    double* out = reinterpret_cast<double*>(out_ptr);

    CUDA_CHECK(cudaMemsetAsync(out, 0, sizeof(double), stream));

    if (n > 0) {
        const int64_t blocks_by_n_64 = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
        const int blocks = static_cast<int>(std::min<int64_t>(blocks_by_n_64, GRID_BLOCKS));

        q6_days_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
            reinterpret_cast<const int32_t*>(ship_day_ptr),
            reinterpret_cast<const double*>(extendedprice_ptr),
            reinterpret_cast<const double*>(discount_ptr),
            reinterpret_cast<const double*>(quantity_ptr),
            start_day,
            end_day,
            discount_low,
            discount_high,
            quantity_limit,
            out,
            n
        );
    }

    CUDA_CHECK(cudaGetLastError());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q6_seconds_launcher", &q6_seconds_launcher, "Fused TPC-H Q6 CUDA scan on datetime64[s] storage");
    m.def("q6_days_launcher", &q6_days_launcher, "Fused TPC-H Q6 CUDA scan on int32 day tensor");
}
'''


_EXT = None
_EXT_NAME = "q6_cuda_ptr_ext_v8"
_BUILTINS_KEY = "_q6_cuda_ptr_ext_v8_module"
_BUILD_DIR = os.path.join(tempfile.gettempdir(), "q6_cuda_ptr_ext_v8_sm90_build")
_SRC_PATH = os.path.join(_BUILD_DIR, "q6_cuda_ptr_ext_v8.cu")
_STAMP_PATH = os.path.join(_BUILD_DIR, "q6_cuda_ptr_ext_v8.source")


def _write_cuda_source() -> None:
    """Write the embedded CUDA source to a stable build path."""
    os.makedirs(_BUILD_DIR, exist_ok=True)
    old = None
    if os.path.exists(_STAMP_PATH):
        try:
            with open(_STAMP_PATH, "r", encoding="utf-8") as f:
                old = f.read()
        except OSError:
            old = None
    if old != _CUDA_SOURCE:
        with open(_SRC_PATH, "w", encoding="utf-8") as f:
            f.write(_CUDA_SOURCE)
        with open(_STAMP_PATH, "w", encoding="utf-8") as f:
            f.write(_CUDA_SOURCE)
    elif not os.path.exists(_SRC_PATH):
        with open(_SRC_PATH, "w", encoding="utf-8") as f:
            f.write(_CUDA_SOURCE)


def _find_built_extension() -> str | None:
    """Find an already-built extension shared object for direct import."""
    matches: list[str] = []
    for pat in (
        os.path.join(_BUILD_DIR, _EXT_NAME + "*.so"),
        os.path.join(_BUILD_DIR, "**", _EXT_NAME + "*.so"),
    ):
        matches.extend(glob.glob(pat, recursive=True))
    if not matches:
        return None
    matches.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return matches[0]


def _import_extension_from_so(path: str) -> object:
    """Import a compiled pybind CUDA extension from disk."""
    if _EXT_NAME in sys.modules:
        return sys.modules[_EXT_NAME]
    spec = importlib.util.spec_from_file_location(_EXT_NAME, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {_EXT_NAME} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[_EXT_NAME] = module
    spec.loader.exec_module(module)
    return module


def _load_cuda() -> object:
    """
    Build or load the hand-written CUDA extension.

    The extension contains only compiled kernels and launchers. Stable paths and
    a process-local handle avoid repeated loader overhead without caching query
    outputs or input-derived intermediates.
    """
    _write_cuda_source()
    so_path = _find_built_extension()
    if so_path is not None:
        try:
            return _import_extension_from_so(so_path)
        except Exception:
            pass

    return load(
        name=_EXT_NAME,
        sources=[_SRC_PATH],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=_BUILD_DIR,
        verbose=False,
    )


def _get_ext() -> object:
    """Return the lazily loaded CUDA extension module."""
    global _EXT
    if _EXT is not None:
        return _EXT
    cached = getattr(builtins, _BUILTINS_KEY, None)
    if cached is not None:
        _EXT = cached
        return _EXT
    _EXT = _load_cuda()
    setattr(builtins, _BUILTINS_KEY, _EXT)
    return _EXT


def _cupy_ptr(series: cudf.Series) -> tuple[int, object]:
    """Return a device pointer and keepalive CuPy view/copy for a cuDF Series."""
    try:
        arr = series.to_cupy(copy=False)
    except TypeError:
        arr = series.to_cupy()
    return int(arr.__cuda_array_interface__["data"][0]), arr


def _query_core(
    l_ship_day: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_quantity: torch.Tensor,
    start_day: int,
    end_day: int,
    discount_low: float,
    discount_high: float,
    quantity_limit: float,
) -> torch.Tensor:
    """
    Tensor-level CUDA hot path matching the reference `_query_core` signature.

    It launches one fused CUDA kernel on PyTorch's current stream to evaluate all
    predicates, project `l_extendedprice * l_discount`, and reduce with warp
    shuffles plus one double atomic add per block.
    """
    if not l_ship_day.is_contiguous():
        l_ship_day = l_ship_day.contiguous()
    if not l_extendedprice.is_contiguous():
        l_extendedprice = l_extendedprice.contiguous()
    if not l_discount.is_contiguous():
        l_discount = l_discount.contiguous()
    if not l_quantity.is_contiguous():
        l_quantity = l_quantity.contiguous()

    out = torch.empty((1,), dtype=torch.float64, device=l_extendedprice.device)

    with torch.cuda.device(l_extendedprice.device):
        stream = torch.cuda.current_stream(l_extendedprice.device)
        _get_ext().q6_days_launcher(
            int(l_ship_day.data_ptr()),
            int(l_extendedprice.data_ptr()),
            int(l_discount.data_ptr()),
            int(l_quantity.data_ptr()),
            int(out.data_ptr()),
            int(stream.cuda_stream),
            int(l_ship_day.numel()),
            int(start_day),
            int(end_day),
            float(discount_low),
            float(discount_high),
            float(quantity_limit),
        )

    return out


def _process_partition(
    df_part: cudf.DataFrame,
    start_day: int,
    end_day: int,
    discount_low: float,
    discount_high: float,
    quantity_limit: float,
) -> float:
    """
    Partition-level eager cuDF to raw CUDA pointer bridge.

    Unlike the reference wrapper, this does not materialize an all-row int32 day
    column and does not convert every column to Torch tensors before scanning.
    It passes cuDF/CuPy device pointers for the existing datetime64[s] int64
    storage and float64 columns to a single fused CUDA scan/reduction kernel.
    """
    n = int(len(df_part))
    if n == 0:
        return 0.0

    ship_ptr, ship_keep = _cupy_ptr(df_part["l_shipdate"])
    price_ptr, price_keep = _cupy_ptr(df_part["l_extendedprice"])
    disc_ptr, disc_keep = _cupy_ptr(df_part["l_discount"])
    qty_ptr, qty_keep = _cupy_ptr(df_part["l_quantity"])

    out = torch.empty((1,), dtype=torch.float64, device="cuda")
    start_sec = int(start_day) * 86400
    end_sec = int(end_day) * 86400

    stream = torch.cuda.current_stream(out.device)
    _get_ext().q6_seconds_launcher(
        int(ship_ptr),
        int(price_ptr),
        int(disc_ptr),
        int(qty_ptr),
        int(out.data_ptr()),
        int(stream.cuda_stream),
        n,
        start_sec,
        end_sec,
        float(discount_low),
        float(discount_high),
        float(quantity_limit),
    )

    return float(out.item())


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    start_date: str = "1994-01-01",
    end_date: str = "1995-01-01",
    discount_low: float = 0.05,
    discount_high: float = 0.07,
    quantity_limit: float = 24.0,
) -> float:
    """
    SQL:
        SELECT
            sum(l_extendedprice * l_discount) AS revenue
        FROM
            lineitem
        WHERE
            l_shipdate >= CAST('1994-01-01' AS date)
            AND l_shipdate < CAST('1995-01-01' AS date)
            AND l_discount BETWEEN 0.05 AND 0.07
            AND l_quantity < 24;

    Description:
        Computes TPC-H Q6-style revenue. Date literals are normalized once in the
        orchestrator, each lineitem partition is scanned by a fused hand-written
        CUDA kernel over cuDF column device pointers, and partition-local revenue
        sums are reduced with dask-cuDF. Avoiding the reference all-row date-day
        conversion, Torch tensor wrapping, boolean masks, and gather temporaries
        should reduce the memory-bound hot path to one coalesced GPU pass.

    Params:
        start_date (str): inclusive lower bound for l_shipdate.
        end_date (str): exclusive upper bound for l_shipdate.
        discount_low (float): inclusive lower bound for l_discount.
        discount_high (float): inclusive upper bound for l_discount.
        quantity_limit (float): exclusive upper bound for l_quantity.
    """
    start_day = int(pd.to_datetime(start_date).timestamp() // 86400)
    end_day = int(pd.to_datetime(end_date).timestamp() // 86400)

    df_lineitem = tables["lineitem"][
        ["l_shipdate", "l_extendedprice", "l_discount", "l_quantity"]
    ]

    partials = df_lineitem.map_partitions(
        _process_partition,
        start_day,
        end_day,
        discount_low,
        discount_high,
        quantity_limit,
        meta=float,
    )

    return float(partials.sum().compute())
