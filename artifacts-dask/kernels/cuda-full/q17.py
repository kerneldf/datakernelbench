import os
import tempfile
from typing import Tuple

import numpy as np
import torch
import cudf
import dask_cudf
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <vector>
#include <algorithm>
#include <cstdint>

#define BLOCK_SIZE 1024
#define MAX_SCAN_BLOCKS 4096

__global__ void init_i32_kernel(
    int32_t* __restrict__ ptr,
    int64_t n,
    int32_t value
) {
    int64_t stride = (int64_t)blockDim.x * gridDim.x;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; idx < n; idx += stride) {
        ptr[idx] = value;
    }
}

__global__ void fill_key_map_kernel(
    const int64_t* __restrict__ keys,
    int32_t* __restrict__ key_map,
    int64_t n_keys,
    int64_t max_key
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_keys) {
        int64_t key = keys[idx];
        if (key >= 0 && key <= max_key) {
            key_map[key] = (int32_t)idx;
        }
    }
}

__global__ void q17_avg_scan_kernel(
    const int64_t* __restrict__ l_partkey,
    const double* __restrict__ l_quantity,
    const int32_t* __restrict__ key_map,
    double* __restrict__ qty_sums,
    int64_t* __restrict__ row_counts,
    int64_t n_rows,
    int64_t max_key
) {
    int64_t stride = (int64_t)blockDim.x * gridDim.x;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;

    for (; idx < n_rows; idx += stride) {
        int64_t pk = l_partkey[idx];
        if (pk >= 0 && pk <= max_key) {
            int32_t slot = key_map[pk];
            if (slot >= 0) {
                double qty = l_quantity[idx];
                atomicAdd(&qty_sums[slot], qty);
                atomicAdd(reinterpret_cast<unsigned long long*>(&row_counts[slot]), 1ULL);
            }
        }
    }
}

__global__ void q17_main_scan_kernel(
    const int64_t* __restrict__ l_partkey,
    const double* __restrict__ l_quantity,
    const double* __restrict__ l_extendedprice,
    const int32_t* __restrict__ key_map,
    const double* __restrict__ thresholds,
    double* __restrict__ out,
    int64_t n_rows,
    int64_t max_key
) {
    __shared__ double block_sum[BLOCK_SIZE];

    int tid = threadIdx.x;
    int64_t stride = (int64_t)blockDim.x * gridDim.x;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + tid;

    double local = 0.0;
    for (; idx < n_rows; idx += stride) {
        int64_t pk = l_partkey[idx];
        if (pk >= 0 && pk <= max_key) {
            int32_t slot = key_map[pk];
            if (slot >= 0) {
                double qty = l_quantity[idx];
                double threshold = thresholds[slot];
                if (qty < threshold) {
                    local += l_extendedprice[idx];
                }
            }
        }
    }

    block_sum[tid] = local;
    __syncthreads();

    for (int s = BLOCK_SIZE / 2; s > 0; s >>= 1) {
        if (tid < s) {
            block_sum[tid] += block_sum[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(out, block_sum[0]);
    }
}

static inline int scan_blocks_for_n(int64_t n) {
    if (n <= 0) {
        return 0;
    }
    int64_t need = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    if (need > MAX_SCAN_BLOCKS) {
        need = MAX_SCAN_BLOCKS;
    }
    if (need < 1) {
        need = 1;
    }
    return (int)need;
}

std::vector<torch::Tensor> q17_avg_launcher(
    torch::Tensor l_partkey,
    torch::Tensor l_quantity,
    torch::Tensor selected_keys,
    int64_t max_key
) {
    TORCH_CHECK(l_partkey.scalar_type() == torch::kInt64, "l_partkey must be int64");
    TORCH_CHECK(l_quantity.scalar_type() == torch::kFloat64, "l_quantity must be float64");
    TORCH_CHECK(selected_keys.scalar_type() == torch::kInt64, "selected_keys must be int64");

    if (!l_partkey.is_cuda()) l_partkey = l_partkey.cuda();
    if (!l_quantity.is_cuda()) l_quantity = l_quantity.cuda();
    if (!selected_keys.is_cuda()) selected_keys = selected_keys.cuda();

    l_partkey = l_partkey.contiguous();
    l_quantity = l_quantity.contiguous();
    selected_keys = selected_keys.contiguous();

    int64_t n_rows = l_partkey.numel();
    int64_t n_keys = selected_keys.numel();

    auto double_opts = torch::TensorOptions().dtype(torch::kFloat64).device(l_partkey.device());
    auto int64_opts = torch::TensorOptions().dtype(torch::kInt64).device(l_partkey.device());

    auto qty_sums = torch::zeros({n_keys}, double_opts);
    auto row_counts = torch::zeros({n_keys}, int64_opts);

    if (n_keys == 0 || n_rows == 0 || max_key < 0) {
        return {selected_keys, qty_sums, row_counts};
    }

    int64_t map_size = max_key + 1;
    auto int32_opts = torch::TensorOptions().dtype(torch::kInt32).device(l_partkey.device());
    auto key_map = torch::empty({map_size}, int32_opts);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    int init_blocks = (int)std::min<int64_t>((map_size + BLOCK_SIZE - 1) / BLOCK_SIZE, 65535);
    init_i32_kernel<<<init_blocks, BLOCK_SIZE, 0, stream>>>(
        key_map.data_ptr<int32_t>(), map_size, -1
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    int fill_blocks = (int)((n_keys + BLOCK_SIZE - 1) / BLOCK_SIZE);
    fill_key_map_kernel<<<fill_blocks, BLOCK_SIZE, 0, stream>>>(
        selected_keys.data_ptr<int64_t>(),
        key_map.data_ptr<int32_t>(),
        n_keys,
        max_key
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    int scan_blocks = scan_blocks_for_n(n_rows);
    if (scan_blocks > 0) {
        q17_avg_scan_kernel<<<scan_blocks, BLOCK_SIZE, 0, stream>>>(
            l_partkey.data_ptr<int64_t>(),
            l_quantity.data_ptr<double>(),
            key_map.data_ptr<int32_t>(),
            qty_sums.data_ptr<double>(),
            row_counts.data_ptr<int64_t>(),
            n_rows,
            max_key
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return {selected_keys, qty_sums, row_counts};
}

double q17_main_launcher(
    torch::Tensor l_partkey,
    torch::Tensor l_quantity,
    torch::Tensor l_extendedprice,
    torch::Tensor threshold_keys,
    torch::Tensor thresholds,
    int64_t max_key
) {
    TORCH_CHECK(l_partkey.scalar_type() == torch::kInt64, "l_partkey must be int64");
    TORCH_CHECK(l_quantity.scalar_type() == torch::kFloat64, "l_quantity must be float64");
    TORCH_CHECK(l_extendedprice.scalar_type() == torch::kFloat64, "l_extendedprice must be float64");
    TORCH_CHECK(threshold_keys.scalar_type() == torch::kInt64, "threshold_keys must be int64");
    TORCH_CHECK(thresholds.scalar_type() == torch::kFloat64, "thresholds must be float64");

    if (!l_partkey.is_cuda()) l_partkey = l_partkey.cuda();
    if (!l_quantity.is_cuda()) l_quantity = l_quantity.cuda();
    if (!l_extendedprice.is_cuda()) l_extendedprice = l_extendedprice.cuda();
    if (!threshold_keys.is_cuda()) threshold_keys = threshold_keys.cuda();
    if (!thresholds.is_cuda()) thresholds = thresholds.cuda();

    l_partkey = l_partkey.contiguous();
    l_quantity = l_quantity.contiguous();
    l_extendedprice = l_extendedprice.contiguous();
    threshold_keys = threshold_keys.contiguous();
    thresholds = thresholds.contiguous();

    int64_t n_rows = l_partkey.numel();
    int64_t n_keys = threshold_keys.numel();

    auto double_opts = torch::TensorOptions().dtype(torch::kFloat64).device(l_partkey.device());
    auto out = torch::zeros({1}, double_opts);

    if (n_rows == 0 || n_keys == 0 || max_key < 0) {
        return 0.0;
    }

    int64_t map_size = max_key + 1;
    auto int32_opts = torch::TensorOptions().dtype(torch::kInt32).device(l_partkey.device());
    auto key_map = torch::empty({map_size}, int32_opts);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    int init_blocks = (int)std::min<int64_t>((map_size + BLOCK_SIZE - 1) / BLOCK_SIZE, 65535);
    init_i32_kernel<<<init_blocks, BLOCK_SIZE, 0, stream>>>(
        key_map.data_ptr<int32_t>(), map_size, -1
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    int fill_blocks = (int)((n_keys + BLOCK_SIZE - 1) / BLOCK_SIZE);
    fill_key_map_kernel<<<fill_blocks, BLOCK_SIZE, 0, stream>>>(
        threshold_keys.data_ptr<int64_t>(),
        key_map.data_ptr<int32_t>(),
        n_keys,
        max_key
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    int scan_blocks = scan_blocks_for_n(n_rows);
    if (scan_blocks > 0) {
        q17_main_scan_kernel<<<scan_blocks, BLOCK_SIZE, 0, stream>>>(
            l_partkey.data_ptr<int64_t>(),
            l_quantity.data_ptr<double>(),
            l_extendedprice.data_ptr<double>(),
            key_map.data_ptr<int32_t>(),
            thresholds.data_ptr<double>(),
            out.data_ptr<double>(),
            n_rows,
            max_key
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return out.item<double>();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q17_avg_launcher", &q17_avg_launcher, "TPC-H Q17 selected-key quantity sums/counts (CUDA)");
    m.def("q17_main_launcher", &q17_main_launcher, "TPC-H Q17 final extendedprice sum (CUDA)");
}
'''


_EXT = None


def _load_cuda() -> object:
    """Compile the embedded CUDA extension on the importing worker process."""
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


def _get_ext() -> object:
    """Lazy CUDA extension loader; module-level state is only compiled code, not data."""
    global _EXT
    if _EXT is None:
        _EXT = _load_cuda()
    return _EXT


def _bytes_to_cuda_int64(data: bytes, n: int, device: torch.device) -> torch.Tensor:
    """Decode pickle-safe host bytes into a CUDA int64 tensor inside a partition."""
    arr = np.frombuffer(data, dtype=np.int64, count=n).copy()
    return torch.as_tensor(arr, dtype=torch.int64, device=device)


def _bytes_to_cuda_float64(data: bytes, n: int, device: torch.device) -> torch.Tensor:
    """Decode pickle-safe host bytes into a CUDA float64 tensor inside a partition."""
    arr = np.frombuffer(data, dtype=np.float64, count=n).copy()
    return torch.as_tensor(arr, dtype=torch.float64, device=device)


def _query_core_avg(
    l_partkey: torch.Tensor,
    l_quantity: torch.Tensor,
    selected_keys: torch.Tensor,
    max_key: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    GPU tensor level: builds a dense selected-part lookup and scans one lineitem
    partition in CUDA. It emits SUM(l_quantity) and COUNT(*) for the selected
    p_brand/p_container part keys, avoiding a partition-local torch.unique/scatter.
    """
    out = _get_ext().q17_avg_launcher(l_partkey, l_quantity, selected_keys, int(max_key))
    return out[0], out[1], out[2]


def _query_core_main(
    l_partkey: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    threshold_keys: torch.Tensor,
    thresholds: torch.Tensor,
    max_key: int,
) -> torch.Tensor:
    """
    GPU tensor level: fused CUDA scan for the final correlated predicate and
    SUM(l_extendedprice). The kernel checks selected keys via a dense lookup,
    loads price only for passing rows, reduces per block, and performs one
    atomicAdd per block.
    """
    total = _get_ext().q17_main_launcher(
        l_partkey,
        l_quantity,
        l_extendedprice,
        threshold_keys,
        thresholds,
        int(max_key),
    )
    return torch.tensor(total, dtype=torch.float64, device=l_partkey.device)


def _process_partition_avg(
    df_part: cudf.DataFrame,
    selected_key_bytes: bytes,
    n_keys: int,
    max_key: int,
) -> cudf.DataFrame:
    """
    Partition cuDF level: converts a lineitem partition's key/quantity columns
    to Torch CUDA tensors, decodes the small selected key set from host bytes,
    and calls the CUDA average-aggregation core. Returning one row per selected
    key keeps the Dask reduction small and avoids materializing a large join.
    """
    if n_keys <= 0 or df_part.shape[0] == 0:
        return cudf.DataFrame(
            {
                "l_partkey": cudf.Series(dtype="int64"),
                "qty_sum": cudf.Series(dtype="float64"),
                "row_count": cudf.Series(dtype="int64"),
            }
        )

    l_partkey_t = torch.as_tensor(df_part["l_partkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_part["l_quantity"].to_cupy(), dtype=torch.float64)
    selected_keys_t = _bytes_to_cuda_int64(selected_key_bytes, n_keys, l_partkey_t.device)

    keys_t, qty_sums_t, row_counts_t = _query_core_avg(
        l_partkey_t,
        l_quantity_t,
        selected_keys_t,
        int(max_key),
    )
    torch.cuda.current_stream(device=l_partkey_t.device).synchronize()

    return cudf.DataFrame(
        {
            "l_partkey": cudf.Series(keys_t),
            "qty_sum": cudf.Series(qty_sums_t),
            "row_count": cudf.Series(row_counts_t),
        }
    )


def _process_partition_main(
    df_part: cudf.DataFrame,
    threshold_key_bytes: bytes,
    threshold_value_bytes: bytes,
    n_keys: int,
    max_key: int,
) -> float:
    """
    Partition cuDF level: converts lineitem columns to CUDA tensors, decodes the
    small threshold table from bytes, and runs a fused CUDA filter/project/reduce.
    This removes the second large dask-cuDF join and Torch boolean-mask temporary.
    """
    if n_keys <= 0 or df_part.shape[0] == 0:
        return 0.0

    l_partkey_t = torch.as_tensor(df_part["l_partkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_part["l_quantity"].to_cupy(), dtype=torch.float64)
    l_extendedprice_t = torch.as_tensor(
        df_part["l_extendedprice"].to_cupy(), dtype=torch.float64
    )

    threshold_keys_t = _bytes_to_cuda_int64(threshold_key_bytes, n_keys, l_partkey_t.device)
    thresholds_t = _bytes_to_cuda_float64(
        threshold_value_bytes, n_keys, l_partkey_t.device
    )

    result_t = _query_core_main(
        l_partkey_t,
        l_quantity_t,
        l_extendedprice_t,
        threshold_keys_t,
        thresholds_t,
        int(max_key),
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
        Dask-cuDF first filters the part table by the string predicates and
        materializes only the small qualifying p_partkey set. The lineitem fact
        table is then scanned lazily by partition twice without materializing a
        large join. In the first map_partitions stage, partition cuDF columns are
        converted to Torch CUDA tensors and a hand-written CUDA kernel accumulates
        SUM(l_quantity) and COUNT(*) only for the qualifying part keys. Dask
        reduces those small per-key partials to global thresholds. In the second
        map_partitions stage, another fused CUDA kernel scans lineitem, applies
        the per-key threshold predicate, and block-reduces SUM(l_extendedprice).

        This should be faster than the reference because it avoids partition-local
        torch.unique/scatter, avoids materializing and recomputing two large joins,
        and replaces the final Torch boolean-mask/filter/sum with one coalesced
        CUDA scan plus block-level reduction.

    Params:
        brand (str): p_brand literal, default 'Brand#23'.
        container (str): p_container literal, default 'MED BOX'.
        avg_factor (float): correlated average multiplier, default 0.2.
        yearly_divisor (float): final divisor, default 7.0.
    """
    df_part = tables["part"]
    df_lineitem = tables["lineitem"]

    part_keys_gdf = df_part[
        (df_part["p_brand"] == brand) & (df_part["p_container"] == container)
    ][["p_partkey"]].compute()

    if part_keys_gdf.shape[0] == 0:
        return 0.0

    selected_keys_host = part_keys_gdf["p_partkey"].astype("int64").to_pandas().to_numpy(
        dtype=np.int64, copy=True
    )
    if selected_keys_host.size == 0:
        return 0.0

    selected_keys_host = np.unique(selected_keys_host).astype(np.int64, copy=False)
    n_selected = int(selected_keys_host.size)
    max_selected_key = int(selected_keys_host.max())
    selected_key_bytes = selected_keys_host.tobytes()

    meta_avg = cudf.DataFrame(
        {
            "l_partkey": cudf.Series(dtype="int64"),
            "qty_sum": cudf.Series(dtype="float64"),
            "row_count": cudf.Series(dtype="int64"),
        }
    )

    partials_avg = df_lineitem[["l_partkey", "l_quantity"]].map_partitions(
        _process_partition_avg,
        selected_key_bytes,
        n_selected,
        max_selected_key,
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

    avg_stats = avg_stats[avg_stats["row_count"] > 0]
    if avg_stats.shape[0] == 0:
        return 0.0

    avg_stats["qty_threshold"] = avg_factor * (
        avg_stats["qty_sum"] / avg_stats["row_count"].astype("float64")
    )

    threshold_keys_host = avg_stats["l_partkey"].astype("int64").to_pandas().to_numpy(
        dtype=np.int64, copy=True
    )
    threshold_values_host = avg_stats["qty_threshold"].astype("float64").to_pandas().to_numpy(
        dtype=np.float64, copy=True
    )

    n_threshold = int(threshold_keys_host.size)
    if n_threshold == 0:
        return 0.0

    max_threshold_key = int(threshold_keys_host.max())
    threshold_key_bytes = threshold_keys_host.tobytes()
    threshold_value_bytes = threshold_values_host.tobytes()

    partials_main = df_lineitem[
        ["l_partkey", "l_quantity", "l_extendedprice"]
    ].map_partitions(
        _process_partition_main,
        threshold_key_bytes,
        threshold_value_bytes,
        n_threshold,
        max_threshold_key,
        meta=float,
    )

    total_extendedprice = float(partials_main.sum().compute())
    return total_extendedprice / yearly_divisor
