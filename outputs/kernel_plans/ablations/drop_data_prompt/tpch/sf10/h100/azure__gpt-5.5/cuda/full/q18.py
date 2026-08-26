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
#include <c10/cuda/CUDAException.h>

#include <climits>
#include <cstdint>
#include <limits>
#include <vector>

#define BLOCK_SIZE 1024

__global__ void q18_max_reduce_kernel(
    const int64_t* __restrict__ in_ptr,
    int64_t* __restrict__ out_ptr,
    int64_t n_elements
) {
    __shared__ int64_t smem[BLOCK_SIZE];

    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t v = static_cast<int64_t>(LLONG_MIN);
    if (idx < n_elements) {
        v = in_ptr[idx];
    }

    smem[threadIdx.x] = v;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            int64_t other = smem[threadIdx.x + stride];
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

__global__ void q18_direct_sum_kernel(
    const int64_t* __restrict__ key_ptr,
    const double* __restrict__ qty_ptr,
    double* __restrict__ sums_ptr,
    int64_t n_elements,
    int64_t max_key
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_elements) {
        int64_t key = key_ptr[idx];
        if (key >= 0 && key <= max_key) {
            atomicAdd(&sums_ptr[key], qty_ptr[idx]);
        }
    }
}

__global__ void q18_count_big_kernel(
    const double* __restrict__ sums_ptr,
    double threshold,
    int64_t n_keys,
    int64_t* __restrict__ count_ptr
) {
    __shared__ unsigned int smem[BLOCK_SIZE];

    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    unsigned int mine = 0;
    if (idx < n_keys && sums_ptr[idx] > threshold) {
        mine = 1;
    }

    smem[threadIdx.x] = mine;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            smem[threadIdx.x] += smem[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0 && smem[0] != 0) {
        atomicAdd(
            reinterpret_cast<unsigned long long*>(count_ptr),
            static_cast<unsigned long long>(smem[0])
        );
    }
}

__global__ void q18_emit_big_kernel(
    const double* __restrict__ sums_ptr,
    double threshold,
    int64_t n_keys,
    int64_t* __restrict__ out_keys_ptr,
    double* __restrict__ out_sums_ptr,
    int64_t* __restrict__ offset_ptr
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_keys) {
        double s = sums_ptr[idx];
        if (s > threshold) {
            unsigned long long pos = atomicAdd(
                reinterpret_cast<unsigned long long*>(offset_ptr),
                static_cast<unsigned long long>(1)
            );
            out_keys_ptr[static_cast<int64_t>(pos)] = idx;
            out_sums_ptr[static_cast<int64_t>(pos)] = s;
        }
    }
}

static int64_t q18_reduce_max_int64(torch::Tensor keys) {
    int64_t n = keys.numel();
    TORCH_CHECK(n > 0, "q18_reduce_max_int64 requires a non-empty tensor");

    torch::Tensor current = keys;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    while (n > 1) {
        int64_t blocks64 = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
        TORCH_CHECK(blocks64 <= static_cast<int64_t>(std::numeric_limits<int>::max()),
                    "too many CUDA blocks for max reduction");
        int blocks = static_cast<int>(blocks64);

        torch::Tensor partial = torch::empty({blocks64}, keys.options());
        q18_max_reduce_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
            current.data_ptr<int64_t>(),
            partial.data_ptr<int64_t>(),
            n
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        current = partial;
        n = blocks64;
    }

    torch::Tensor host_value = current.to(torch::kCPU);
    return host_value.item<int64_t>();
}

std::vector<torch::Tensor> q18_launcher(
    torch::Tensor l_orderkey,
    torch::Tensor l_quantity,
    double qty_threshold
) {
    TORCH_CHECK(l_orderkey.scalar_type() == torch::kInt64,
                "l_orderkey must be int64");
    TORCH_CHECK(l_quantity.scalar_type() == torch::kFloat64,
                "l_quantity must be float64");
    TORCH_CHECK(l_orderkey.numel() == l_quantity.numel(),
                "l_orderkey and l_quantity must have the same length");

    if (!l_orderkey.is_cuda()) {
        l_orderkey = l_orderkey.to(torch::kCUDA);
    }
    if (!l_quantity.is_cuda()) {
        l_quantity = l_quantity.to(l_orderkey.device());
    }
    if (l_quantity.device() != l_orderkey.device()) {
        l_quantity = l_quantity.to(l_orderkey.device());
    }

    c10::cuda::CUDAGuard device_guard(l_orderkey.device());

    l_orderkey = l_orderkey.contiguous();
    l_quantity = l_quantity.contiguous();

    int64_t n = l_orderkey.numel();
    if (n == 0) {
        torch::Tensor empty_keys = torch::empty({0}, l_orderkey.options());
        torch::Tensor empty_sums = torch::empty({0}, l_quantity.options());
        return {empty_keys, empty_sums};
    }

    int64_t max_key = q18_reduce_max_int64(l_orderkey);
    if (max_key < 0) {
        torch::Tensor empty_keys = torch::empty({0}, l_orderkey.options());
        torch::Tensor empty_sums = torch::empty({0}, l_quantity.options());
        return {empty_keys, empty_sums};
    }
    TORCH_CHECK(max_key < std::numeric_limits<int64_t>::max() - 1,
                "max order key is too large");

    int64_t n_keys = max_key + 1;
    torch::Tensor sums = torch::zeros({n_keys}, l_quantity.options());

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    int64_t row_blocks64 = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    TORCH_CHECK(row_blocks64 <= static_cast<int64_t>(std::numeric_limits<int>::max()),
                "too many CUDA blocks for lineitem aggregation");
    int row_blocks = static_cast<int>(row_blocks64);

    q18_direct_sum_kernel<<<row_blocks, BLOCK_SIZE, 0, stream>>>(
        l_orderkey.data_ptr<int64_t>(),
        l_quantity.data_ptr<double>(),
        sums.data_ptr<double>(),
        n,
        max_key
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    torch::Tensor count = torch::zeros({1}, l_orderkey.options());

    int64_t key_blocks64 = (n_keys + BLOCK_SIZE - 1) / BLOCK_SIZE;
    TORCH_CHECK(key_blocks64 <= static_cast<int64_t>(std::numeric_limits<int>::max()),
                "too many CUDA blocks for qualifying-order scan");
    int key_blocks = static_cast<int>(key_blocks64);

    q18_count_big_kernel<<<key_blocks, BLOCK_SIZE, 0, stream>>>(
        sums.data_ptr<double>(),
        qty_threshold,
        n_keys,
        count.data_ptr<int64_t>()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    torch::Tensor host_count = count.to(torch::kCPU);
    int64_t big_count = host_count.item<int64_t>();

    torch::Tensor out_keys = torch::empty({big_count}, l_orderkey.options());
    torch::Tensor out_sums = torch::empty({big_count}, l_quantity.options());

    if (big_count > 0) {
        torch::Tensor offset = torch::zeros({1}, l_orderkey.options());
        q18_emit_big_kernel<<<key_blocks, BLOCK_SIZE, 0, stream>>>(
            sums.data_ptr<double>(),
            qty_threshold,
            n_keys,
            out_keys.data_ptr<int64_t>(),
            out_sums.data_ptr<double>(),
            offset.data_ptr<int64_t>()
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return {out_keys, out_sums};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q18_launcher", &q18_launcher,
          "TPC-H Q18 lineitem order-quantity aggregation using direct CUDA accumulation");
}
'''


def _load_cuda() -> Any:
    """Compile the CUDA extension from the embedded source string.

    The host Python module writes the `.cu` source to a temporary on-disk file and
    uses PyTorch's CUDA extension loader. The hot path kernels run on the GPU:
    a direct-addressed aggregation over `l_orderkey`, followed by GPU scans to
    count and emit orders whose summed quantity exceeds the HAVING threshold.
    """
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


_EXT = _load_cuda()


def _launch_q18(
    l_orderkey: torch.Tensor,
    l_quantity: torch.Tensor,
    qty_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the fused CUDA aggregation/emit path for Q18's lineitem subquery.

    CUDA does the memory-bound bulk work: it computes `sum(l_quantity)` per
    `l_orderkey` in a direct-addressed GPU array, scans that array, and emits
    only qualifying order keys plus their sums. This avoids PyTorch `unique`,
    inverse-index materialization, and `scatter_add_` temporaries from the
    reference hot path.
    """
    big_keys, big_sums = _EXT.q18_launcher(
        l_orderkey,
        l_quantity,
        float(qty_threshold),
    )
    return big_keys, big_sums


def _query_core(
    l_orderkey: torch.Tensor,
    l_quantity: torch.Tensor,
    qty_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute Q18 qualifying order keys with a hand-written CUDA hot path.

    The GPU extension performs the lineitem GROUP BY/HAVING work. cuDF is not
    used here; it is reserved in `run_query` for relational joins, string
    columns, and final ordering. The third returned tensor is an empty
    compatibility placeholder because the full-level pipeline does not need the
    reference plan's `unique_keys`.
    """
    big_keys, big_sums = _launch_q18(l_orderkey, l_quantity, qty_threshold)
    placeholder = torch.empty(
        (0,),
        dtype=l_orderkey.dtype,
        device=l_orderkey.device,
    )
    return big_keys, big_sums, placeholder


def run_query(
    tables: dict[str, cudf.DataFrame],
    qty_threshold: float = 300.0,
    limit: int = 100,
) -> cudf.DataFrame:
    """
    SQL:
      SELECT c_name, c_custkey, o_orderkey, o_orderdate, o_totalprice, sum(l_quantity)
      FROM customer, orders, lineitem
      WHERE o_orderkey IN (
          SELECT l_orderkey
          FROM lineitem
          GROUP BY l_orderkey
          HAVING sum(l_quantity) > 300)
        AND c_custkey = o_custkey
        AND o_orderkey = l_orderkey
      GROUP BY c_name, c_custkey, o_orderkey, o_orderdate, o_totalprice
      ORDER BY o_totalprice DESC, o_orderdate
      LIMIT 100;

    Description:
      TPC-H Q18. The lineitem GROUP BY/HAVING subquery is the memory-heavy hot
      path and runs in hand-written CUDA: one pass atomically accumulates
      `l_quantity` into a direct-addressed order-key sum array, then CUDA scans
      and emits qualifying orders. cuDF handles the remaining joins with orders
      and customer, string columns, and final ORDER BY/LIMIT. This should be
      faster than eager PyTorch `unique` + inverse + `scatter_add_` because it
      avoids large inverse-index temporaries and keeps the bulk aggregation in a
      compact GPU kernel pipeline.

    Params:
      tables (dict[str, cudf.DataFrame]): input TPC-H tables containing
        `customer`, `orders`, and `lineitem`.
      qty_threshold (float): HAVING threshold for `sum(l_quantity)`.
      limit (int): number of sorted result rows to return.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    l_orderkey_t = torch.as_tensor(
        df_lineitem["l_orderkey"].to_cupy(),
        dtype=torch.int64,
    )
    l_quantity_t = torch.as_tensor(
        df_lineitem["l_quantity"].to_cupy(),
        dtype=torch.float64,
    )

    big_keys_t, big_sums_t, _ = _query_core(
        l_orderkey_t,
        l_quantity_t,
        float(qty_threshold),
    )

    df_big = cudf.DataFrame(
        {
            "o_orderkey": cudf.Series(big_keys_t),
            "sum_qty": cudf.Series(big_sums_t),
        }
    )

    df_orders_small = df_orders[
        ["o_orderkey", "o_custkey", "o_orderdate", "o_totalprice"]
    ]
    df_customer_small = df_customer[["c_custkey", "c_name"]]

    orders_filtered = df_orders_small.merge(
        df_big,
        on="o_orderkey",
        how="inner",
    )
    joined = orders_filtered.merge(
        df_customer_small,
        left_on="o_custkey",
        right_on="c_custkey",
        how="inner",
    )

    joined = joined.sort_values(
        by=["o_totalprice", "o_orderdate"],
        ascending=[False, True],
    ).head(limit)

    result = cudf.DataFrame(
        {
            "c_name": joined["c_name"].reset_index(drop=True),
            "c_custkey": joined["c_custkey"].reset_index(drop=True),
            "o_orderkey": joined["o_orderkey"].reset_index(drop=True),
            "o_orderdate": joined["o_orderdate"].reset_index(drop=True),
            "o_totalprice": joined["o_totalprice"].reset_index(drop=True),
            "sum(l_quantity)": joined["sum_qty"].reset_index(drop=True),
        }
    )
    return result
