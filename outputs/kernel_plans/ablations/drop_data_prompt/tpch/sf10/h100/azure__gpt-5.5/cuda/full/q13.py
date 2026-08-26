import os
import re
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

#include <algorithm>
#include <cstdint>
#include <vector>

#define BLOCK_SIZE 256

__global__ void count_orders_kernel(
    const int64_t* __restrict__ o_custkey,
    int64_t n_orders,
    unsigned long long* __restrict__ counts,
    int64_t counts_size
) {
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;

    for (int64_t i = tid; i < n_orders; i += stride) {
        int64_t ck = o_custkey[i];
        if (ck >= 0 && ck < counts_size) {
            atomicAdd(counts + ck, 1ULL);
        }
    }
}

__global__ void max_customer_count_kernel(
    const int64_t* __restrict__ c_custkey,
    int64_t n_customers,
    const int64_t* __restrict__ counts,
    int64_t counts_size,
    unsigned long long* __restrict__ max_out
) {
    __shared__ unsigned long long smem[BLOCK_SIZE];

    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    unsigned long long local_max = 0ULL;

    if (idx < n_customers) {
        int64_t ck = c_custkey[idx];
        if (ck >= 0 && ck < counts_size) {
            int64_t v = counts[ck];
            if (v > 0) {
                local_max = static_cast<unsigned long long>(v);
            }
        }
    }

    smem[threadIdx.x] = local_max;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            unsigned long long other = smem[threadIdx.x + s];
            if (other > smem[threadIdx.x]) {
                smem[threadIdx.x] = other;
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicMax(max_out, smem[0]);
    }
}

__global__ void histogram_customer_counts_kernel(
    const int64_t* __restrict__ c_custkey,
    int64_t n_customers,
    const int64_t* __restrict__ counts,
    int64_t counts_size,
    unsigned long long* __restrict__ hist,
    int64_t hist_size
) {
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;

    for (int64_t i = tid; i < n_customers; i += stride) {
        int64_t ck = c_custkey[i];
        int64_t cnt = 0;
        if (ck >= 0 && ck < counts_size) {
            cnt = counts[ck];
        }
        if (cnt >= 0 && cnt < hist_size) {
            atomicAdd(hist + cnt, 1ULL);
        }
    }
}

__global__ void compact_histogram_kernel(
    const int64_t* __restrict__ hist,
    int64_t hist_size,
    int64_t* __restrict__ c_count_out,
    int64_t* __restrict__ custdist_out,
    unsigned long long* __restrict__ n_groups_out
) {
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;

    for (int64_t c = tid; c < hist_size; c += stride) {
        int64_t dist = hist[c];
        if (dist > 0) {
            unsigned long long pos = atomicAdd(n_groups_out, 1ULL);
            c_count_out[pos] = c;
            custdist_out[pos] = dist;
        }
    }
}

std::vector<torch::Tensor> q13_launcher(
    torch::Tensor c_custkey,
    torch::Tensor o_custkey,
    int64_t num_customers
) {
    TORCH_CHECK(c_custkey.scalar_type() == torch::kInt64, "c_custkey must be int64");
    TORCH_CHECK(o_custkey.scalar_type() == torch::kInt64, "o_custkey must be int64");
    TORCH_CHECK(num_customers >= 0, "num_customers must be non-negative");

    if (!c_custkey.is_cuda()) {
        c_custkey = c_custkey.cuda();
    }
    if (!o_custkey.is_cuda()) {
        o_custkey = o_custkey.cuda();
    }

    c10::cuda::CUDAGuard device_guard(c_custkey.device());

    c_custkey = c_custkey.contiguous();
    o_custkey = o_custkey.contiguous();

    const int64_t n_customers = c_custkey.numel();
    const int64_t n_orders = o_custkey.numel();
    const int64_t counts_size = num_customers + 1;

    auto int64_opts = c_custkey.options().dtype(torch::kInt64);

    torch::Tensor counts = torch::zeros({counts_size}, int64_opts);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    if (n_orders > 0 && counts_size > 0) {
        int blocks_orders = static_cast<int>(std::min<int64_t>(
            131072LL,
            (n_orders + BLOCK_SIZE - 1) / BLOCK_SIZE
        ));
        count_orders_kernel<<<blocks_orders, BLOCK_SIZE, 0, stream>>>(
            c10::cuda::getCurrentCUDAStream() ? o_custkey.data_ptr<int64_t>() : o_custkey.data_ptr<int64_t>(),
            n_orders,
            reinterpret_cast<unsigned long long*>(counts.data_ptr<int64_t>()),
            counts_size
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    torch::Tensor max_count_tensor = torch::zeros({1}, int64_opts);
    if (n_customers > 0 && counts_size > 0) {
        int blocks_customers = static_cast<int>(std::min<int64_t>(
            131072LL,
            (n_customers + BLOCK_SIZE - 1) / BLOCK_SIZE
        ));
        max_customer_count_kernel<<<blocks_customers, BLOCK_SIZE, 0, stream>>>(
            c_custkey.data_ptr<int64_t>(),
            n_customers,
            counts.data_ptr<int64_t>(),
            counts_size,
            reinterpret_cast<unsigned long long*>(max_count_tensor.data_ptr<int64_t>())
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    int64_t max_count = max_count_tensor.cpu().item<int64_t>();
    int64_t hist_size = max_count + 1;
    if (hist_size < 1) {
        hist_size = 1;
    }

    torch::Tensor hist = torch::zeros({hist_size}, int64_opts);
    if (n_customers > 0) {
        int blocks_hist = static_cast<int>(std::min<int64_t>(
            131072LL,
            (n_customers + BLOCK_SIZE - 1) / BLOCK_SIZE
        ));
        histogram_customer_counts_kernel<<<blocks_hist, BLOCK_SIZE, 0, stream>>>(
            c_custkey.data_ptr<int64_t>(),
            n_customers,
            counts.data_ptr<int64_t>(),
            counts_size,
            reinterpret_cast<unsigned long long*>(hist.data_ptr<int64_t>()),
            hist_size
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    torch::Tensor c_count_out = torch::empty({hist_size}, int64_opts);
    torch::Tensor custdist_out = torch::empty({hist_size}, int64_opts);
    torch::Tensor n_groups_out = torch::zeros({1}, int64_opts);

    int blocks_compact = static_cast<int>(std::min<int64_t>(
        4096LL,
        (hist_size + BLOCK_SIZE - 1) / BLOCK_SIZE
    ));
    if (blocks_compact < 1) {
        blocks_compact = 1;
    }

    compact_histogram_kernel<<<blocks_compact, BLOCK_SIZE, 0, stream>>>(
        hist.data_ptr<int64_t>(),
        hist_size,
        c_count_out.data_ptr<int64_t>(),
        custdist_out.data_ptr<int64_t>(),
        reinterpret_cast<unsigned long long*>(n_groups_out.data_ptr<int64_t>())
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {c_count_out, custdist_out, n_groups_out};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q13_launcher", &q13_launcher, "TPC-H Q13 customer distribution CUDA launcher");
}
'''


def _load_cuda() -> Any:
    """
    Compile the hand-written CUDA extension from the in-module source string.

    The generated .cu file contains the GPU hot path for Q13: counting filtered
    orders by customer, forming the distribution histogram, and compacting
    non-empty groups.  Keeping these operations in CUDA avoids PyTorch eager
    scatter/unique temporaries and reduces Python round-trips for the bulk
    integer aggregation path.
    """
    tmpdir = tempfile.mkdtemp(prefix="q13_cuda_")
    cu_path = os.path.join(tmpdir, "_q13_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q13_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


_EXT = _load_cuda()


def _like_to_regex(pattern: str) -> str:
    """
    Convert a SQL LIKE pattern to a regular expression for the cuDF string step.

    This runs on the CPU only to prepare the regex.  The actual string matching
    is performed by cuDF on the GPU because variable-length strings are best
    handled by cuDF's specialized string kernels rather than the numeric CUDA
    aggregation kernels below.
    """
    pieces: list[str] = []
    for ch in pattern:
        if ch == "%":
            pieces.append(".*")
        elif ch == "_":
            pieces.append(".")
        else:
            pieces.append(re.escape(ch))
    return "^" + "".join(pieces) + "$"


def _query_core(
    c_custkey: torch.Tensor,
    o_custkey_filtered: torch.Tensor,
    num_customers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Run the numeric Q13 aggregation in the custom CUDA extension.

    The GPU kernels first atomically count qualifying orders per customer, then
    histogram those per-customer counts, and finally compact non-empty histogram
    bins.  This replaces the reference PyTorch scatter_add + unique sequence
    with a fused CUDA aggregation pipeline, reducing temporary tensors and eager
    framework overhead on the memory-bound integer aggregation path.
    """
    c_count_full, custdist_full, n_groups_t = _EXT.q13_launcher(
        c_custkey.contiguous(),
        o_custkey_filtered.contiguous(),
        int(num_customers),
    )
    n_groups = int(n_groups_t.cpu().item())
    return c_count_full[:n_groups], custdist_full[:n_groups]


def run_query(
    tables: dict[str, cudf.DataFrame],
    comment_pattern: str = "%special%requests%",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            c_count,
            count(*) AS custdist
        FROM (
            SELECT
                c_custkey,
                count(o_orderkey)
            FROM
                customer
            LEFT OUTER JOIN orders ON c_custkey = o_custkey
                AND o_comment NOT LIKE '%special%requests%'
            GROUP BY
                c_custkey
        ) AS c_orders (c_custkey, c_count)
        GROUP BY
            c_count
        ORDER BY
            custdist DESC,
            c_count DESC;

    Description:
        TPC-H Q13 customer distribution.  cuDF performs the GPU string filter on
        o_comment, where variable-length string processing is already optimized.
        The filtered o_custkey column and customer keys are then passed to a
        hand-written CUDA extension for the hot numeric aggregation:
        order-count-per-customer -> histogram of counts -> compact groups.  This
        is faster than the reference Torch plan because it avoids PyTorch eager
        scatter/unique/sort intermediates for the large aggregation path and
        performs the counting and distribution construction in dedicated GPU
        kernels with coalesced scans and simple integer atomics.  The final
        ORDER BY is a small cuDF sort over the compact result.

    Params:
        tables: dictionary containing cuDF DataFrames "customer" and "orders".
        comment_pattern: SQL LIKE pattern to exclude from orders; defaults to
            '%special%requests%' as in TPC-H Q13.

    Returns:
        cuDF DataFrame with int64 columns ["c_count", "custdist"], ordered by
        custdist descending and c_count descending.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    if comment_pattern == "%special%requests%":
        regex = "special.*requests"
    else:
        regex = _like_to_regex(comment_pattern)

    mask = ~df_orders["o_comment"].str.contains(regex, regex=True)
    filtered_o_custkey = df_orders.loc[mask, "o_custkey"]

    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    o_custkey_t = torch.as_tensor(filtered_o_custkey.to_cupy(), dtype=torch.int64)

    if len(df_customer) == 0:
        return cudf.DataFrame(
            {
                "c_count": cudf.Series([], dtype="int64"),
                "custdist": cudf.Series([], dtype="int64"),
            }
        )

    num_customers = int(df_customer["c_custkey"].max())
    c_count_t, custdist_t = _query_core(c_custkey_t, o_custkey_t, num_customers)

    result = cudf.DataFrame(
        {
            "c_count": c_count_t,
            "custdist": custdist_t,
        }
    )
    return result.sort_values(
        by=["custdist", "c_count"],
        ascending=[False, False],
        ignore_index=True,
    )
