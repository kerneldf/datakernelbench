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
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#define BLOCK_SIZE 256
#define HIST_SHARED_BIN_LIMIT 4096

static inline void check_cuda_status(cudaError_t err, const char* what) {
    TORCH_CHECK(err == cudaSuccess, what, ": ", cudaGetErrorString(err));
}

static inline void check_last_kernel(const char* what) {
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, what, ": ", cudaGetErrorString(err));
}

__global__ void count_orders_kernel(
    const int64_t* __restrict__ o_custkey,
    int* __restrict__ counts,
    int64_t n_orders,
    int64_t num_customers
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_orders) {
        int64_t key = o_custkey[idx];
        if (key >= 0 && key <= num_customers) {
            atomicAdd(counts + key, 1);
        }
    }
}

__global__ void max_count_kernel(
    const int64_t* __restrict__ c_custkey,
    const int* __restrict__ counts,
    int* __restrict__ max_out,
    int64_t n_customers,
    int64_t num_customers
) {
    __shared__ int smax[BLOCK_SIZE];

    int tid = threadIdx.x;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;
    int local = 0;

    if (idx < n_customers) {
        int64_t key = c_custkey[idx];
        if (key >= 0 && key <= num_customers) {
            local = counts[key];
        }
    }

    smax[tid] = local;
    __syncthreads();

    for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            int other = smax[tid + stride];
            if (other > smax[tid]) {
                smax[tid] = other;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicMax(max_out, smax[0]);
    }
}

__global__ void hist_customers_shared_kernel(
    const int64_t* __restrict__ c_custkey,
    const int* __restrict__ counts,
    int64_t* __restrict__ hist,
    int64_t n_customers,
    int64_t num_customers,
    int bins
) {
    extern __shared__ unsigned long long shist[];

    int tid = threadIdx.x;
    for (int b = tid; b < bins; b += blockDim.x) {
        shist[b] = 0ULL;
    }
    __syncthreads();

    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;
    if (idx < n_customers) {
        int64_t key = c_custkey[idx];
        if (key >= 0 && key <= num_customers) {
            int cnt = counts[key];
            if (cnt >= 0 && cnt < bins) {
                atomicAdd(&shist[cnt], 1ULL);
            }
        }
    }
    __syncthreads();

    unsigned long long* ghist = reinterpret_cast<unsigned long long*>(hist);
    for (int b = tid; b < bins; b += blockDim.x) {
        unsigned long long v = shist[b];
        if (v != 0ULL) {
            atomicAdd(ghist + b, v);
        }
    }
}

__global__ void hist_customers_global_kernel(
    const int64_t* __restrict__ c_custkey,
    const int* __restrict__ counts,
    int64_t* __restrict__ hist,
    int64_t n_customers,
    int64_t num_customers,
    int bins
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_customers) {
        int64_t key = c_custkey[idx];
        if (key >= 0 && key <= num_customers) {
            int cnt = counts[key];
            if (cnt >= 0 && cnt < bins) {
                unsigned long long* ghist = reinterpret_cast<unsigned long long*>(hist);
                atomicAdd(ghist + cnt, 1ULL);
            }
        }
    }
}

std::vector<torch::Tensor> q13_launcher(
    torch::Tensor c_custkey,
    torch::Tensor o_custkey_filtered,
    int64_t num_customers
) {
    TORCH_CHECK(num_customers >= 0, "num_customers must be non-negative");
    TORCH_CHECK(c_custkey.scalar_type() == torch::kInt64, "c_custkey must be int64");
    TORCH_CHECK(o_custkey_filtered.scalar_type() == torch::kInt64, "o_custkey_filtered must be int64");
    TORCH_CHECK(c_custkey.is_cuda(), "c_custkey must be a CUDA tensor");
    TORCH_CHECK(o_custkey_filtered.is_cuda(), "o_custkey_filtered must be a CUDA tensor");
    TORCH_CHECK(c_custkey.device() == o_custkey_filtered.device(), "input tensors must be on the same CUDA device");

    c_custkey = c_custkey.contiguous();
    o_custkey_filtered = o_custkey_filtered.contiguous();

    c10::cuda::CUDAGuard device_guard(c_custkey.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int64_t n_customers = c_custkey.numel();
    const int64_t n_orders = o_custkey_filtered.numel();

    auto options_i64 = c_custkey.options().dtype(torch::kInt64);
    auto options_i32 = c_custkey.options().dtype(torch::kInt32);

    if (n_customers == 0) {
        torch::Tensor empty_counts = torch::empty({0}, options_i64);
        torch::Tensor empty_dist = torch::empty({0}, options_i64);
        return {empty_counts, empty_dist};
    }

    TORCH_CHECK(num_customers < static_cast<int64_t>(INT64_MAX - 1), "num_customers is too large");

    torch::Tensor counts = torch::zeros({num_customers + 1}, options_i32);

    if (n_orders > 0) {
        int blocks_orders = static_cast<int>((n_orders + BLOCK_SIZE - 1) / BLOCK_SIZE);
        count_orders_kernel<<<blocks_orders, BLOCK_SIZE, 0, stream>>>(
            o_custkey_filtered.data_ptr<int64_t>(),
            counts.data_ptr<int>(),
            n_orders,
            num_customers
        );
        check_last_kernel("count_orders_kernel launch failed");
    }

    torch::Tensor max_count_t = torch::zeros({1}, options_i32);
    int blocks_customers = static_cast<int>((n_customers + BLOCK_SIZE - 1) / BLOCK_SIZE);

    max_count_kernel<<<blocks_customers, BLOCK_SIZE, 0, stream>>>(
        c_custkey.data_ptr<int64_t>(),
        counts.data_ptr<int>(),
        max_count_t.data_ptr<int>(),
        n_customers,
        num_customers
    );
    check_last_kernel("max_count_kernel launch failed");

    int host_max_count = 0;
    check_cuda_status(
        cudaMemcpyAsync(
            &host_max_count,
            max_count_t.data_ptr<int>(),
            sizeof(int),
            cudaMemcpyDeviceToHost,
            stream
        ),
        "copy max_count to host failed"
    );
    check_cuda_status(cudaStreamSynchronize(stream), "synchronize after max_count failed");

    TORCH_CHECK(host_max_count >= 0, "computed negative max order count");
    const int bins = host_max_count + 1;

    torch::Tensor hist = torch::zeros({static_cast<int64_t>(bins)}, options_i64);

    if (bins <= HIST_SHARED_BIN_LIMIT) {
        size_t shared_bytes = static_cast<size_t>(bins) * sizeof(unsigned long long);
        hist_customers_shared_kernel<<<blocks_customers, BLOCK_SIZE, shared_bytes, stream>>>(
            c_custkey.data_ptr<int64_t>(),
            counts.data_ptr<int>(),
            hist.data_ptr<int64_t>(),
            n_customers,
            num_customers,
            bins
        );
        check_last_kernel("hist_customers_shared_kernel launch failed");
    } else {
        hist_customers_global_kernel<<<blocks_customers, BLOCK_SIZE, 0, stream>>>(
            c_custkey.data_ptr<int64_t>(),
            counts.data_ptr<int>(),
            hist.data_ptr<int64_t>(),
            n_customers,
            num_customers,
            bins
        );
        check_last_kernel("hist_customers_global_kernel launch failed");
    }

    std::vector<int64_t> host_hist(static_cast<size_t>(bins));
    check_cuda_status(
        cudaMemcpyAsync(
            host_hist.data(),
            hist.data_ptr<int64_t>(),
            static_cast<size_t>(bins) * sizeof(int64_t),
            cudaMemcpyDeviceToHost,
            stream
        ),
        "copy histogram to host failed"
    );
    check_cuda_status(cudaStreamSynchronize(stream), "synchronize after histogram failed");

    struct Row {
        int64_t c_count;
        int64_t custdist;
    };

    std::vector<Row> rows;
    rows.reserve(static_cast<size_t>(bins));
    for (int i = 0; i < bins; ++i) {
        int64_t dist = host_hist[static_cast<size_t>(i)];
        if (dist != 0) {
            rows.push_back(Row{static_cast<int64_t>(i), dist});
        }
    }

    std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) {
        if (a.custdist != b.custdist) {
            return a.custdist > b.custdist;
        }
        return a.c_count > b.c_count;
    });

    const int64_t out_n = static_cast<int64_t>(rows.size());
    torch::Tensor out_c_count = torch::empty({out_n}, options_i64);
    torch::Tensor out_custdist = torch::empty({out_n}, options_i64);

    if (out_n > 0) {
        std::vector<int64_t> host_c_count(static_cast<size_t>(out_n));
        std::vector<int64_t> host_custdist(static_cast<size_t>(out_n));

        for (int64_t i = 0; i < out_n; ++i) {
            host_c_count[static_cast<size_t>(i)] = rows[static_cast<size_t>(i)].c_count;
            host_custdist[static_cast<size_t>(i)] = rows[static_cast<size_t>(i)].custdist;
        }

        check_cuda_status(
            cudaMemcpyAsync(
                out_c_count.data_ptr<int64_t>(),
                host_c_count.data(),
                static_cast<size_t>(out_n) * sizeof(int64_t),
                cudaMemcpyHostToDevice,
                stream
            ),
            "copy c_count output to device failed"
        );
        check_cuda_status(
            cudaMemcpyAsync(
                out_custdist.data_ptr<int64_t>(),
                host_custdist.data(),
                static_cast<size_t>(out_n) * sizeof(int64_t),
                cudaMemcpyHostToDevice,
                stream
            ),
            "copy custdist output to device failed"
        );
        check_cuda_status(cudaStreamSynchronize(stream), "synchronize after output copy failed");
    }

    return {out_c_count, out_custdist};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q13_launcher", &q13_launcher, "TPC-H Q13 customer distribution aggregation (CUDA)");
}
'''


def _load_cuda() -> Any:
    """Compile the CUDA extension once; all bulk counting/histogram work runs in hand-written CUDA kernels."""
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


def _query_core(
    c_custkey: torch.Tensor,
    o_custkey_filtered: torch.Tensor,
    num_customers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Run the numeric Q13 aggregation on GPU via CUDA.

    The CUDA path builds per-customer order counts from the already string-filtered
    order keys, computes the distribution of those counts for the customer table,
    and returns rows ordered by custdist DESC, c_count DESC. This replaces PyTorch
    scatter_add/unique/sort with fused CUDA counting and histogram kernels, avoiding
    large eager intermediates and Python-level tensor operations on the hot numeric path.
    """
    if not c_custkey.is_cuda:
        c_custkey = c_custkey.cuda()
    if not o_custkey_filtered.is_cuda:
        o_custkey_filtered = o_custkey_filtered.cuda()

    c_custkey = c_custkey.to(dtype=torch.int64).contiguous()
    o_custkey_filtered = o_custkey_filtered.to(dtype=torch.int64).contiguous()

    result = _EXT.q13_launcher(c_custkey, o_custkey_filtered, int(num_customers))
    return result[0], result[1]


def run_query(tables: dict[str, cudf.DataFrame], comment_pattern: str = "%special%requests%") -> cudf.DataFrame:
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
        TPC-H Q13. cuDF performs the string predicate on o_comment because the
        source column is a cuDF string column. The hot numeric path then runs in
        hand-written CUDA: one kernel atomically counts filtered orders per
        customer, one kernel finds the maximum count, and one shared-memory
        histogram kernel computes custdist. This avoids PyTorch scatter/unique
        temporaries and keeps the large order/customer scans coalesced on GPU.

    Params:
        tables: Mapping containing cuDF DataFrames "customer" and "orders".
        comment_pattern: API-compatible parameter for the fixed Q13 predicate;
            the reference plan evaluates the fixed regex special.*requests.
    """
    del comment_pattern

    df_customer = tables["customer"]
    df_orders = tables["orders"]

    mask = ~df_orders["o_comment"].str.contains("special.*requests", regex=True)
    filtered_o_custkey = df_orders["o_custkey"][mask]

    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    o_custkey_t = torch.as_tensor(filtered_o_custkey.to_cupy(), dtype=torch.int64)

    num_customers = int(df_customer["c_custkey"].max())

    c_count_t, custdist_t = _query_core(c_custkey_t, o_custkey_t, num_customers)

    return cudf.DataFrame(
        {
            "c_count": c_count_t,
            "custdist": custdist_t,
        }
    )
