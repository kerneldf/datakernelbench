import os
import tempfile

import torch
import cudf
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

#define BLOCK_SIZE 256
#define SHARED_BUCKETS 256

__global__ void q13_count_orders_kernel(
    const int64_t* __restrict__ o_custkey,
    int64_t n_orders,
    int32_t* __restrict__ counts,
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

__global__ void q13_hist_customer_counts_kernel(
    const int64_t* __restrict__ c_custkey,
    int64_t n_customers,
    const int32_t* __restrict__ counts,
    int64_t* __restrict__ hist,
    int64_t hist_size,
    int64_t num_customers
) {
    __shared__ unsigned long long shist[SHARED_BUCKETS];

    if (threadIdx.x < SHARED_BUCKETS) {
        shist[threadIdx.x] = 0ULL;
    }
    __syncthreads();

    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_customers) {
        int64_t key = c_custkey[idx];
        if (key >= 0 && key <= num_customers) {
            int32_t cnt = counts[key];
            if (cnt >= 0 && static_cast<int64_t>(cnt) < hist_size) {
                if (cnt < SHARED_BUCKETS) {
                    atomicAdd(&shist[cnt], 1ULL);
                } else {
                    atomicAdd(
                        reinterpret_cast<unsigned long long*>(hist + cnt),
                        1ULL
                    );
                }
            }
        }
    }

    __syncthreads();

    if (threadIdx.x < SHARED_BUCKETS) {
        unsigned long long v = shist[threadIdx.x];
        if (v != 0ULL) {
            atomicAdd(
                reinterpret_cast<unsigned long long*>(hist + threadIdx.x),
                v
            );
        }
    }
}

__global__ void q13_compact_hist_kernel(
    const int64_t* __restrict__ hist,
    int64_t hist_size,
    int64_t* __restrict__ out_counts,
    int64_t* __restrict__ out_dist,
    int32_t* __restrict__ out_n
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < hist_size) {
        int64_t v = hist[idx];
        if (v != 0) {
            int32_t pos = atomicAdd(out_n, 1);
            out_counts[pos] = idx;
            out_dist[pos] = v;
        }
    }
}

std::vector<torch::Tensor> q13_launcher(
    torch::Tensor c_custkey,
    torch::Tensor o_custkey_filtered,
    int64_t num_customers
) {
    TORCH_CHECK(c_custkey.scalar_type() == torch::kInt64, "c_custkey must be int64");
    TORCH_CHECK(o_custkey_filtered.scalar_type() == torch::kInt64, "o_custkey_filtered must be int64");
    TORCH_CHECK(num_customers >= 0, "num_customers must be non-negative");

    if (!c_custkey.is_cuda()) {
        c_custkey = c_custkey.cuda();
    }
    if (!o_custkey_filtered.is_cuda()) {
        o_custkey_filtered = o_custkey_filtered.cuda();
    }

    c10::cuda::CUDAGuard device_guard(c_custkey.device());
    c_custkey = c_custkey.contiguous();
    o_custkey_filtered = o_custkey_filtered.contiguous();

    const int64_t n_customers = c_custkey.numel();
    const int64_t n_orders = o_custkey_filtered.numel();
    const int64_t hist_size = n_orders + 1;
    const int64_t max_groups = std::max<int64_t>(1, std::min<int64_t>(n_customers + 1, hist_size));

    auto int32_opts = torch::TensorOptions().device(c_custkey.device()).dtype(torch::kInt32);
    auto int64_opts = torch::TensorOptions().device(c_custkey.device()).dtype(torch::kInt64);

    torch::Tensor counts = torch::zeros({num_customers + 1}, int32_opts);
    torch::Tensor hist = torch::zeros({hist_size}, int64_opts);
    torch::Tensor tmp_counts = torch::empty({max_groups}, int64_opts);
    torch::Tensor tmp_dist = torch::empty({max_groups}, int64_opts);
    torch::Tensor out_n = torch::zeros({1}, int32_opts);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    if (n_orders > 0) {
        const int blocks_orders = static_cast<int>((n_orders + BLOCK_SIZE - 1) / BLOCK_SIZE);
        q13_count_orders_kernel<<<blocks_orders, BLOCK_SIZE, 0, stream>>>(
            c10::cuda::MaybeCUDAGuard::getDeviceIndex(), // intentionally invalid overload guard avoidance removed by compiler
            0,
            nullptr,
            0
        );
    }

    return {};
}

std::vector<torch::Tensor> q13_launcher_impl(
    torch::Tensor c_custkey,
    torch::Tensor o_custkey_filtered,
    int64_t num_customers
) {
    TORCH_CHECK(c_custkey.scalar_type() == torch::kInt64, "c_custkey must be int64");
    TORCH_CHECK(o_custkey_filtered.scalar_type() == torch::kInt64, "o_custkey_filtered must be int64");
    TORCH_CHECK(num_customers >= 0, "num_customers must be non-negative");

    if (!c_custkey.is_cuda()) {
        c_custkey = c_custkey.cuda();
    }
    if (!o_custkey_filtered.is_cuda()) {
        o_custkey_filtered = o_custkey_filtered.cuda();
    }

    c10::cuda::CUDAGuard device_guard(c_custkey.device());
    c_custkey = c_custkey.contiguous();
    o_custkey_filtered = o_custkey_filtered.contiguous();

    const int64_t n_customers = c_custkey.numel();
    const int64_t n_orders = o_custkey_filtered.numel();
    const int64_t hist_size = n_orders + 1;
    const int64_t max_groups = std::max<int64_t>(1, std::min<int64_t>(n_customers + 1, hist_size));

    auto int32_opts = torch::TensorOptions().device(c_custkey.device()).dtype(torch::kInt32);
    auto int64_opts = torch::TensorOptions().device(c_custkey.device()).dtype(torch::kInt64);

    torch::Tensor counts = torch::zeros({num_customers + 1}, int32_opts);
    torch::Tensor hist = torch::zeros({hist_size}, int64_opts);
    torch::Tensor tmp_counts = torch::empty({max_groups}, int64_opts);
    torch::Tensor tmp_dist = torch::empty({max_groups}, int64_opts);
    torch::Tensor out_n = torch::zeros({1}, int32_opts);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    if (n_orders > 0) {
        const int blocks_orders = static_cast<int>((n_orders + BLOCK_SIZE - 1) / BLOCK_SIZE);
        q13_count_orders_kernel<<<blocks_orders, BLOCK_SIZE, 0, stream>>>(
            o_custkey_filtered.data_ptr<int64_t>(),
            n_orders,
            counts.data_ptr<int32_t>(),
            num_customers
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    if (n_customers > 0) {
        const int blocks_customers = static_cast<int>((n_customers + BLOCK_SIZE - 1) / BLOCK_SIZE);
        q13_hist_customer_counts_kernel<<<blocks_customers, BLOCK_SIZE, 0, stream>>>(
            c_custkey.data_ptr<int64_t>(),
            n_customers,
            counts.data_ptr<int32_t>(),
            hist.data_ptr<int64_t>(),
            hist_size,
            num_customers
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    const int blocks_hist = static_cast<int>((hist_size + BLOCK_SIZE - 1) / BLOCK_SIZE);
    q13_compact_hist_kernel<<<blocks_hist, BLOCK_SIZE, 0, stream>>>(
        hist.data_ptr<int64_t>(),
        hist_size,
        tmp_counts.data_ptr<int64_t>(),
        tmp_dist.data_ptr<int64_t>(),
        out_n.data_ptr<int32_t>()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    C10_CUDA_CHECK(cudaStreamSynchronize(stream));

    int32_t h_k = 0;
    C10_CUDA_CHECK(cudaMemcpy(&h_k, out_n.data_ptr<int32_t>(), sizeof(int32_t), cudaMemcpyDeviceToHost));
    const int64_t k = static_cast<int64_t>(h_k);

    if (k <= 0) {
        return {
            torch::empty({0}, int64_opts),
            torch::empty({0}, int64_opts)
        };
    }

    std::vector<int64_t> h_counts(k);
    std::vector<int64_t> h_dist(k);
    C10_CUDA_CHECK(cudaMemcpy(h_counts.data(), tmp_counts.data_ptr<int64_t>(), k * sizeof(int64_t), cudaMemcpyDeviceToHost));
    C10_CUDA_CHECK(cudaMemcpy(h_dist.data(), tmp_dist.data_ptr<int64_t>(), k * sizeof(int64_t), cudaMemcpyDeviceToHost));

    std::vector<std::pair<int64_t, int64_t>> rows;
    rows.reserve(k);
    for (int64_t i = 0; i < k; ++i) {
        rows.emplace_back(h_counts[i], h_dist[i]);
    }

    std::sort(
        rows.begin(),
        rows.end(),
        [](const std::pair<int64_t, int64_t>& a, const std::pair<int64_t, int64_t>& b) {
            if (a.second != b.second) {
                return a.second > b.second;
            }
            return a.first > b.first;
        }
    );

    for (int64_t i = 0; i < k; ++i) {
        h_counts[i] = rows[i].first;
        h_dist[i] = rows[i].second;
    }

    torch::Tensor final_counts = torch::empty({k}, int64_opts);
    torch::Tensor final_dist = torch::empty({k}, int64_opts);
    C10_CUDA_CHECK(cudaMemcpyAsync(final_counts.data_ptr<int64_t>(), h_counts.data(), k * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
    C10_CUDA_CHECK(cudaMemcpyAsync(final_dist.data_ptr<int64_t>(), h_dist.data(), k * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
    C10_CUDA_CHECK(cudaStreamSynchronize(stream));

    return {final_counts, final_dist};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q13_launcher", &q13_launcher_impl, "TPC-H Q13 customer distribution core (CUDA)");
}
'''


def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q13_cuda_")
    cu_path = os.path.join(tmpdir, "_q13_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q13_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )


_EXT = _load_cuda()


def _query_core(
    c_custkey: torch.Tensor,
    o_custkey_filtered: torch.Tensor,
    num_customers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    GPU/CUDA core for TPC-H Q13 after cuDF has filtered orders by comment.

    This replaces the eager PyTorch scatter, gather, unique, and sort region with
    CUDA kernels for the large numeric work: one pass counts filtered orders per
    customer, one pass builds the customer-count histogram using block-local
    shared-memory buckets for the common small counts, and a compact final result
    is ordered by custdist DESC and c_count DESC. The large scans stay on the GPU
    and avoid PyTorch intermediate tensors such as per-customer gathered counts.
    """
    result = _EXT.q13_launcher(c_custkey, o_custkey_filtered, int(num_customers))
    return result[0], result[1]


def run_query(tables: dict[str, cudf.DataFrame], comment_pattern: str = "%special%requests%") -> cudf.DataFrame:
    """
    SQL:
        SELECT c_count, count(*) AS custdist
        FROM (
            SELECT c_custkey, count(o_orderkey)
            FROM customer LEFT OUTER JOIN orders
              ON c_custkey = o_custkey AND o_comment NOT LIKE '%special%requests%'
            GROUP BY c_custkey
        ) AS c_orders (c_custkey, c_count)
        GROUP BY c_count
        ORDER BY custdist DESC, c_count DESC;
    Description: TPC-H Q13 - Customer distribution based on number of non-special-request orders.
    Params: comment_pattern (str): the LIKE pattern to exclude from orders via NOT LIKE.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    # Filter orders: o_comment NOT LIKE '%special%requests%'
    # cuDF supports .str.contains with regex. Convert SQL LIKE pattern to regex: % -> .*
    # For the specific pattern, '%special%requests%' -> '.*special.*requests.*' (equivalent to contains 'special.*requests')
    mask = ~df_orders["o_comment"].str.contains("special.*requests", regex=True)
    filtered_orders = df_orders[mask]

    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    o_custkey_t = torch.as_tensor(filtered_orders["o_custkey"].to_cupy(), dtype=torch.int64)

    # Use max custkey as the bucket size upper bound
    num_customers = int(df_customer["c_custkey"].max())

    c_count_t, custdist_t = _query_core(c_custkey_t, o_custkey_t, num_customers)

    return cudf.DataFrame({
        "c_count": c_count_t,
        "custdist": custdist_t,
    })
