import os
import tempfile
import torch
import cudf
import re as _re
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cstdint>

#define BLOCK_SIZE 512

// scatter_add kernel: for each filtered order, atomicAdd 1 to counts[custkey]
__global__ void scatter_add_kernel(
    const int64_t* __restrict__ o_custkey,
    int64_t* __restrict__ counts,
    int64_t n_orders
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_orders) {
        int64_t ck = o_custkey[idx];
        atomicAdd((unsigned long long*)&counts[ck], 1ULL);
    }
}

// gather kernel: c_count[i] = counts[c_custkey[i]]
__global__ void gather_kernel(
    const int64_t* __restrict__ c_custkey,
    const int64_t* __restrict__ counts,
    int64_t* __restrict__ c_count,
    int64_t n_customers
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_customers) {
        c_count[idx] = counts[c_custkey[idx]];
    }
}

// histogram kernel: hist[c_count[i]]++
__global__ void histogram_kernel(
    const int64_t* __restrict__ c_count,
    int64_t* __restrict__ hist,
    int64_t n_customers,
    int64_t max_count
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_customers) {
        int64_t v = c_count[idx];
        atomicAdd((unsigned long long*)&hist[v], 1ULL);
    }
}

torch::Tensor q13_scatter_add(torch::Tensor o_custkey, int64_t num_customers) {
    o_custkey = o_custkey.contiguous();
    int64_t n = o_custkey.numel();
    auto counts = torch::zeros({num_customers + 1},
        torch::TensorOptions().dtype(torch::kInt64).device(o_custkey.device()));
    if (n > 0) {
        int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
        scatter_add_kernel<<<blocks, BLOCK_SIZE>>>(
            o_custkey.data_ptr<int64_t>(), counts.data_ptr<int64_t>(), n);
    }
    return counts;
}

torch::Tensor q13_gather(torch::Tensor c_custkey, torch::Tensor counts) {
    c_custkey = c_custkey.contiguous();
    counts = counts.contiguous();
    int64_t n = c_custkey.numel();
    auto c_count = torch::empty({n},
        torch::TensorOptions().dtype(torch::kInt64).device(c_custkey.device()));
    if (n > 0) {
        int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
        gather_kernel<<<blocks, BLOCK_SIZE>>>(
            c_custkey.data_ptr<int64_t>(), counts.data_ptr<int64_t>(),
            c_count.data_ptr<int64_t>(), n);
    }
    return c_count;
}

torch::Tensor q13_histogram(torch::Tensor c_count, int64_t max_count) {
    c_count = c_count.contiguous();
    int64_t n = c_count.numel();
    auto hist = torch::zeros({max_count + 1},
        torch::TensorOptions().dtype(torch::kInt64).device(c_count.device()));
    if (n > 0) {
        int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
        histogram_kernel<<<blocks, BLOCK_SIZE>>>(
            c_count.data_ptr<int64_t>(), hist.data_ptr<int64_t>(), n, max_count);
    }
    return hist;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("scatter_add", &q13_scatter_add, "Q13 scatter add");
    m.def("gather",      &q13_gather,      "Q13 gather");
    m.def("histogram",   &q13_histogram,   "Q13 histogram");
}
'''

_EXT = None

def _load_cuda():
    global _EXT
    if _EXT is not None:
        return _EXT
    tmpdir = tempfile.mkdtemp(prefix="q13_cuda_")
    cu_path = os.path.join(tmpdir, "_q13_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    _EXT = load(
        name="q13_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )
    return _EXT


_load_cuda()


def _query_core(
    c_custkey: torch.Tensor,
    o_custkey_filtered: torch.Tensor,
    num_customers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Three fused CUDA kernels: scatter_add -> gather -> histogram.
    All memory-bound; avoids cuDF merge/groupby overhead.
    """
    ext = _EXT

    # 1. Count filtered orders per customer
    counts = ext.scatter_add(o_custkey_filtered, int(num_customers))

    # 2. Gather c_count for each customer (0 if no matching orders)
    c_count = ext.gather(c_custkey, counts)

    # 3. Histogram: how many customers have each c_count value
    max_c_count = int(c_count.max().item()) if c_count.numel() > 0 else 0
    hist = ext.histogram(c_count, int(max_c_count))

    # Extract non-zero histogram bins
    nonzero_mask = hist > 0
    unique_counts = torch.nonzero(nonzero_mask, as_tuple=False).squeeze(1)
    custdist = hist[nonzero_mask]

    # ORDER BY custdist DESC, c_count DESC (stable two-pass sort)
    order1 = torch.argsort(unique_counts, descending=True, stable=True)
    unique_counts = unique_counts[order1]
    custdist = custdist[order1]
    order2 = torch.argsort(custdist, descending=True, stable=True)
    unique_counts = unique_counts[order2]
    custdist = custdist[order2]

    return unique_counts, custdist


def run_query(
    tables: dict[str, cudf.DataFrame],
    comment_pattern: str = "%special%requests%",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT c_count, count(*) AS custdist
        FROM (
            SELECT c_custkey, count(o_orderkey)
            FROM customer LEFT OUTER JOIN orders
              ON c_custkey = o_custkey
             AND o_comment NOT LIKE '%special%requests%'
            GROUP BY c_custkey
        ) AS c_orders (c_custkey, c_count)
        GROUP BY c_count
        ORDER BY custdist DESC, c_count DESC;

    Description:
        TPC-H Q13. cuDF handles the string NOT LIKE filter on o_comment.
        CUDA hot path: scatter_add (order counts per customer), gather
        (per-customer c_count), histogram (frequency of c_count values).
        Three memory-bound kernel passes replace cuDF merge+groupby chains.

    Params:
        tables: dict with 'customer' and 'orders' cuDF DataFrames.
        comment_pattern: SQL LIKE pattern excluded via NOT LIKE.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    # cuDF string filter: NOT LIKE pattern -> regex
    stripped = comment_pattern.strip("%")
    regex_pattern = ".*".join(_re.escape(p) for p in stripped.split("%"))
    mask = ~df_orders["o_comment"].str.contains(regex_pattern, regex=True)
    filtered_orders = df_orders[mask]

    # Transfer to GPU tensors
    c_custkey_t = torch.as_tensor(
        df_customer["c_custkey"].to_cupy(), dtype=torch.int64
    )
    o_custkey_t = torch.as_tensor(
        filtered_orders["o_custkey"].to_cupy(), dtype=torch.int64
    )

    num_customers = int(df_customer["c_custkey"].max())

    c_count_t, custdist_t = _query_core(c_custkey_t, o_custkey_t, num_customers)

    return cudf.DataFrame({
        "c_count": c_count_t,
        "custdist": custdist_t,
    })
