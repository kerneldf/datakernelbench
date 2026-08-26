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

#define BLOCK_SIZE 1024

__global__ void scatter_add_i32_kernel(
    const int32_t* __restrict__ o_custkey,
    int32_t* __restrict__ counts,
    int64_t n_orders
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; idx < n_orders; idx += stride) {
        atomicAdd(&counts[o_custkey[idx]], 1);
    }
}

__global__ void gather_i32_kernel(
    const int32_t* __restrict__ c_custkey,
    const int32_t* __restrict__ counts,
    int32_t* __restrict__ c_count,
    int64_t n_customers
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; idx < n_customers; idx += stride) {
        c_count[idx] = counts[c_custkey[idx]];
    }
}

__global__ void histogram_i32_kernel(
    const int32_t* __restrict__ c_count,
    int32_t* __restrict__ hist,
    int64_t n_customers
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; idx < n_customers; idx += stride) {
        atomicAdd(&hist[c_count[idx]], 1);
    }
}

// Fused scatter + gather
std::vector<torch::Tensor> q13_scatter_gather(
    torch::Tensor o_custkey,
    torch::Tensor c_custkey,
    int64_t num_customers
) {
    o_custkey = o_custkey.contiguous();
    c_custkey = c_custkey.contiguous();
    int64_t n_orders = o_custkey.numel();
    int64_t n_customers = c_custkey.numel();

    auto dev = o_custkey.device();
    auto counts = torch::zeros({num_customers + 1},
        torch::TensorOptions().dtype(torch::kInt32).device(dev));
    auto c_count = torch::empty({n_customers},
        torch::TensorOptions().dtype(torch::kInt32).device(dev));

    // Use 132 SMs * 2 for H100
    int max_blocks = 264;

    if (n_orders > 0) {
        int blocks = (int)min((int64_t)max_blocks, (n_orders + BLOCK_SIZE - 1) / BLOCK_SIZE);
        scatter_add_i32_kernel<<<blocks, BLOCK_SIZE>>>(
            o_custkey.data_ptr<int32_t>(),
            counts.data_ptr<int32_t>(),
            n_orders);
    }

    if (n_customers > 0) {
        int blocks = (int)min((int64_t)max_blocks, (n_customers + BLOCK_SIZE - 1) / BLOCK_SIZE);
        gather_i32_kernel<<<blocks, BLOCK_SIZE>>>(
            c_custkey.data_ptr<int32_t>(),
            counts.data_ptr<int32_t>(),
            c_count.data_ptr<int32_t>(),
            n_customers);
    }

    return {c_count};
}

torch::Tensor q13_histogram(torch::Tensor c_count, int64_t max_count) {
    c_count = c_count.contiguous();
    int64_t n = c_count.numel();
    auto hist = torch::zeros({max_count + 1},
        torch::TensorOptions().dtype(torch::kInt32).device(c_count.device()));
    if (n > 0) {
        int max_blocks = 264;
        int blocks = (int)min((int64_t)max_blocks, (n + BLOCK_SIZE - 1) / BLOCK_SIZE);
        histogram_i32_kernel<<<blocks, BLOCK_SIZE>>>(
            c_count.data_ptr<int32_t>(),
            hist.data_ptr<int32_t>(),
            n);
    }
    return hist;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("scatter_gather", &q13_scatter_gather, "Q13 scatter+gather fused (int32)");
    m.def("histogram",      &q13_histogram,      "Q13 histogram (int32)");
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
        name="q13_cuda_ext3",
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
    Fused CUDA pipeline:
    1. scatter_add: count filtered orders per customer using int32 atomics
       (counts array ~6MB for SF10, fits in H100's 50MB L2 cache).
    2. gather: read each customer's count (coalesced read).
    3. histogram: count customers per c_count value (atomics on tiny array).
    int32 keys halve memory bandwidth vs int64.
    """
    ext = _EXT

    c_custkey_i32 = c_custkey.to(torch.int32)
    o_custkey_i32 = o_custkey_filtered.to(torch.int32)

    results = ext.scatter_gather(o_custkey_i32, c_custkey_i32, int(num_customers))
    c_count = results[0]  # int32

    max_c_count = int(c_count.max().item()) if c_count.numel() > 0 else 0
    hist = ext.histogram(c_count, int(max_c_count))

    # Convert to int64 for output
    hist_i64 = hist.to(torch.int64)
    nonzero_mask = hist_i64 > 0
    unique_counts = torch.nonzero(nonzero_mask, as_tuple=False).squeeze(1)
    custdist = hist_i64[nonzero_mask]

    # ORDER BY custdist DESC, c_count DESC (stable two-pass)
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
        TPC-H Q13. cuDF handles the string NOT LIKE filter on o_comment
        via regex (correct ordered-substring matching). CUDA hot path uses
        int32 keys (halved bandwidth), grid-stride scatter_add into a counts
        array (~6MB SF10) that fits in H100's 50MB L2, then gather + histogram.

    Params:
        tables: dict with 'customer' and 'orders' cuDF DataFrames.
        comment_pattern: SQL LIKE pattern excluded via NOT LIKE.
                         Default '%special%requests%'.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    # Correct SQL LIKE -> regex: % becomes .*, escape other chars
    stripped = comment_pattern.strip("%")
    regex_pattern = ".*".join(_re.escape(p) for p in stripped.split("%"))
    # NOT LIKE: exclude rows matching the pattern
    mask = ~df_orders["o_comment"].str.contains(regex_pattern, regex=True)

    o_custkey_filtered = df_orders["o_custkey"][mask]

    c_custkey_t = torch.as_tensor(
        df_customer["c_custkey"].to_cupy(), dtype=torch.int64
    )
    o_custkey_t = torch.as_tensor(
        o_custkey_filtered.to_cupy(), dtype=torch.int64
    )

    num_customers = int(df_customer["c_custkey"].max())

    c_count_t, custdist_t = _query_core(c_custkey_t, o_custkey_t, num_customers)

    return cudf.DataFrame({
        "c_count": c_count_t,
        "custdist": custdist_t,
    })
