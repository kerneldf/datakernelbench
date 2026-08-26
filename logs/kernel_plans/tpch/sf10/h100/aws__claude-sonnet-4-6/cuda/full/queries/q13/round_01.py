import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cstdint>

// -----------------------------------------------------------------------
// Q13 CUDA kernels
// -----------------------------------------------------------------------
// Kernel 1: scatter_add - count filtered orders per customer
// Each thread handles one order row; atomicAdd to per-customer counter.
// Using block-level approach with shared memory for reducing contention.
// -----------------------------------------------------------------------

#define BLOCK_SIZE 1024

// scatter_add kernel: for each order, atomicAdd 1 to counts[custkey]
__global__ void scatter_add_kernel(
    const int64_t* __restrict__ o_custkey,
    int64_t* __restrict__ counts,
    int64_t n_orders
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_orders) {
        int64_t ck = o_custkey[idx];
        atomicAdd((unsigned long long*)&counts[ck], (unsigned long long)1ULL);
    }
}

// Kernel 2: gather c_count for each customer
// c_count[i] = counts[c_custkey[i]]
__global__ void gather_kernel(
    const int64_t* __restrict__ c_custkey,
    const int64_t* __restrict__ counts,
    int64_t* __restrict__ c_count,
    int64_t n_customers
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_customers) {
        int64_t ck = c_custkey[idx];
        c_count[idx] = counts[ck];
    }
}

// Kernel 3: histogram over c_count values
// We need count of each distinct c_count value.
// Step 1: find max c_count value (done on host with torch.max)
// Step 2: histogram kernel - each thread atomicAdds to hist[c_count[i]]
__global__ void histogram_kernel(
    const int64_t* __restrict__ c_count,
    int64_t* __restrict__ hist,
    int64_t n_customers,
    int64_t max_count
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_customers) {
        int64_t v = c_count[idx];
        if (v >= 0 && v <= max_count) {
            atomicAdd((unsigned long long*)&hist[v], (unsigned long long)1ULL);
        }
    }
}

// -----------------------------------------------------------------------
// Launchers exposed to Python
// -----------------------------------------------------------------------

// scatter_add: count filtered orders per customer
// Returns counts tensor of shape [num_customers+1]
torch::Tensor q13_scatter_add(
    torch::Tensor o_custkey,
    int64_t num_customers
) {
    TORCH_CHECK(o_custkey.dtype() == torch::kInt64, "o_custkey must be int64");
    TORCH_CHECK(o_custkey.is_cuda(), "o_custkey must be on CUDA");
    o_custkey = o_custkey.contiguous();

    int64_t n_orders = o_custkey.numel();
    // allocate zero-initialized counts
    auto counts = torch::zeros({num_customers + 1}, 
                                torch::TensorOptions().dtype(torch::kInt64).device(o_custkey.device()));

    if (n_orders > 0) {
        int blocks = (int)((n_orders + BLOCK_SIZE - 1) / BLOCK_SIZE);
        scatter_add_kernel<<<blocks, BLOCK_SIZE>>>(
            o_custkey.data_ptr<int64_t>(),
            counts.data_ptr<int64_t>(),
            n_orders
        );
    }
    return counts;
}

// gather: for each customer, get their order count
torch::Tensor q13_gather(
    torch::Tensor c_custkey,
    torch::Tensor counts
) {
    TORCH_CHECK(c_custkey.dtype() == torch::kInt64, "c_custkey must be int64");
    TORCH_CHECK(counts.dtype() == torch::kInt64, "counts must be int64");
    TORCH_CHECK(c_custkey.is_cuda(), "c_custkey must be on CUDA");
    TORCH_CHECK(counts.is_cuda(), "counts must be on CUDA");
    c_custkey = c_custkey.contiguous();
    counts = counts.contiguous();

    int64_t n_customers = c_custkey.numel();
    auto c_count = torch::empty({n_customers},
                                 torch::TensorOptions().dtype(torch::kInt64).device(c_custkey.device()));

    if (n_customers > 0) {
        int blocks = (int)((n_customers + BLOCK_SIZE - 1) / BLOCK_SIZE);
        gather_kernel<<<blocks, BLOCK_SIZE>>>(
            c_custkey.data_ptr<int64_t>(),
            counts.data_ptr<int64_t>(),
            c_count.data_ptr<int64_t>(),
            n_customers
        );
    }
    return c_count;
}

// histogram: count how many customers have each c_count value
// Returns hist tensor of shape [max_count+1]
torch::Tensor q13_histogram(
    torch::Tensor c_count,
    int64_t max_count
) {
    TORCH_CHECK(c_count.dtype() == torch::kInt64, "c_count must be int64");
    TORCH_CHECK(c_count.is_cuda(), "c_count must be on CUDA");
    c_count = c_count.contiguous();

    int64_t n_customers = c_count.numel();
    auto hist = torch::zeros({max_count + 1},
                              torch::TensorOptions().dtype(torch::kInt64).device(c_count.device()));

    if (n_customers > 0) {
        int blocks = (int)((n_customers + BLOCK_SIZE - 1) / BLOCK_SIZE);
        histogram_kernel<<<blocks, BLOCK_SIZE>>>(
            c_count.data_ptr<int64_t>(),
            hist.data_ptr<int64_t>(),
            n_customers,
            max_count
        );
    }
    return hist;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("scatter_add", &q13_scatter_add, "Q13: scatter add orders to customer counts");
    m.def("gather",      &q13_gather,      "Q13: gather customer order counts");
    m.def("histogram",   &q13_histogram,   "Q13: histogram of c_count values");
}
'''


def _load_cuda() -> object:
    """Compile the Q13 CUDA extension once at import time."""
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
        verbose=False,
    )


_EXT = _load_cuda()


def _query_core(
    c_custkey: torch.Tensor,
    o_custkey_filtered: torch.Tensor,
    num_customers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Core Q13 aggregation using fused CUDA kernels.

    What runs where:
    - CUDA kernel 1 (scatter_add): counts filtered orders per customer key
      into a dense histogram of size [num_customers+1]. Memory-bound write.
    - CUDA kernel 2 (gather): for each customer, reads their count from
      the dense histogram. Fully coalesced read.
    - CUDA kernel 3 (histogram): builds frequency histogram of c_count values
      (how many customers have 0 orders, 1 order, etc.). Memory-bound.
    - Final sort: torch.argsort on the (small) unique-counts array.

    Why faster:
    - Three fused kernel launches replace multiple cuDF merge/groupby passes.
    - scatter_add uses atomicAdd per thread (collision rate low since customers
      are well-distributed across the hash space).
    - No temporary DataFrames or Python-level loops in the hot path.
    """
    device = c_custkey.device

    # Step 1: count filtered orders per customer via scatter atomic add
    counts = _EXT.scatter_add(o_custkey_filtered, int(num_customers))

    # Step 2: gather c_count for each customer (LEFT OUTER JOIN: missing => 0)
    c_count = _EXT.gather(c_custkey, counts)

    # Step 3: histogram over c_count values -> custdist
    max_c_count = int(c_count.max().item()) if c_count.numel() > 0 else 0
    hist = _EXT.histogram(c_count, int(max_c_count))  # shape [max_c_count+1]

    # Extract non-zero entries (c_count values that have at least 1 customer)
    # Include c_count=0 (customers with no orders)
    nonzero_mask = hist > 0
    unique_counts = torch.nonzero(nonzero_mask, as_tuple=False).squeeze(1)  # int64 indices
    custdist = hist[nonzero_mask]

    # Step 4: ORDER BY custdist DESC, c_count DESC
    # Two-pass stable sort (sort by secondary key first, then primary)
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
        TPC-H Q13 - Customer distribution based on number of non-special-request orders.

        cuDF path: string filter on o_comment (NOT LIKE pattern) — this is unavoidable
        since regex matching on GPU strings is best handled by cuDF.

        CUDA hot path:
          1. scatter_add kernel: atomically accumulates per-customer order counts
             into a dense array of size num_customers+1 — one pass over filtered orders.
          2. gather kernel: maps each customer to their order count — one pass over customers.
          3. histogram kernel: builds frequency counts of c_count values — one pass over customers.
          All three kernels are memory-bound; they use coalesced access and minimize
          HBM round-trips compared to cuDF merge+groupby chains.

    Params:
        tables: dict with 'customer' and 'orders' cuDF DataFrames.
        comment_pattern: SQL LIKE pattern to exclude from orders via NOT LIKE.
                         Default is '%special%requests%'.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    # ----------------------------------------------------------------
    # cuDF string filter: o_comment NOT LIKE '%special%requests%'
    # Convert SQL LIKE pattern (% wildcards) to regex pattern
    # ----------------------------------------------------------------
    # Strip leading/trailing % and replace internal % with .*
    import re as _re
    stripped = comment_pattern.strip("%")
    regex_pattern = ".*".join(_re.escape(part) for part in stripped.split("%"))
    mask = ~df_orders["o_comment"].str.contains(regex_pattern, regex=True)
    filtered_orders = df_orders[mask]

    # ----------------------------------------------------------------
    # Transfer to GPU tensors
    # ----------------------------------------------------------------
    c_custkey_t = torch.as_tensor(
        df_customer["c_custkey"].to_cupy(), dtype=torch.int64
    )
    o_custkey_t = torch.as_tensor(
        filtered_orders["o_custkey"].to_cupy(), dtype=torch.int64
    )

    num_customers = int(df_customer["c_custkey"].max())

    # ----------------------------------------------------------------
    # CUDA hot path: scatter -> gather -> histogram -> sort
    # ----------------------------------------------------------------
    c_count_t, custdist_t = _query_core(c_custkey_t, o_custkey_t, num_customers)

    return cudf.DataFrame({
        "c_count": c_count_t,
        "custdist": custdist_t,
    })
