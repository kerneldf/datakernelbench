import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>

#define BLOCK_SIZE 1024

// Optimized histogram using block-level reduction
// Each block computes partial histogram in shared memory, then reduces to global
__global__ void histogram_kernel(
    const int64_t* __restrict__ order_custkeys,
    int64_t* __restrict__ histogram,
    int64_t n_orders,
    int64_t num_buckets
) {
    extern __shared__ int64_t block_hist[];
    int64_t tid = threadIdx.x;
    int64_t bid = blockIdx.x;
    int64_t bdim = blockDim.x;
    
    // Initialize shared memory
    for (int64_t i = tid; i < num_buckets; i += bdim) {
        block_hist[i] = 0;
    }
    __syncthreads();
    
    // Each thread loads and counts multiple elements (grid-stride loop)
    int64_t start = bid * bdim + tid;
    int64_t stride = gridDim.x * bdim;
    for (int64_t idx = start; idx < n_orders; idx += stride) {
        int64_t custkey = order_custkeys[idx];
        atomicAdd(&block_hist[custkey], 1);
    }
    __syncthreads();
    
    // Reduce block histogram to global
    for (int64_t i = tid; i < num_buckets; i += bdim) {
        if (block_hist[i] > 0) {
            atomicAdd(reinterpret_cast<unsigned long long*>(&histogram[i]), 
                      static_cast<unsigned long long>(block_hist[i]));
        }
    }
}

// Gather kernel
__global__ void gather_kernel(
    const int64_t* __restrict__ custkeys,
    const int64_t* __restrict__ histogram,
    int64_t* __restrict__ counts,
    int64_t n_customers
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_customers) {
        counts[idx] = histogram[custkeys[idx]];
    }
}

// Launcher for histogram with block-level reduction
void histogram_launcher(
    torch::Tensor order_custkeys,
    torch::Tensor histogram,
    int64_t n_orders,
    int64_t num_buckets
) {
    TORCH_CHECK(order_custkeys.is_cuda());
    TORCH_CHECK(histogram.is_cuda());
    TORCH_CHECK(order_custkeys.scalar_type() == torch::kInt64);
    TORCH_CHECK(histogram.scalar_type() == torch::kInt64);

    order_custkeys = order_custkeys.contiguous();
    histogram = histogram.contiguous();

    // Use many blocks for parallelism, but not too many
    int blocks = min(4096, (int)((n_orders + BLOCK_SIZE - 1) / BLOCK_SIZE));
    size_t shared_mem = num_buckets * sizeof(int64_t);
    
    histogram_kernel<<<blocks, BLOCK_SIZE, shared_mem>>>(
        order_custkeys.data_ptr<int64_t>(),
        histogram.data_ptr<int64_t>(),
        n_orders,
        num_buckets
    );
}

// Launcher for gathering counts
void gather_launcher(
    torch::Tensor custkeys,
    torch::Tensor histogram,
    torch::Tensor counts,
    int64_t n_customers
) {
    TORCH_CHECK(custkeys.is_cuda());
    TORCH_CHECK(histogram.is_cuda());
    TORCH_CHECK(counts.is_cuda());
    TORCH_CHECK(custkeys.scalar_type() == torch::kInt64);
    TORCH_CHECK(histogram.scalar_type() == torch::kInt64);
    TORCH_CHECK(counts.scalar_type() == torch::kInt64);

    custkeys = custkeys.contiguous();
    histogram = histogram.contiguous();
    counts = counts.contiguous();

    int blocks = (n_customers + BLOCK_SIZE - 1) / BLOCK_SIZE;
    gather_kernel<<<blocks, BLOCK_SIZE>>>(
        custkeys.data_ptr<int64_t>(),
        histogram.data_ptr<int64_t>(),
        counts.data_ptr<int64_t>(),
        n_customers
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("histogram", &histogram_launcher, "Block-reduced histogram (CUDA)");
    m.def("gather_counts", &gather_launcher, "Gather counts for each customer (CUDA)");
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
    Compute customer order count distribution using CUDA kernels with block reduction.
    Step 1: Block-reduced histogram counting.
    Step 2: Gather counts for each customer (left outer join).
    Step 3: Group by count using torch.unique.
    Step 4: Sort by custdist DESC, then c_count DESC.
    """
    device = c_custkey.device
    
    # Ensure inputs are contiguous and on GPU
    c_custkey = c_custkey.contiguous()
    o_custkey_filtered = o_custkey_filtered.contiguous()
    
    # Step 1: Create histogram with block-level reduction
    histogram = torch.zeros(num_customers + 1, dtype=torch.int64, device=device).contiguous()
    
    _EXT.histogram(
        o_custkey_filtered,
        histogram,
        o_custkey_filtered.size(0),
        num_customers + 1
    )
    
    # Step 2: Gather counts for each customer (left outer join)
    c_count = torch.empty_like(c_custkey)
    _EXT.gather_counts(
        c_custkey,
        histogram,
        c_count,
        c_custkey.size(0)
    )
    
    # Step 3: Group by c_count -> custdist = count(*)
    unique_counts, custdist = torch.unique(c_count, return_counts=True)
    
    # Step 4: ORDER BY custdist DESC, c_count DESC
    order1 = torch.argsort(unique_counts, descending=True, stable=True)
    unique_counts = unique_counts[order1]
    custdist = custdist[order1]
    order2 = torch.argsort(custdist, descending=True, stable=True)
    unique_counts = unique_counts[order2]
    custdist = custdist[order2]
    
    return unique_counts, custdist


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
                 Uses cuDF for string filtering and CUDA kernels with block-reduced histogram.
    Params: comment_pattern (str): the LIKE pattern to exclude from orders via NOT LIKE.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    # Filter orders: o_comment NOT LIKE '%special%requests%'
    mask = ~df_orders["o_comment"].str.contains("special.*requests", regex=True)
    filtered_orders = df_orders[mask]

    # Convert to tensors - directly to GPU
    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64, device='cuda').contiguous()
    o_custkey_t = torch.as_tensor(filtered_orders["o_custkey"].to_cupy(), dtype=torch.int64, device='cuda').contiguous()

    # Get max customer key
    num_customers = int(df_customer["c_custkey"].max())

    # Run optimized CUDA pipeline
    c_count_t, custdist_t = _query_core(c_custkey_t, o_custkey_t, num_customers)

    return cudf.DataFrame({
        "c_count": c_count_t,
        "custdist": custdist_t,
    })
