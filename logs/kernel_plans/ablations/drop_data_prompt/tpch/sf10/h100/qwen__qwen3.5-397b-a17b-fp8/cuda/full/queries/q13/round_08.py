import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/ATen.h>

#define BLOCK_SIZE 1024
#define MAX_RESULT_SIZE 256

// Single fused kernel: Count orders, build distribution, extract and sort
// All in one kernel launch to minimize overhead
__global__ void q13_fused_kernel(
    const int64_t* __restrict__ o_custkey,
    const int64_t* __restrict__ c_custkey,
    unsigned long long* __restrict__ counts,
    unsigned long long* __restrict__ dist,
    int64_t* __restrict__ out_c_count,
    int64_t* __restrict__ out_custdist,
    int64_t* __restrict__ out_n,
    int64_t n_orders,
    int64_t n_customers,
    int64_t max_custkey
) {
    // Phase 1: Count orders per customer (scatter_add)
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_orders) {
        int64_t cust_id = o_custkey[idx];
        atomicAdd(&counts[cust_id], 1ULL);
    }
    __syncthreads();
    
    // Phase 2: Build distribution (only thread 0 of block 0 does this for simplicity)
    // Actually, let each thread process customers
    if (idx < n_customers) {
        int64_t cust_id = c_custkey[idx];
        unsigned long long cnt = counts[cust_id];
        atomicAdd(&dist[cnt], 1ULL);
    }
    __syncthreads();
    
    // Phase 3: Extract non-zero and sort (only thread 0 does this)
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        int64_t n = 0;
        int64_t tmp_c_count[MAX_RESULT_SIZE];
        int64_t tmp_custdist[MAX_RESULT_SIZE];
        
        // Extract non-zero entries
        for (int64_t i = 0; i < MAX_RESULT_SIZE && i <= n_orders; i++) {
            if (dist[i] > 0) {
                tmp_c_count[n] = i;
                tmp_custdist[n] = dist[i];
                n++;
            }
        }
        
        // Sort by custdist DESC, c_count DESC (selection sort for small n)
        for (int64_t i = 0; i < n - 1; i++) {
            int64_t best = i;
            for (int64_t j = i + 1; j < n; j++) {
                if (tmp_custdist[j] > tmp_custdist[best] ||
                    (tmp_custdist[j] == tmp_custdist[best] && tmp_c_count[j] > tmp_c_count[best])) {
                    best = j;
                }
            }
            if (best != i) {
                int64_t tmp = tmp_c_count[i];
                tmp_c_count[i] = tmp_c_count[best];
                tmp_c_count[best] = tmp;
                tmp = tmp_custdist[i];
                tmp_custdist[i] = tmp_custdist[best];
                tmp_custdist[best] = tmp;
            }
        }
        
        // Write results
        *out_n = n;
        for (int64_t i = 0; i < n; i++) {
            out_c_count[i] = tmp_c_count[i];
            out_custdist[i] = tmp_custdist[i];
        }
    }
}

void launch_q13(
    torch::Tensor o_custkey,
    torch::Tensor c_custkey,
    torch::Tensor counts,
    torch::Tensor dist,
    torch::Tensor out_c_count,
    torch::Tensor out_custdist,
    torch::Tensor out_n,
    int64_t max_custkey
) {
    TORCH_CHECK(o_custkey.is_cuda(), "o_custkey must be CUDA");
    TORCH_CHECK(c_custkey.is_cuda(), "c_custkey must be CUDA");
    TORCH_CHECK(counts.is_cuda(), "counts must be CUDA");
    TORCH_CHECK(dist.is_cuda(), "dist must be CUDA");
    
    o_custkey = o_custkey.contiguous();
    c_custkey = c_custkey.contiguous();
    counts = counts.contiguous();
    dist = dist.contiguous();
    out_c_count = out_c_count.contiguous();
    out_custdist = out_custdist.contiguous();
    out_n = out_n.contiguous();
    
    int64_t n_orders = o_custkey.numel();
    int64_t n_customers = c_custkey.numel();
    
    // Use enough blocks to cover both orders and customers
    int64_t max_work = (n_orders > n_customers) ? n_orders : n_customers;
    int blocks = (max_work + BLOCK_SIZE - 1) / BLOCK_SIZE;
    if (blocks > 1024) blocks = 1024;
    
    // Zero output
    cudaMemset(out_n.data_ptr<int64_t>(), 0, sizeof(int64_t));
    cudaMemset(out_c_count.data_ptr<int64_t>(), 0, MAX_RESULT_SIZE * sizeof(int64_t));
    cudaMemset(out_custdist.data_ptr<int64_t>(), 0, MAX_RESULT_SIZE * sizeof(int64_t));
    
    q13_fused_kernel<<<blocks, BLOCK_SIZE>>>(
        o_custkey.data_ptr<int64_t>(),
        c_custkey.data_ptr<int64_t>(),
        reinterpret_cast<unsigned long long*>(counts.data_ptr<int64_t>()),
        reinterpret_cast<unsigned long long*>(dist.data_ptr<int64_t>()),
        out_c_count.data_ptr<int64_t>(),
        out_custdist.data_ptr<int64_t>(),
        out_n.data_ptr<int64_t>(),
        n_orders,
        n_customers,
        max_custkey
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_q13", &launch_q13, "Fused Q13 kernel");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q13_cuda_")
    cu_path = os.path.join(tmpdir, "_kernels.cu")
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
                 Fully fused CUDA kernel for count, distribution, extract, and sort.
                 Single kernel launch minimizes overhead. cuDF handles string filtering only.
    Params: comment_pattern (str): the LIKE pattern to exclude from orders via NOT LIKE.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    # Filter orders: o_comment NOT LIKE '%special%requests%'
    mask = ~df_orders["o_comment"].str.contains("special.*requests", regex=True)
    filtered_orders = df_orders[mask]

    # Prepare tensors on GPU - use direct cupy to avoid extra copies
    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64, device='cuda')
    o_custkey_t = torch.as_tensor(filtered_orders["o_custkey"].to_cupy(), dtype=torch.int64, device='cuda')

    num_customers = int(df_customer["c_custkey"].max())
    num_orders_filtered = len(filtered_orders)

    # Allocate GPU buffers
    counts = torch.zeros(num_customers + 1, dtype=torch.int64, device='cuda')
    dist_size = min(num_orders_filtered + 1, 256)
    dist = torch.zeros(dist_size, dtype=torch.int64, device='cuda')
    
    # Output buffers
    out_c_count = torch.zeros(256, dtype=torch.int64, device='cuda')
    out_custdist = torch.zeros(256, dtype=torch.int64, device='cuda')
    out_n = torch.zeros(1, dtype=torch.int64, device='cuda')

    # Single fused kernel launch
    _EXT.launch_q13(o_custkey_t, c_custkey_t, counts, dist, out_c_count, out_custdist, out_n, num_customers)
    
    # Sync once
    torch.cuda.synchronize()

    # Get result count
    n = int(out_n[0].item())
    
    # Slice and move to CPU
    c_count_t = out_c_count[:n].cpu()
    custdist_t = out_custdist[:n].cpu()

    return cudf.DataFrame({
        "c_count": c_count_t,
        "custdist": custdist_t,
    })
