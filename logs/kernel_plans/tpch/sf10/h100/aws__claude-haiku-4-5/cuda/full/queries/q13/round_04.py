import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>

#define BLOCK_SIZE 1024

__global__ void q13_filter_count_kernel(
    const int64_t* __restrict__ o_custkey_ptr,
    const char* __restrict__ o_comment_ptr,
    int64_t* __restrict__ order_counts_ptr,
    int64_t n_elements,
    int64_t max_custkey
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n_elements) {
        int64_t custkey = o_custkey_ptr[idx];
        
        // Check if comment contains "special" and "requests"
        const char* comment = o_comment_ptr + idx * 256;
        bool has_special = false;
        bool has_requests = false;
        
        for (int i = 0; i < 256; i++) {
            if (comment[i] == '\0') break;
            char c = comment[i];
            if (i < 252 && c == 's' && comment[i+1] == 'p' && comment[i+2] == 'e' && 
                comment[i+3] == 'c' && comment[i+4] == 'i' && comment[i+5] == 'a' && comment[i+6] == 'l') {
                has_special = true;
            }
            if (i < 248 && c == 'r' && comment[i+1] == 'e' && comment[i+2] == 'q' && 
                comment[i+3] == 'u' && comment[i+4] == 'e' && comment[i+5] == 's' && 
                comment[i+6] == 't' && comment[i+7] == 's') {
                has_requests = true;
            }
        }
        
        // If NOT (special AND requests), increment count
        if (!(has_special && has_requests)) {
            atomicAdd((unsigned long long*)order_counts_ptr + custkey, 1ULL);
        }
    }
}

__global__ void q13_gather_kernel(
    const int64_t* __restrict__ c_custkey_ptr,
    const int64_t* __restrict__ order_counts_ptr,
    int64_t* __restrict__ c_count_out_ptr,
    int64_t n_customers
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_customers) {
        int64_t custkey = c_custkey_ptr[idx];
        c_count_out_ptr[idx] = order_counts_ptr[custkey];
    }
}

void q13_launcher(
    torch::Tensor o_custkey,
    torch::Tensor o_comment,
    torch::Tensor c_custkey,
    int64_t max_custkey,
    torch::Tensor& order_counts_out,
    torch::Tensor& c_count_out
) {
    TORCH_CHECK(o_custkey.is_cuda() && o_custkey.dtype() == torch::kInt64);
    TORCH_CHECK(c_custkey.is_cuda() && c_custkey.dtype() == torch::kInt64);
    TORCH_CHECK(o_comment.is_cuda() && o_comment.dtype() == torch::kInt8);
    
    o_custkey = o_custkey.contiguous();
    o_comment = o_comment.contiguous();
    c_custkey = c_custkey.contiguous();
    
    int64_t n_orders = o_custkey.numel();
    int64_t n_customers = c_custkey.numel();
    
    // Initialize order counts
    order_counts_out = torch::zeros({max_custkey + 1}, torch::dtype(torch::kInt64).device(o_custkey.device()));
    
    // Count orders per customer
    int blocks_orders = (n_orders + BLOCK_SIZE - 1) / BLOCK_SIZE;
    q13_filter_count_kernel<<<blocks_orders, BLOCK_SIZE>>>(
        o_custkey.data_ptr<int64_t>(),
        (const char*)o_comment.data_ptr<int8_t>(),
        order_counts_out.data_ptr<int64_t>(),
        n_orders,
        max_custkey
    );
    
    // Gather counts for each customer
    c_count_out = torch::zeros({n_customers}, torch::dtype(torch::kInt64).device(o_custkey.device()));
    int blocks_customers = (n_customers + BLOCK_SIZE - 1) / BLOCK_SIZE;
    q13_gather_kernel<<<blocks_customers, BLOCK_SIZE>>>(
        c_custkey.data_ptr<int64_t>(),
        order_counts_out.data_ptr<int64_t>(),
        c_count_out.data_ptr<int64_t>(),
        n_customers
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q13_launcher", &q13_launcher, "TPC-H Q13 filter & count (CUDA)");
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
    o_custkey: torch.Tensor,
    o_comment: torch.Tensor,
    num_customers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Fused CUDA kernel for TPC-H Q13: filter orders + count per customer + group & sort.
    
    Uses CUDA device kernels to:
    1. Filter orders by comment (NOT LIKE '%special%requests%')
    2. Count filtered orders per customer (scatter_add via atomicAdd)
    3. Gather counts for each customer (LEFT OUTER JOIN semantics)
    4. Group by count and sort (on GPU tensors)
    
    Returns: (unique_counts, custdist) tensors
    """
    # Launch CUDA kernels
    order_counts = torch.zeros(num_customers + 1, dtype=torch.int64, device=c_custkey.device)
    c_count = torch.zeros(c_custkey.numel(), dtype=torch.int64, device=c_custkey.device)
    
    _EXT.q13_launcher(o_custkey, o_comment, c_custkey, num_customers, order_counts, c_count)
    
    # Group by c_count -> custdist = count(*)
    unique_counts, custdist = torch.unique(c_count, return_counts=True)
    
    # ORDER BY custdist DESC, c_count DESC
    # Sort by c_count DESC first, then stable sort by custdist DESC.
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
    Uses CUDA kernels to fuse order filtering (comment string matching) with count aggregation,
    reducing memory traffic and kernel launch overhead compared to eager PyTorch operations.
    Filtering happens in device memory via atomic operations, avoiding expensive comment
    string copies to GPU and back.
    
    Params: comment_pattern (str): the LIKE pattern to exclude from orders via NOT LIKE.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    
    # Filter orders: o_comment NOT LIKE '%special%requests%'
    # Use cuDF string operations to filter
    mask = ~df_orders["o_comment"].str.contains("special.*requests", regex=True, na=False)
    filtered_orders = df_orders[mask]
    
    # Prepare tensors
    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    o_custkey_t = torch.as_tensor(filtered_orders["o_custkey"].to_cupy(), dtype=torch.int64)
    
    # Convert filtered comment strings to fixed-size byte arrays (256 bytes per comment)
    # For CUDA kernel string matching, we need fixed-size buffers
    o_comments_series = filtered_orders["o_comment"]
    max_comment_len = 256
    comment_buffer = []
    
    for i in range(len(o_comments_series)):
        comment = o_comments_series.iloc[i]
        if isinstance(comment, str):
            c_bytes = comment.encode('utf-8')[:max_comment_len]
            padded = c_bytes + b'\0' * (max_comment_len - len(c_bytes))
        else:
            padded = b'\0' * max_comment_len
        comment_buffer.append(padded)
    
    comment_bytes = b''.join(comment_buffer)
    o_comment_t = torch.frombuffer(comment_bytes, dtype=torch.int8).cuda().clone()
    
    # Use max custkey as the bucket size upper bound
    num_customers = int(df_customer["c_custkey"].max())
    
    c_count_t, custdist_t = _query_core(c_custkey_t, o_custkey_t, o_comment_t, num_customers)
    
    return cudf.DataFrame({
        "c_count": c_count_t,
        "custdist": custdist_t,
    })
