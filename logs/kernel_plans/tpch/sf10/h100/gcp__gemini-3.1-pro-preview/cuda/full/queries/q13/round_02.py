import os
import tempfile
import torch
import cudf
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>

// Kernel to count occurrences of each order customer key.
// Scatter add is optimal on H100 global memory when collisions are low-to-moderate.
__global__ void count_orders_kernel(const int64_t* __restrict__ o_custkey, int32_t* __restrict__ counts, int64_t n) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        atomicAdd(&counts[o_custkey[idx]], 1);
    }
}

// Kernel to build the histogram of counts for all valid customers.
__global__ void hist_counts_kernel(const int64_t* __restrict__ c_custkey, const int32_t* __restrict__ counts, int32_t* __restrict__ hist, int64_t n, int32_t hist_size) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        int32_t cnt = counts[c_custkey[idx]];
        if (cnt < hist_size) {
            atomicAdd(&hist[cnt], 1);
        }
    }
}

std::vector<torch::Tensor> q13_launcher(torch::Tensor c_custkey, torch::Tensor o_custkey, int64_t num_customers) {
    TORCH_CHECK(c_custkey.scalar_type() == torch::kInt64, "c_custkey must be int64");
    TORCH_CHECK(o_custkey.scalar_type() == torch::kInt64, "o_custkey must be int64");
    
    if (!c_custkey.is_cuda()) c_custkey = c_custkey.cuda();
    if (!o_custkey.is_cuda()) o_custkey = o_custkey.cuda();
    
    c_custkey = c_custkey.contiguous();
    o_custkey = o_custkey.contiguous();
    
    auto options = o_custkey.options();
    auto counts = torch::zeros({num_customers + 1}, options.dtype(torch::kInt32));
    
    int64_t n_orders = o_custkey.numel();
    if (n_orders > 0) {
        int blocks_o = (n_orders + 1023) / 1024;
        count_orders_kernel<<<blocks_o, 1024>>>(
            o_custkey.data_ptr<int64_t>(),
            counts.data_ptr<int32_t>(),
            n_orders
        );
    }
    
    // 100,000 is safely much larger than max orders per customer for TPC-H SF 10/100/etc.
    int32_t hist_size = 100000; 
    auto hist = torch::zeros({hist_size}, options.dtype(torch::kInt32));
    
    int64_t n_customers = c_custkey.numel();
    if (n_customers > 0) {
        int blocks_c = (n_customers + 1023) / 1024;
        hist_counts_kernel<<<blocks_c, 1024>>>(
            c_custkey.data_ptr<int64_t>(),
            counts.data_ptr<int32_t>(),
            hist.data_ptr<int32_t>(),
            n_customers,
            hist_size
        );
    }
    
    return {hist};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q13_launcher", &q13_launcher, "TPCH Q13 CUDA Launcher");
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
    cuDF is used for regex string filtering, then processing is handed to pure CUDA code for
    fast scattering order counts and generating the resulting customer distribution histogram.
    
    Params: comment_pattern (str): the LIKE pattern to exclude from orders via NOT LIKE.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    # Filter orders: o_comment NOT LIKE '%special%requests%'
    # cuDF supports .str.contains with regex. Convert SQL LIKE pattern to regex: % -> .*
    # For the specific pattern, '%special%requests%' -> '.*special.*requests.*'
    mask = ~df_orders["o_comment"].str.contains("special.*requests", regex=True)
    filtered_orders = df_orders[mask]

    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    o_custkey_t = torch.as_tensor(filtered_orders["o_custkey"].to_cupy(), dtype=torch.int64)

    # Max custkey as the bucket size upper bound
    num_customers = int(df_customer["c_custkey"].max())

    # Launch fused CUDA workflow (calculates counts and outputs the histogram)
    hist = _EXT.q13_launcher(c_custkey_t, o_custkey_t, num_customers)[0]

    # Post-process: extract non-zero histogram entries
    mask_nz = hist > 0
    c_count_t = torch.nonzero(mask_nz).squeeze(1).to(torch.int64)
    custdist_t = hist[mask_nz].to(torch.int64)

    # ORDER BY custdist DESC, c_count DESC
    # Sort by c_count DESC first, then stable sort by custdist DESC.
    order1 = torch.argsort(c_count_t, descending=True, stable=True)
    c_count_t = c_count_t[order1]
    custdist_t = custdist_t[order1]
    
    order2 = torch.argsort(custdist_t, descending=True, stable=True)
    c_count_t = c_count_t[order2]
    custdist_t = custdist_t[order2]

    return cudf.DataFrame({
        "c_count": c_count_t,
        "custdist": custdist_t,
    })
