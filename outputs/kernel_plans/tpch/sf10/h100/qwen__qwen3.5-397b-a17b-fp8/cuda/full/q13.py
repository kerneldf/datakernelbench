import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <thrust/sort.h>
#include <thrust/reduce.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/constant_iterator.h>

std::vector<torch::Tensor> q13_launcher(torch::Tensor o_custkey, int64_t num_customers) {
    // o_custkey: int64, CUDA, contiguous
    // num_customers: scalar (unused in kernel logic, passed for API compatibility)
    // Returns tensor of order counts for each unique customer found in o_custkey.
    // Caller must account for customers with 0 orders.

    int64_t n = o_custkey.numel();
    auto options = o_custkey.options();

    if (n == 0) {
        return {torch::empty({0}, options)};
    }

    // Ensure contiguous and on CUDA
    if (!o_custkey.is_cuda()) {
        o_custkey = o_custkey.cuda();
    }
    o_custkey = o_custkey.contiguous();

    // Sort in-place to group identical custkeys
    auto key_ptr = thrust::device_ptr<int64_t>(o_custkey.data_ptr<int64_t>());
    thrust::sort(thrust::device, key_ptr, key_ptr + n);

    // Prepare output buffer for counts (max size n)
    auto counts_tensor = torch::empty({n}, options);
    auto val_ptr = thrust::device_ptr<int64_t>(counts_tensor.data_ptr<int64_t>());

    // Reduce by key: count occurrences of each unique custkey
    // We use constant_iterator(1) as values to sum, effectively counting.
    // Keys output to o_custkey (compacted unique keys), we ignore them.
    auto new_end = thrust::reduce_by_key(
        thrust::device,
        key_ptr, key_ptr + n,
        thrust::make_constant_iterator<int64_t>(1),
        key_ptr, 
        val_ptr
    );

    int64_t num_unique = new_end.second - val_ptr;

    // Slice to actual size
    auto counts_out = counts_tensor.narrow(0, 0, num_unique);

    return {counts_out};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q13_launcher", &q13_launcher, "TPC-H Q13 Customer Distribution (CUDA)");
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

def _query_core(
    c_custkey: torch.Tensor,
    o_custkey_filtered: torch.Tensor,
    num_customers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Computes customer order count distribution.
    Uses CUDA Thrust for high-performance sorting and reduction of order keys (replaces scatter_add).
    Falls back to PyTorch for final aggregation and sorting (small result set).
    """
    # o_custkey_filtered must be int64, CUDA, contiguous
    if not o_custkey_filtered.is_cuda:
        o_custkey_filtered = o_custkey_filtered.cuda()
    if not o_custkey_filtered.is_contiguous():
        o_custkey_filtered = o_custkey_filtered.contiguous()
        
    # Launcher returns tensor of counts for unique customers in orders
    counts_list = _EXT.q13_launcher(o_custkey_filtered, num_customers)
    positive_counts = counts_list[0]
    
    # Calculate number of customers with 0 orders
    num_positive = positive_counts.numel()
    num_zeros = num_customers - num_positive
    
    # Create tensor of zeros for customers with no orders
    if num_zeros > 0:
        zeros = torch.zeros(num_zeros, dtype=positive_counts.dtype, device=positive_counts.device)
        all_counts = torch.cat([positive_counts, zeros])
    else:
        all_counts = positive_counts
        
    # Group by c_count -> custdist = count(*)
    unique_counts, custdist = torch.unique(all_counts, return_counts=True)
    
    # ORDER BY custdist DESC, c_count DESC
    # Sort by c_count DESC first (secondary key)
    order1 = torch.argsort(unique_counts, descending=True, stable=True)
    unique_counts = unique_counts[order1]
    custdist = custdist[order1]
    # Then stable sort by custdist DESC (primary key)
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
                 Optimized with CUDA Thrust sort-reduce for order counting (replaces scatter_add).
                 cuDF handles string filtering; CUDA handles heavy integer aggregation.
    Params: comment_pattern (str): the LIKE pattern to exclude from orders via NOT LIKE.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    # Filter orders: o_comment NOT LIKE '%special%requests%'
    # Convert SQL LIKE pattern to regex: % -> .*
    regex_pattern = comment_pattern.replace("%", ".*")
    mask = ~df_orders["o_comment"].str.contains(regex_pattern, regex=True)
    filtered_orders = df_orders[mask]

    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    o_custkey_t = torch.as_tensor(filtered_orders["o_custkey"].to_cupy(), dtype=torch.int64)

    num_customers = int(df_customer["c_custkey"].max())

    c_count_t, custdist_t = _query_core(c_custkey_t, o_custkey_t, num_customers)

    return cudf.DataFrame({
        "c_count": c_count_t,
        "custdist": custdist_t,
    })
