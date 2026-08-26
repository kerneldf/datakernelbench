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

std::vector<torch::Tensor> q13_launcher(
    torch::Tensor c_custkey,
    torch::Tensor o_custkey,
    int64_t num_customers
) {
    TORCH_CHECK(c_custkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(o_custkey.scalar_type() == torch::kInt64);
    
    if (!c_custkey.is_cuda()) c_custkey = c_custkey.cuda();
    if (!o_custkey.is_cuda()) o_custkey = o_custkey.cuda();
    c_custkey = c_custkey.contiguous();
    o_custkey = o_custkey.contiguous();
    
    int64_t n_customers = c_custkey.numel();
    int64_t n_orders = o_custkey.numel();
    
    auto options = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);
    
    if (n_orders == 0) {
        // No orders - all customers have 0 orders
        auto unique_counts = torch::tensor({0}, options);
        auto custdist = torch::tensor({n_customers}, options);
        return {unique_counts, custdist};
    }
    
    // Sort order custkeys to group identical keys
    auto o_custkey_sorted = o_custkey.clone();
    auto key_ptr = thrust::device_ptr<int64_t>(o_custkey_sorted.data_ptr<int64_t>());
    thrust::sort(thrust::device, key_ptr, key_ptr + n_orders);
    
    // Count occurrences of each unique customer key using reduce_by_key
    auto counts_tensor = torch::empty({n_orders}, options);
    auto unique_keys_tensor = torch::empty({n_orders}, options);
    
    auto keys_out_ptr = thrust::device_ptr<int64_t>(unique_keys_tensor.data_ptr<int64_t>());
    auto counts_out_ptr = thrust::device_ptr<int64_t>(counts_tensor.data_ptr<int64_t>());
    
    auto new_end = thrust::reduce_by_key(
        thrust::device,
        key_ptr, key_ptr + n_orders,
        thrust::make_constant_iterator<int64_t>(1),
        keys_out_ptr,
        counts_out_ptr
    );
    
    int64_t num_unique_customers_with_orders = new_end.second - counts_out_ptr;
    
    if (num_unique_customers_with_orders == 0) {
        auto unique_counts = torch::tensor({0}, options);
        auto custdist = torch::tensor({n_customers}, options);
        return {unique_counts, custdist};
    }
    
    // Slice to actual unique count
    auto positive_counts = counts_tensor.narrow(0, 0, num_unique_customers_with_orders);
    
    // Calculate customers with 0 orders
    int64_t num_zeros = num_customers - num_unique_customers_with_orders;
    
    // Concatenate positive counts with zeros for customers without orders
    torch::Tensor all_counts;
    if (num_zeros > 0) {
        auto zeros = torch::zeros({num_zeros}, options);
        all_counts = torch::cat({positive_counts, zeros});
    } else {
        all_counts = positive_counts;
    }
    
    // Now compute distribution: group by count value and count frequencies
    // Sort all_counts to group identical count values
    auto sort_result = all_counts.sort();
    auto all_counts_sorted = std::get<0>(sort_result);
    int64_t n_all = all_counts_sorted.numel();
    
    // Reduce by key to get (count_value, frequency) pairs
    auto dist_counts = torch::empty({n_all}, options);
    auto dist_keys = torch::empty({n_all}, options);
    
    auto sorted_ptr = thrust::device_ptr<int64_t>(all_counts_sorted.data_ptr<int64_t>());
    auto dist_keys_ptr = thrust::device_ptr<int64_t>(dist_keys.data_ptr<int64_t>());
    auto dist_counts_ptr = thrust::device_ptr<int64_t>(dist_counts.data_ptr<int64_t>());
    
    auto dist_end = thrust::reduce_by_key(
        thrust::device,
        sorted_ptr, sorted_ptr + n_all,
        thrust::make_constant_iterator<int64_t>(1),
        dist_keys_ptr,
        dist_counts_ptr
    );
    
    int64_t num_distinct = dist_end.second - dist_counts_ptr;
    
    auto unique_counts_out = dist_keys.narrow(0, 0, num_distinct);
    auto custdist_out = dist_counts.narrow(0, 0, num_distinct);
    
    return {unique_counts_out, custdist_out};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q13_launcher", &q13_launcher, "TPC-H Q13 Customer Distribution (CUDA Thrust)");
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
    Computes customer order count distribution using CUDA Thrust.
    Uses sort + reduce_by_key pattern which is highly optimized for GROUP BY operations.
    This replaces PyTorch scatter_add + unique with a single fused GPU pass.
    """
    if not c_custkey.is_cuda:
        c_custkey = c_custkey.cuda()
    if not o_custkey_filtered.is_cuda:
        o_custkey_filtered = o_custkey_filtered.cuda()
    if not c_custkey.is_contiguous():
        c_custkey = c_custkey.contiguous()
    if not o_custkey_filtered.is_contiguous():
        o_custkey_filtered = o_custkey_filtered.contiguous()
    
    unique_counts, custdist = _EXT.q13_launcher(c_custkey, o_custkey_filtered, num_customers)
    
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
                 Optimized with CUDA Thrust sort + reduce_by_key for efficient GROUP BY.
                 cuDF handles string filtering; CUDA Thrust handles integer aggregation.
    Params: comment_pattern (str): the LIKE pattern to exclude from orders via NOT LIKE.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    # Filter orders: o_comment NOT LIKE '%special%requests%'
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
