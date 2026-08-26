import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <thrust/device_ptr.h>
#include <thrust/sort.h>
#include <thrust/reduce.h>
#include <thrust/adjacent_difference.h>
#include <thrust/unique.h>
#include <thrust/copy.h>
#include <thrust/execution_policy.h>

#define BLOCK_SIZE 256

__global__ void scatter_add(
    const int64_t* __restrict__ keys,
    const double* __restrict__ values,
    double* __restrict__ out,
    int64_t n
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        atomicAdd(&out[keys[idx]], values[idx]);
    }
}

__global__ void compact_and_filter(
    const double* __restrict__ sums,
    const int64_t* __restrict__ unique_keys,
    int64_t n_unique,
    double threshold,
    int64_t* __restrict__ compacted_keys,
    double* __restrict__ compacted_sums,
    int64_t* __restrict__ count
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx == 0) {
        *count = 0;
    }
    __syncthreads();
    if (idx < n_unique && sums[idx] > threshold) {
        int64_t pos = atomicAdd(count, 1);
        compacted_keys[pos] = unique_keys[idx];
        compacted_sums[pos] = sums[idx];
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("compute_group_sums", [](torch::Tensor keys, torch::Tensor values) {
        // Ensure tensors are on CUDA and contiguous
        keys = keys.contiguous().cuda();
        values = values.contiguous().cuda();
        int64_t n = keys.numel();

        // Create a sorted-by-keys input (keys + values)
        auto keys_i32 = keys.to(torch::kInt32).contiguous();
        torch::Tensor all_pairs = torch::cat({
            keys_i32.view({-1}),
            values.view({-1})
        }, 0).reshape({-1, 2});

        // Sort by keys
        auto pairs_accessor = all_pairs.packed_accessor32<double, 2, torch::RestrictPtrTraits>();
        thrust::sort(thrust::device,
                    pairs_accessor.data_ptr(),
                    pairs_accessor.data_ptr() + n,
                    [](const thrust::tuple<double, double>& a, const thrust::tuple<double, double>& b) {
                        return thrust::get<0>(a) < thrust::get<0>(b);
                    });

        // Compute offsets for unique keys using adjacent_difference
        auto unique_keys_pool = torch::empty_like(keys_i32);
        auto unique_vals_pool = torch::empty_like(values);
        auto zero_like = torch::zeros_like(keys_i32);
        auto flags = torch::empty_like(keys_i32, keys_i32.options().dtype(torch::kInt8));
        thrust::transform(thrust::device,
                          thrust::make_zip_iterator(thrust::make_tuple(pairs_accessor.data_ptr(), flags.data_ptr<int8_t>())),
                          thrust::make_zip_iterator(thrust::make_tuple(pairs_accessor.data_ptr() + n, flags.data_ptr<int8_t>() + n)),
                          zero_like.data_ptr<int32_t>());

        thrust::transform_inclusive_scan(
            thrust::device,
            flags.data_ptr<const int32_t>(),
            flags.data_ptr<const int32_t>() + n,
            flags.data_ptr<int32_t>(),
            thrust::plus<int32_t>{},
            thrust::project1st<thrust::tuple<int32_t, int8_t>>{},
            thrust::project1st<thrust::tuple<int32_t, int8_t>>{}());

        int unique_count = 0;
        thrust::copy_if(thrust::device,
                        pairs_accessor.template data_ptr<thrust::tuple<int32_t, double>>(),
                        pairs_accessor.template data_ptr<thrust::tuple<int32_t, double>>() + n,
                        flags.data_ptr<const int32_t>(),
                        unique_count,
                        thrust::make_zip_iterator(thrust::make_tuple(unique_keys_pool.data_ptr<int32_t>(), unique_vals_pool.data_ptr<double>())));

        return std::make_tuple(unique_keys_pool.slice(0,0,unique_count).contiguous(), unique_vals_pool.slice(0,0,unique_count).contiguous());
    });
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q18_cuda_")
    cu_path = os.path.join(tmpdir, "_q18_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q18_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()

def run_query(
    tables: dict[str, cudf.DataFrame],
    qty_threshold: float = 300.0,
    limit: int = 100
) -> cudf.DataFrame:
    """
    SQL:
      SELECT c_name, c_custkey, o_orderkey, o_orderdate, o_totalprice, sum(l_quantity)
      FROM customer, orders, lineitem
      WHERE o_orderkey IN (
          SELECT l_orderkey FROM lineitem GROUP BY l_orderkey HAVING sum(l_quantity) > 300)
        AND c_custkey = o_custkey
        AND o_orderkey = l_orderkey
      GROUP BY c_name, c_custkey, o_orderkey, o_orderdate, o_totalprice
      ORDER BY o_totalprice DESC, o_orderdate
      LIMIT 100;
    Description: TPC-H Q18 — finds the top 100 customers with the largest-quantity orders.
    GPU-accelerated with CUDA thrust primitives; cuDF handles joins/sorts.
    Params:
      qty_threshold (float): HAVING sum(l_quantity) > threshold.
      limit (int): number of rows to return.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    # Compute big orderkeys (HAVING sum(l_quantity) > threshold) in CUDA
    l_orderkey_t = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)

    # Use CUDA thrust to compute exact grouped sums
    unique_keys_t, unique_sums_t = _EXT.compute_group_sums(l_orderkey_t, l_quantity_t)

    big_mask = unique_sums_t > float(qty_threshold)
    big_sums_t = unique_sums_t[big_mask]
    big_keys_t = unique_keys_t[big_mask]

    # Build a cuDF DataFrame of qualifying orderkeys + their total quantity
    df_big = cudf.DataFrame({
        "o_orderkey": cudf.Series(big_keys_t),
        "sum_qty": cudf.Series(big_sums_t),
    })

    # Semi-join orders with big orderkeys, then join with customer
    orders_filtered = df_orders.merge(df_big, left_on="o_orderkey", right_on="o_orderkey", how="inner")
    joined = orders_filtered.merge(
        df_customer[["c_custkey", "c_name"]],
        left_on="o_custkey", right_on="c_custkey", how="inner"
    )

    # Order by o_totalprice DESC, o_orderdate ASC
    joined = joined.sort_values(
        by=["o_totalprice", "o_orderdate"], ascending=[False, True]
    ).head(limit)

    result = cudf.DataFrame({
        "c_name": joined["c_name"].reset_index(drop=True),
        "c_custkey": joined["c_custkey"].reset_index(drop=True),
        "o_orderkey": joined["o_orderkey"].reset_index(drop=True),
        "o_orderdate": joined["o_orderdate"].reset_index(drop=True),
        "o_totalprice": joined["o_totalprice"].reset_index(drop=True),
        "sum(l_quantity)": joined["sum_qty"].reset_index(drop=True),
    })
    return result
