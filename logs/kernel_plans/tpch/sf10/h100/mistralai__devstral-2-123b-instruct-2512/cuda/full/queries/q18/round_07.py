import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <vector>

#define BLOCK_SIZE 256

__global__ void group_sum_kernel(
    const int64_t* __restrict__ orderkey_ptr,
    const double* __restrict__ quantity_ptr,
    double* __restrict__ sums_ptr,
    int64_t* __restrict__ keys_ptr,
    int64_t n_elements
) {
    __shared__ double shared_sums[BLOCK_SIZE];
    __shared__ int64_t shared_keys[BLOCK_SIZE];
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    double sum = 0.0;
    int64_t key = -1;
    if (idx < n_elements) {
        key = orderkey_ptr[idx];
        sum = quantity_ptr[idx];
        for (int64_t i = idx + blockDim.x; i < n_elements; i += blockDim.x * gridDim.x) {
            int64_t next_key = orderkey_ptr[i];
            if (next_key == key) {
                sum += quantity_ptr[i];
            } else {
                atomicAdd(&sums_ptr[next_key], sum);
                sum = quantity_ptr[i];
                key = next_key;
            }
        }
    }
    // Block reduction to minimize atomic contention
    shared_sums[threadIdx.x] = sum;
    shared_keys[threadIdx.x] = key;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s && shared_keys[threadIdx.x] == shared_keys[threadIdx.x + s]) {
            shared_sums[threadIdx.x] += shared_sums[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0 && key != -1) {
        atomicAdd(&sums_ptr[key], shared_sums[0]);
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("group_sum_launcher", [](torch::Tensor orderkey, torch::Tensor quantity) {
        // Ensure tensors are on CUDA and contiguous
        orderkey = orderkey.contiguous().cuda();
        quantity = quantity.contiguous().cuda();
        int64_t n = orderkey.numel();

        // Find maximum key to size output buffer
        auto max_key = orderkey.max().item<int64_t>();
        auto sums = torch::zeros({max_key + 1}, quantity.options());

        // Launch kernel
        int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
        group_sum_kernel<<<blocks, BLOCK_SIZE>>>(
            orderkey.data_ptr<int64_t>(),
            quantity.data_ptr<double>(),
            sums.data_ptr<double>(),
            nullptr,
            n
        );
        return sums;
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
        extra_cuda_cflags=["-O3", "--use_fast_math", "-arch=sm_90"],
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
                 GPU-accelerated with CUDA group-by reductions; cuDF handles joins/sorts.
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

    # Use CUDA launcher to compute grouped sums
    sums_t = _EXT.group_sum_launcher(l_orderkey_t, l_quantity_t)

    # Get unique keys and their sums
    unique_keys = torch.unique(l_orderkey_t)
    unique_sums = sums_t[unique_keys]

    # Filter to get qualifying orderkeys
    big_mask = unique_sums > float(qty_threshold)
    big_keys = unique_keys[big_mask]
    big_sums = unique_sums[big_mask]

    # Build a cuDF DataFrame of qualifying orderkeys + their total quantity
    df_big = cudf.DataFrame({
        "o_orderkey": cudf.Series(big_keys),
        "sum_qty": cudf.Series(big_sums),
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
