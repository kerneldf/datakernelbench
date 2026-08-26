import os
import tempfile
import torch
import cudf
import cupy as cp
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <thrust/device_ptr.h>
#include <thrust/sort.h>
#include <thrust/reduce.h>
#include <thrust/copy.h>
#include <thrust/execution_policy.h>
#include <tuple>

std::tuple<torch::Tensor, torch::Tensor> q18_aggregate(
    torch::Tensor orderkey,
    torch::Tensor quantity,
    double threshold
) {
    TORCH_CHECK(orderkey.is_cuda(), "orderkey must be CUDA");
    TORCH_CHECK(quantity.is_cuda(), "quantity must be CUDA");
    TORCH_CHECK(orderkey.scalar_type() == torch::kLong, "orderkey must be int64");
    TORCH_CHECK(quantity.scalar_type() == torch::kDouble, "quantity must be float64");
    TORCH_CHECK(orderkey.numel() == quantity.numel(), "input sizes must match");

    orderkey = orderkey.contiguous();
    quantity = quantity.contiguous();

    int64_t n = orderkey.numel();
    int device = orderkey.device().index();
    auto options = orderkey.options().device(torch::kCUDA, device);
    auto dtype_sum = quantity.dtype();

    // Allocate sorted buffers on CUDA
    auto d_keys_sorted = torch::empty_like(orderkey);
    auto d_vals_sorted = torch::empty_like(quantity);

    // Copy to sorted buffers
    thrust::device_ptr<int64_t> keys_in(orderkey.data_ptr<int64_t>());
    thrust::device_ptr<double> vals_in(quantity.data_ptr<double>());
    thrust::device_ptr<int64_t> keys_out(d_keys_sorted.data_ptr<int64_t>());
    thrust::device_ptr<double> vals_out(d_vals_sorted.data_ptr<double>());

    thrust::copy(keys_in, keys_in + n, keys_out);
    thrust::copy(vals_in, vals_in + n, vals_out);

    // Sort by key
    thrust::sort_by_key(thrust::device, keys_out, keys_out + n, vals_out);

    // Count unique keys first to allocate exact size
    auto new_end_unique = thrust::unique_by_key(
        thrust::device,
        keys_out, keys_out + n,
        vals_out
    );
    int64_t num_unique = new_end_unique.first - keys_out;

    // Allocate exact size output buffers on CUDA
    auto d_keys_unique = torch::empty({num_unique}, options);
    auto d_sums_unique = torch::zeros({num_unique}, dtype_sum.device(torch::kCUDA, device));
    
    thrust::device_ptr<int64_t> keys_uniq(d_keys_unique.data_ptr<int64_t>());
    thrust::device_ptr<double> sums_uniq(d_sums_unique.data_ptr<double>());

    // Reduce by key on sorted data
    auto new_end = thrust::reduce_by_key(
        thrust::device,
        keys_out, keys_out + n,
        vals_out,
        keys_uniq,
        sums_uniq
    );

    // Filter sums > threshold - allocate on CUDA
    auto d_keys_final = torch::empty({num_unique}, options);
    auto d_sums_final = torch::empty({num_unique}, dtype_sum.device(torch::kCUDA, device));

    thrust::device_ptr<int64_t> keys_filt(d_keys_final.data_ptr<int64_t>());
    thrust::device_ptr<double> sums_filt(d_sums_final.data_ptr<double>());

    // Predicate lambda
    auto pred = [threshold] __host__ __device__ (const double& s) {
        return s > threshold;
    };

    // Copy keys where sums > threshold
    auto keys_end = thrust::copy_if(
        thrust::device,
        keys_uniq, keys_uniq + num_unique,
        sums_uniq,
        keys_filt,
        pred
    );

    // Copy sums where sums > threshold
    auto sums_end = thrust::copy_if(
        thrust::device,
        sums_uniq, sums_uniq + num_unique,
        sums_uniq,
        sums_filt,
        pred
    );

    int64_t num_final = keys_end - keys_filt;

    // Create output tensors of exact size on CUDA
    auto out_keys = torch::empty({num_final}, options);
    auto out_sums = torch::empty({num_final}, dtype_sum.device(torch::kCUDA, device));

    thrust::copy(keys_filt, keys_filt + num_final, thrust::device_ptr<int64_t>(out_keys.data_ptr<int64_t>()));
    thrust::copy(sums_filt, sums_filt + num_final, thrust::device_ptr<double>(out_sums.data_ptr<double>()));

    return std::make_tuple(out_keys, out_sums);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q18_aggregate", &q18_aggregate, "TPC-H Q18 Aggregation (CUDA Thrust)");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q18_cuda_")
    cu_path = os.path.join(tmpdir, "_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q18_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90", "--extended-lambda"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()

def _query_core(
    l_orderkey: torch.Tensor,
    l_quantity: torch.Tensor,
    qty_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Computes per-order sum of l_quantity using Thrust (Sort + Reduce + Filter).
    Returns the unique big order keys and their sums.
    Runs on GPU with optimized Thrust operations.
    """
    big_keys_t, big_sums_t = _EXT.q18_aggregate(l_orderkey, l_quantity, float(qty_threshold))
    return big_keys_t, big_sums_t

def run_query(tables: dict[str, cudf.DataFrame], qty_threshold: float = 300.0, limit: int = 100) -> cudf.DataFrame:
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
                 Uses fused CUDA Thrust kernel for lineitem aggregation (sort + reduce + filter).
                 Joins and final sorting performed in cuDF.
    Params:
      qty_threshold (float): HAVING sum(l_quantity) > threshold.
      limit (int): number of rows to return.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    # --- Compute big orderkeys (HAVING sum(l_quantity) > threshold) in CUDA core ---
    l_orderkey_t = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64, device="cuda")
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64, device="cuda")

    big_keys_t, big_sums_t = _query_core(l_orderkey_t, l_quantity_t, float(qty_threshold))

    # Convert to cupy arrays for cudf compatibility using __dlpack__
    big_keys_cp = cp.from_dlpack(big_keys_t.__dlpack__())
    big_sums_cp = cp.from_dlpack(big_sums_t.__dlpack__())

    # Build cuDF DataFrame
    df_big = cudf.DataFrame({
        "o_orderkey": big_keys_cp,
        "sum_qty": big_sums_cp,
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
