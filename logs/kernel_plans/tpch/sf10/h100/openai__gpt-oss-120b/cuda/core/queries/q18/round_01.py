import os
import tempfile
import torch
import cudf
from torch.utils.cpp_extension import load

# ----------------------------------------------------------------------
# CUDA source: contains the fused sorting + reduction launcher for Q18.
# ----------------------------------------------------------------------
_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <thrust/device_ptr.h>
#include <thrust/sort.h>
#include <thrust/reduce.h>
#include <thrust/iterator/counting_iterator.h>

// Helper alias for device execution policy
namespace th = thrust;

// Launcher that computes unique orderkeys and the sum of l_quantity per key.
// Returns a tuple (unique_keys_tensor, sums_tensor) both on the same device as inputs.
std::tuple<torch::Tensor, torch::Tensor> q18_launcher(
    torch::Tensor orderkey,      // int64
    torch::Tensor quantity       // double (float64)
) {
    TORCH_CHECK(orderkey.scalar_type() == torch::kInt64,
                "orderkey must be int64");
    TORCH_CHECK(quantity.scalar_type() == torch::kFloat64,
                "quantity must be float64");
    // Ensure tensors are CUDA and contiguous
    if (!orderkey.is_cuda()) orderkey = orderkey.cuda();
    if (!quantity.is_cuda()) quantity = quantity.cuda();
    orderkey = orderkey.contiguous();
    quantity = quantity.contiguous();

    int64_t N = orderkey.numel();
    if (N == 0) {
        // Return empty tensors of correct dtype
        auto empty_int = torch::empty({0}, orderkey.options());
        auto empty_float = torch::empty({0}, quantity.options());
        return std::make_tuple(empty_int, empty_float);
    }

    // Make mutable copies that will be sorted
    auto sorted_key = orderkey.clone();
    auto sorted_qty = quantity.clone();

    // Sort by key (stable sort keeps relative order, not required but fine)
    th::stable_sort_by_key(
        th::device,
        sorted_key.data_ptr<int64_t>(),
        sorted_key.data_ptr<int64_t>() + N,
        sorted_qty.data_ptr<double>()
    );

    // Allocate output buffers (max possible size = N)
    auto uniq_key = torch::empty_like(sorted_key);
    auto sums = torch::empty_like(sorted_qty);

    // Reduce by key
    th::device_ptr<int64_t> d_in_keys(sorted_key.data_ptr<int64_t>());
    th::device_ptr<double> d_in_vals(sorted_qty.data_ptr<double>());
    th::device_ptr<int64_t> d_out_keys(uniq_key.data_ptr<int64_t>());
    th::device_ptr<double> d_out_vals(sums.data_ptr<double>());

    // thrust::reduce_by_key returns a pair of iterators to the ends of the output ranges
    auto end_pair = th::reduce_by_key(
        th::device,
        d_in_keys, d_in_keys + N,
        d_in_vals,
        d_out_keys,
        d_out_vals
    );

    // Determine number of unique keys
    size_t uniq_cnt = end_pair.first - d_out_keys;

    // Slice tensors to the actual size
    uniq_key = uniq_key.slice(0, uniq_cnt);
    sums = sums.slice(0, uniq_cnt);

    return std::make_tuple(uniq_key, sums);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q18_launcher", &q18_launcher,
          "TPCH Q18: group l_quantity by l_orderkey and sum (CUDA)");
}
'''

def _load_cuda():
    """Compile the CUDA source at import time and cache the extension."""
    tmpdir = tempfile.mkdtemp(prefix="q18_cuda_")
    cu_path = os.path.join(tmpdir, "q18_kernels.cu")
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
        verbose=False,
    )

# Load (and compile) the CUDA extension once per interpreter session
_EXT = _load_cuda()

def _launch_q18(l_orderkey: torch.Tensor,
                l_quantity: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Thin wrapper around the CUDA launcher.
    Returns (unique_orderkeys, sums_per_key) as torch tensors on the same device.
    """
    uniq_keys, sums = _EXT.q18_launcher(l_orderkey, l_quantity)
    return uniq_keys, sums

def _query_core(
    l_orderkey: torch.Tensor,
    l_quantity: torch.Tensor,
    qty_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Computes per-order sum of l_quantity, then filters those orders whose
    summed quantity exceeds the threshold. Returns the unique big order keys,
    along with (for the eventual join) sorted unique orderkeys + sums.
    Optimized version: uses a fused CUDA sort + reduce_by_key implementation.
    """
    # Obtain unique keys and their summed quantities via the fused CUDA kernel
    unique_keys, sums = _launch_q18(l_orderkey, l_quantity)

    # Apply HAVING filter (sum > threshold) using fast GPU tensor ops
    big_mask = sums > qty_threshold
    big_keys = unique_keys[big_mask]
    big_sums = sums[big_mask]

    return big_keys, big_sums, unique_keys

def run_query(tables: dict[str, cudf.DataFrame],
              qty_threshold: float = 300.0,
              limit: int = 100) -> cudf.DataFrame:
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
    Params:
      qty_threshold (float): HAVING sum(l_quantity) > threshold.
      limit (int): number of rows to return.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    # --- Compute big orderkeys (HAVING sum(l_quantity) > threshold) in the core ---
    l_orderkey_t = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(),
                                   dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(),
                                   dtype=torch.float64)

    big_keys_t, big_sums_t, _ = _query_core(l_orderkey_t,
                                            l_quantity_t,
                                            float(qty_threshold))

    # Build a cuDF DataFrame of qualifying orderkeys + their total quantity
    df_big = cudf.DataFrame({
        "o_orderkey": cudf.Series(big_keys_t),
        "sum_qty": cudf.Series(big_sums_t),
    })

    # Semi-join orders with big orderkeys, then join with customer
    orders_filtered = df_orders.merge(df_big,
                                      left_on="o_orderkey",
                                      right_on="o_orderkey",
                                      how="inner")
    joined = orders_filtered.merge(
        df_customer[["c_custkey", "c_name"]],
        left_on="o_custkey",
        right_on="c_custkey",
        how="inner"
    )

    # Order by o_totalprice DESC, o_orderdate ASC
    joined = joined.sort_values(
        by=["o_totalprice", "o_orderdate"],
        ascending=[False, True]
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
