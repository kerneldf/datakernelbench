import os
import tempfile
import torch
import cudf
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 256

// Kernel: for each lineitem row, atomicAdd l_quantity into sums[l_orderkey - min_key].
// Uses int64 orderkeys offset by min_key so the output array is dense and small.
__global__ void q18_groupsum_kernel(
    const int64_t* __restrict__ orderkey_ptr,
    const double*  __restrict__ quantity_ptr,
    int64_t min_key,
    double* __restrict__ sums_ptr,
    int64_t n_rows
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_rows) return;
    int64_t k = orderkey_ptr[idx] - min_key;
    double q = quantity_ptr[idx];
    atomicAdd(&sums_ptr[k], q);
}

// Kernel: scan dense sums; for each entry > threshold, write (orderkey, sum)
// into compact output buffers using a global counter.
__global__ void q18_filter_kernel(
    const double* __restrict__ sums_ptr,
    int64_t min_key,
    int64_t n_keys,
    double threshold,
    int64_t* __restrict__ out_keys,
    double*  __restrict__ out_sums,
    int* __restrict__ out_count
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_keys) return;
    double s = sums_ptr[idx];
    if (s > threshold) {
        int pos = atomicAdd(out_count, 1);
        out_keys[pos] = idx + min_key;
        out_sums[pos] = s;
    }
}

std::vector<torch::Tensor> q18_bigorders_launcher(
    torch::Tensor l_orderkey,
    torch::Tensor l_quantity,
    int64_t min_key,
    int64_t max_key,
    double threshold
) {
    TORCH_CHECK(l_orderkey.scalar_type() == torch::kInt64, "l_orderkey must be int64");
    TORCH_CHECK(l_quantity.scalar_type() == torch::kFloat64, "l_quantity must be float64");
    if (!l_orderkey.is_cuda()) l_orderkey = l_orderkey.cuda();
    if (!l_quantity.is_cuda()) l_quantity = l_quantity.cuda();
    l_orderkey = l_orderkey.contiguous();
    l_quantity = l_quantity.contiguous();

    int64_t n_rows = l_orderkey.numel();
    int64_t n_keys = max_key - min_key + 1;

    auto opts_f64 = torch::TensorOptions().dtype(torch::kFloat64).device(l_orderkey.device());
    auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(l_orderkey.device());
    auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(l_orderkey.device());

    auto sums = torch::zeros({n_keys}, opts_f64);

    int blocks_sum = (int)((n_rows + BLOCK_SIZE - 1) / BLOCK_SIZE);
    q18_groupsum_kernel<<<blocks_sum, BLOCK_SIZE>>>(
        l_orderkey.data_ptr<int64_t>(),
        l_quantity.data_ptr<double>(),
        min_key,
        sums.data_ptr<double>(),
        n_rows
    );

    // Allocate worst-case output (bounded by n_keys, but typically small).
    auto out_keys = torch::empty({n_keys}, opts_i64);
    auto out_sums = torch::empty({n_keys}, opts_f64);
    auto out_count = torch::zeros({1}, opts_i32);

    int blocks_filt = (int)((n_keys + BLOCK_SIZE - 1) / BLOCK_SIZE);
    q18_filter_kernel<<<blocks_filt, BLOCK_SIZE>>>(
        sums.data_ptr<double>(),
        min_key,
        n_keys,
        threshold,
        out_keys.data_ptr<int64_t>(),
        out_sums.data_ptr<double>(),
        out_count.data_ptr<int>()
    );

    int count_h = out_count.cpu().item<int>();
    auto keys_trim = out_keys.narrow(0, 0, count_h).contiguous();
    auto sums_trim = out_sums.narrow(0, 0, count_h).contiguous();
    return {keys_trim, sums_trim};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q18_bigorders_launcher", &q18_bigorders_launcher,
          "TPC-H Q18 big orderkeys via dense group-sum + threshold filter");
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
    limit: int = 100,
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

    Description:
      TPC-H Q18 — top customers by largest-quantity orders.

      Hot path (CUDA):
        1. groupby-sum of l_quantity per l_orderkey, implemented as a *dense*
           histogram indexed by (orderkey - min_key). TPC-H orderkeys are dense
           (~ 4 * #orders), so the histogram fits comfortably in HBM and avoids
           the expensive `torch.unique` + `scatter_add_` round-trip used by the
           reference.
        2. Single-pass kernel that filters keys whose sum > threshold and
           compacts (orderkey, sum) into output buffers via a global atomic
           counter. The number of qualifying keys is small (~hundreds), so
           the compaction is cheap.

      cuDF handles the small joins (orders ⨝ big_keys, ⨝ customer), final
      sort, and LIMIT — these touch a tiny number of rows after the semi-join.

    Params:
      qty_threshold (float): HAVING sum(l_quantity) > threshold.
      limit (int): number of rows to return.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    # Tensorize the only large columns we need on GPU.
    l_orderkey_t = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)

    # Dense histogram bounds derived from orders table (smaller than lineitem).
    o_orderkey_series = df_orders["o_orderkey"]
    min_key = int(o_orderkey_series.min())
    max_key = int(o_orderkey_series.max())

    # Also account for any l_orderkey outside that range (shouldn't happen in TPC-H,
    # but guard cheaply).
    lk_min = int(df_lineitem["l_orderkey"].min())
    lk_max = int(df_lineitem["l_orderkey"].max())
    if lk_min < min_key:
        min_key = lk_min
    if lk_max > max_key:
        max_key = lk_max

    big_keys_t, big_sums_t = _EXT.q18_bigorders_launcher(
        l_orderkey_t, l_quantity_t,
        min_key, max_key, float(qty_threshold),
    )

    df_big = cudf.DataFrame({
        "o_orderkey": cudf.Series(big_keys_t),
        "sum_qty": cudf.Series(big_sums_t),
    })

    # Small joins after semi-join filter
    orders_filtered = df_orders.merge(
        df_big, left_on="o_orderkey", right_on="o_orderkey", how="inner"
    )
    joined = orders_filtered.merge(
        df_customer[["c_custkey", "c_name"]],
        left_on="o_custkey", right_on="c_custkey", how="inner",
    )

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
