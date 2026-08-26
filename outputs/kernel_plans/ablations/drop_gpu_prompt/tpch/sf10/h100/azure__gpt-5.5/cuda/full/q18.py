import os
import tempfile
from typing import Any

import cudf
import torch
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

#include <cstdint>
#include <vector>

#define BLOCK_SIZE 256

__global__ void q18_aggregate_lineitem_kernel(
    const int64_t* __restrict__ l_orderkey,
    const double* __restrict__ l_quantity,
    double* __restrict__ sums_by_key,
    int64_t n_lineitem,
    int64_t max_key
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_lineitem) {
        int64_t key = l_orderkey[idx];
        if (key >= 0 && key <= max_key) {
            atomicAdd(&sums_by_key[key], l_quantity[idx]);
        }
    }
}

__global__ void q18_filter_orders_kernel(
    const int64_t* __restrict__ o_orderkey,
    const double* __restrict__ sums_by_key,
    bool* __restrict__ keep_mask,
    double* __restrict__ sum_qty_out,
    int64_t n_orders,
    int64_t max_key,
    double qty_threshold
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_orders) {
        int64_t key = o_orderkey[idx];
        double s = 0.0;
        if (key >= 0 && key <= max_key) {
            s = sums_by_key[key];
        }
        sum_qty_out[idx] = s;
        keep_mask[idx] = (s > qty_threshold);
    }
}

torch::Tensor q18_aggregate_lineitem_launcher(
    torch::Tensor l_orderkey,
    torch::Tensor l_quantity,
    int64_t max_key
) {
    TORCH_CHECK(max_key >= 0, "max_key must be non-negative");
    if (!l_orderkey.is_cuda()) {
        l_orderkey = l_orderkey.to(torch::kCUDA);
    }
    if (!l_quantity.is_cuda()) {
        l_quantity = l_quantity.to(torch::kCUDA);
    }

    TORCH_CHECK(l_orderkey.scalar_type() == torch::kInt64, "l_orderkey must be int64");
    TORCH_CHECK(l_quantity.scalar_type() == torch::kFloat64, "l_quantity must be float64");
    TORCH_CHECK(l_orderkey.dim() == 1, "l_orderkey must be 1-D");
    TORCH_CHECK(l_quantity.dim() == 1, "l_quantity must be 1-D");
    TORCH_CHECK(l_orderkey.numel() == l_quantity.numel(), "lineitem tensors must have equal length");

    l_orderkey = l_orderkey.contiguous();
    l_quantity = l_quantity.contiguous();

    auto sums = torch::zeros({max_key + 1}, l_quantity.options().dtype(torch::kFloat64));

    int64_t n = l_orderkey.numel();
    if (n > 0) {
        int blocks = static_cast<int>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        q18_aggregate_lineitem_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
            l_orderkey.data_ptr<int64_t>(),
            l_quantity.data_ptr<double>(),
            sums.data_ptr<double>(),
            n,
            max_key
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return sums;
}

std::vector<torch::Tensor> q18_filter_orders_launcher(
    torch::Tensor o_orderkey,
    torch::Tensor sums_by_key,
    double qty_threshold
) {
    if (!o_orderkey.is_cuda()) {
        o_orderkey = o_orderkey.to(torch::kCUDA);
    }
    if (!sums_by_key.is_cuda()) {
        sums_by_key = sums_by_key.to(torch::kCUDA);
    }

    TORCH_CHECK(o_orderkey.scalar_type() == torch::kInt64, "o_orderkey must be int64");
    TORCH_CHECK(sums_by_key.scalar_type() == torch::kFloat64, "sums_by_key must be float64");
    TORCH_CHECK(o_orderkey.dim() == 1, "o_orderkey must be 1-D");
    TORCH_CHECK(sums_by_key.dim() == 1, "sums_by_key must be 1-D");

    o_orderkey = o_orderkey.contiguous();
    sums_by_key = sums_by_key.contiguous();

    int64_t n = o_orderkey.numel();
    int64_t max_key = sums_by_key.numel() - 1;

    auto mask = torch::empty({n}, o_orderkey.options().dtype(torch::kBool));
    auto sum_qty = torch::empty({n}, sums_by_key.options().dtype(torch::kFloat64));

    if (n > 0) {
        int blocks = static_cast<int>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        q18_filter_orders_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
            o_orderkey.data_ptr<int64_t>(),
            sums_by_key.data_ptr<double>(),
            mask.data_ptr<bool>(),
            sum_qty.data_ptr<double>(),
            n,
            max_key,
            qty_threshold
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return {mask, sum_qty};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "q18_aggregate_lineitem_launcher",
        &q18_aggregate_lineitem_launcher,
        "TPC-H Q18 dense order-key quantity aggregation (CUDA)"
    );
    m.def(
        "q18_filter_orders_launcher",
        &q18_filter_orders_launcher,
        "TPC-H Q18 order filter and sum projection (CUDA)"
    );
}
'''


def _load_cuda() -> Any:
    """Compile the CUDA extension from the in-module source string.

    The hand-written CUDA code runs the hot numeric path: dense aggregation of
    lineitem quantities by order key and filtering/projection of orders. cuDF is
    left to handle strings, joins, and final sorting.
    """
    tmpdir = tempfile.mkdtemp(prefix="q18_cuda_")
    cu_path = os.path.join(tmpdir, "_q18_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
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


_EXT = _load_cuda()


def _query_core(
    l_orderkey: torch.Tensor,
    l_quantity: torch.Tensor,
    o_orderkey: torch.Tensor,
    qty_threshold: float,
    max_key: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the Q18 numeric hot path on the GPU with custom CUDA.

    CUDA first builds a dense float64 `sum(l_quantity)` array indexed by
    orderkey. A second CUDA kernel scans `orders.o_orderkey` once, producing the
    boolean keep mask and per-order quantity sum. This avoids the reference
    PyTorch `unique`/`scatter_add_` sort-like path and avoids materializing a
    separate big-order key table before filtering orders.
    """
    sums_by_key = _EXT.q18_aggregate_lineitem_launcher(
        l_orderkey,
        l_quantity,
        int(max_key),
    )
    mask_t, sum_qty_t = _EXT.q18_filter_orders_launcher(
        o_orderkey,
        sums_by_key,
        float(qty_threshold),
    )
    return mask_t, sum_qty_t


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
      TPC-H Q18 — finds the top customers with the largest-quantity orders.
      The bulk numeric work runs in custom CUDA: lineitem quantities are
      aggregated into a dense GPU array keyed by orderkey, then orders are
      filtered and projected in a second coalesced CUDA pass. cuDF handles the
      string-bearing customer join and final ORDER BY/LIMIT. This should be
      faster than the reference because it replaces PyTorch unique/scatter and
      an extra big-key join with linear CUDA passes and fewer intermediate
      tables.

    Params:
      tables (dict[str, cudf.DataFrame]): input TPC-H tables containing
        customer, orders, and lineitem.
      qty_threshold (float): HAVING threshold for sum(l_quantity).
      limit (int): number of rows to return.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    l_orderkey_t = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    o_orderkey_t = torch.as_tensor(df_orders["o_orderkey"].to_cupy(), dtype=torch.int64)

    max_order_key = int(df_orders["o_orderkey"].max())
    max_lineitem_key = int(df_lineitem["l_orderkey"].max())
    max_key = max(max_order_key, max_lineitem_key)

    keep_mask_t, sum_qty_t = _query_core(
        l_orderkey_t,
        l_quantity_t,
        o_orderkey_t,
        float(qty_threshold),
        int(max_key),
    )

    if torch.cuda.is_available():
        torch.cuda.current_stream(device=keep_mask_t.device).synchronize()

    keep_mask = cudf.Series(keep_mask_t)
    sum_qty = cudf.Series(sum_qty_t)

    orders_with_sum = cudf.DataFrame(
        {
            "o_orderkey": df_orders["o_orderkey"],
            "o_custkey": df_orders["o_custkey"],
            "o_orderdate": df_orders["o_orderdate"],
            "o_totalprice": df_orders["o_totalprice"],
            "sum_qty": sum_qty,
        }
    )

    orders_filtered = orders_with_sum[keep_mask]

    orders_top = orders_filtered.sort_values(
        by=["o_totalprice", "o_orderdate"],
        ascending=[False, True],
    ).head(limit)

    joined = orders_top.merge(
        df_customer[["c_custkey", "c_name"]],
        left_on="o_custkey",
        right_on="c_custkey",
        how="inner",
    )

    joined = joined.sort_values(
        by=["o_totalprice", "o_orderdate"],
        ascending=[False, True],
    ).head(limit)

    result = cudf.DataFrame(
        {
            "c_name": joined["c_name"].reset_index(drop=True),
            "c_custkey": joined["c_custkey"].reset_index(drop=True),
            "o_orderkey": joined["o_orderkey"].reset_index(drop=True),
            "o_orderdate": joined["o_orderdate"].reset_index(drop=True),
            "o_totalprice": joined["o_totalprice"].reset_index(drop=True),
            "sum(l_quantity)": joined["sum_qty"].reset_index(drop=True),
        }
    )
    return result
