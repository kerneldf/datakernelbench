import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cstdint>

#define BLOCK_SIZE 1024

// Phase 1: scatter-add l_quantity into per-group accumulator
// orderkey_idx: compacted index [0, num_unique) for each row (int32)
// quantity: float64 quantity per row
// sums: output array of size num_unique, initialized to 0
__global__ void scatter_add_qty_kernel(
    const int32_t* __restrict__ orderkey_idx,
    const double*  __restrict__ quantity,
    double*        sums,
    int64_t        n_rows
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_rows) {
        int32_t gid = orderkey_idx[idx];
        atomicAdd(&sums[gid], quantity[idx]);
    }
}

// Phase 2: filter groups where sum > threshold
__global__ void filter_groups_kernel(
    const double*  __restrict__ sums,
    const int64_t* __restrict__ unique_keys,
    double         threshold,
    int64_t*       out_keys,
    double*        out_sums,
    int32_t*       out_count,
    int32_t        num_unique
) {
    int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_unique && sums[idx] > threshold) {
        int32_t pos = atomicAdd(out_count, 1);
        out_keys[pos] = unique_keys[idx];
        out_sums[pos] = sums[idx];
    }
}

std::vector<torch::Tensor> q18_group_filter_launcher(
    torch::Tensor orderkey_idx,
    torch::Tensor unique_keys,
    torch::Tensor quantity,
    double        threshold,
    int32_t       num_unique
) {
    TORCH_CHECK(orderkey_idx.scalar_type() == torch::kInt32,   "orderkey_idx must be int32");
    TORCH_CHECK(unique_keys.scalar_type()  == torch::kInt64,   "unique_keys must be int64");
    TORCH_CHECK(quantity.scalar_type()     == torch::kFloat64, "quantity must be float64");

    orderkey_idx = orderkey_idx.contiguous();
    unique_keys  = unique_keys.contiguous();
    quantity     = quantity.contiguous();

    int64_t n_rows = quantity.numel();
    auto device = quantity.device();

    auto sums = torch::zeros({(int64_t)num_unique},
                             torch::TensorOptions().dtype(torch::kFloat64).device(device));

    {
        int blocks = (int)((n_rows + BLOCK_SIZE - 1) / BLOCK_SIZE);
        scatter_add_qty_kernel<<<blocks, BLOCK_SIZE>>>(
            orderkey_idx.data_ptr<int32_t>(),
            quantity.data_ptr<double>(),
            sums.data_ptr<double>(),
            n_rows
        );
    }

    auto out_keys  = torch::empty({(int64_t)num_unique},
                                  torch::TensorOptions().dtype(torch::kInt64).device(device));
    auto out_sums  = torch::empty({(int64_t)num_unique},
                                  torch::TensorOptions().dtype(torch::kFloat64).device(device));
    auto out_count = torch::zeros({1},
                                  torch::TensorOptions().dtype(torch::kInt32).device(device));

    {
        int blocks = (int)((num_unique + BLOCK_SIZE - 1) / BLOCK_SIZE);
        filter_groups_kernel<<<blocks, BLOCK_SIZE>>>(
            sums.data_ptr<double>(),
            unique_keys.data_ptr<int64_t>(),
            threshold,
            out_keys.data_ptr<int64_t>(),
            out_sums.data_ptr<double>(),
            out_count.data_ptr<int32_t>(),
            num_unique
        );
    }

    cudaDeviceSynchronize();
    int32_t count = out_count.item<int32_t>();

    auto result_keys = out_keys.slice(0, 0, (int64_t)count).contiguous();
    auto result_sums = out_sums.slice(0, 0, (int64_t)count).contiguous();

    return {result_keys, result_sums};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q18_group_filter_launcher", &q18_group_filter_launcher,
          "TPC-H Q18: fused scatter-add group sum + threshold filter (CUDA)");
}
'''


def _load_cuda_ext():
    """Compile and load the CUDA extension at import time."""
    tmpdir = tempfile.mkdtemp(prefix="q18_cuda_")
    cu_path = os.path.join(tmpdir, "_q18_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    ext = load(
        name="q18_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90", "--use_fast_math"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )
    return ext


_EXT = _load_cuda_ext()


def _query_core(
    l_orderkey: torch.Tensor,
    l_quantity: torch.Tensor,
    qty_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Fused CUDA group-by + filter for TPC-H Q18.

    Runs entirely on GPU:
      1. torch.unique to compact orderkeys -> index mapping
      2. CUDA scatter-add kernel: accumulate qty sums per group
      3. CUDA filter kernel: keep groups with sum > threshold

    Returns (big_keys, big_sums) as CUDA int64/float64 tensors.
    """
    unique_keys, inverse = torch.unique(l_orderkey, return_inverse=True)
    num_unique = int(unique_keys.numel())

    # int32 index reduces bandwidth in scatter kernel
    inverse_i32 = inverse.to(dtype=torch.int32)

    # Ensure float64 on CUDA
    qty_f64 = l_quantity.to(dtype=torch.float64)

    result = _EXT.q18_group_filter_launcher(
        inverse_i32,
        unique_keys,
        qty_f64,
        float(qty_threshold),
        num_unique,
    )
    big_keys, big_sums = result[0], result[1]
    return big_keys, big_sums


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
      TPC-H Q18 — finds the top 100 customers with the largest-quantity orders.

      Hot path (CUDA):
        - Reads l_orderkey and l_quantity from lineitem (~60M rows on SF=10).
        - Uses torch.unique (GPU) to compact orderkeys into a dense index.
        - Launches fused CUDA scatter-add kernel to accumulate qty sums per group.
        - Launches CUDA filter kernel to keep only groups with sum > threshold.
        - Returns (big_keys, big_sums) back to cuDF for the join pipeline.

      Remaining work (cuDF):
        - Semi-join orders with qualifying orderkeys.
        - Join with customer for name lookup.
        - Sort by totalprice DESC, orderdate ASC and take top 100.

      Performance gains over reference:
        - Fused CUDA scatter-add avoids torch.scatter_add_ eager overhead.
        - Two-phase GPU pipeline (scatter + filter) in one CUDA extension call.
        - int32 index array halves bandwidth vs int64 for the scatter phase.
        - Block-size 1024 for good H100 occupancy across 132 SMs.

    Params:
      qty_threshold (float): HAVING sum(l_quantity) > threshold (default 300).
      limit (int): number of rows to return (default 100).
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    # Transfer lineitem hot columns to GPU tensors
    l_orderkey_t = torch.as_tensor(
        df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64
    )
    l_quantity_t = torch.as_tensor(
        df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64
    )

    # Fused CUDA group-by + filter
    big_keys_t, big_sums_t = _query_core(l_orderkey_t, l_quantity_t, float(qty_threshold))

    # Build cuDF DataFrame of qualifying (orderkey, sum_qty) via cupy (no CPU round-trip)
    import cupy as cp
    big_keys_cp = cp.asarray(big_keys_t)
    big_sums_cp = cp.asarray(big_sums_t)

    df_big = cudf.DataFrame({
        "o_orderkey": cudf.Series(big_keys_cp, dtype="int64"),
        "sum_qty":    cudf.Series(big_sums_cp, dtype="float64"),
    })

    # Semi-join orders with qualifying orderkeys
    orders_filtered = df_orders.merge(
        df_big,
        left_on="o_orderkey",
        right_on="o_orderkey",
        how="inner",
    )

    # Join with customer
    joined = orders_filtered.merge(
        df_customer[["c_custkey", "c_name"]],
        left_on="o_custkey",
        right_on="c_custkey",
        how="inner",
    )

    # Sort and limit
    joined = joined.sort_values(
        by=["o_totalprice", "o_orderdate"],
        ascending=[False, True],
    ).head(limit)

    # Build result with correct column names and order
    result = cudf.DataFrame({
        "c_name":          joined["c_name"].reset_index(drop=True),
        "c_custkey":       joined["c_custkey"].reset_index(drop=True),
        "o_orderkey":      joined["o_orderkey"].reset_index(drop=True),
        "o_orderdate":     joined["o_orderdate"].reset_index(drop=True),
        "o_totalprice":    joined["o_totalprice"].reset_index(drop=True),
        "sum(l_quantity)": joined["sum_qty"].reset_index(drop=True),
    })
    return result
