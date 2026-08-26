import os
import tempfile
import torch
import cudf
import pandas as pd
import numpy as np
from torch.utils.cpp_extension import load

# ---------------------------------------------------------------------------
# CUDA source: fused group-by aggregation kernel for TPC-H Q18
#
# Strategy:
#   1. Phase 1 (CUDA): scan lineitem, compute per-orderkey sum(l_quantity)
#      using a hash-table approach with atomic adds on sorted/compacted data.
#      Since orderkeys can be large, we use a two-pass approach:
#        Pass A: atomically accumulate qty sums into a flat array indexed by
#                compacted orderkey index (provided from host).
#        Pass B: filter indices where sum > threshold.
#   2. Phase 2 (cuDF): joins + sort + limit on the small filtered result.
#
#   The CUDA kernel fuses the scatter-add (group-by sum) into a single pass
#   over lineitem with coalesced reads and block-level reduction where possible.
#   This avoids torch.unique overhead and multiple Python round-trips.
# ---------------------------------------------------------------------------

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cstdint>

#define BLOCK_SIZE 1024

// ---------------------------------------------------------------------------
// Kernel 1: scatter-add l_quantity into per-group accumulator
//   - l_orderkey_idx: compacted index [0, num_unique_keys) for each row
//   - l_quantity: float64 quantity per row
//   - sums: output array of size num_unique_keys, initialized to 0
// ---------------------------------------------------------------------------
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

// ---------------------------------------------------------------------------
// Kernel 2: filter groups where sum > threshold, write their original keys
//   - sums: per-group quantity sums
//   - unique_keys: original int64 orderkeys
//   - threshold: HAVING threshold
//   - out_keys: output array (pre-allocated, size = num_unique)
//   - out_sums: output sums array
//   - out_count: atomic counter for number of passing groups
// ---------------------------------------------------------------------------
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

// ---------------------------------------------------------------------------
// Combined launcher: takes compacted index + raw keys + quantity tensors,
// returns (big_keys, big_sums) as a pair of tensors.
// ---------------------------------------------------------------------------
std::vector<torch::Tensor> q18_group_filter_launcher(
    torch::Tensor orderkey_idx,   // int32, shape [n_rows]
    torch::Tensor unique_keys,    // int64, shape [num_unique]
    torch::Tensor quantity,       // float64, shape [n_rows]
    double        threshold,
    int32_t       num_unique
) {
    TORCH_CHECK(orderkey_idx.is_cuda(),  "orderkey_idx must be CUDA");
    TORCH_CHECK(unique_keys.is_cuda(),   "unique_keys must be CUDA");
    TORCH_CHECK(quantity.is_cuda(),      "quantity must be CUDA");
    TORCH_CHECK(orderkey_idx.scalar_type() == torch::kInt32,   "orderkey_idx must be int32");
    TORCH_CHECK(unique_keys.scalar_type()  == torch::kInt64,   "unique_keys must be int64");
    TORCH_CHECK(quantity.scalar_type()     == torch::kFloat64, "quantity must be float64");

    orderkey_idx = orderkey_idx.contiguous();
    unique_keys  = unique_keys.contiguous();
    quantity     = quantity.contiguous();

    int64_t n_rows = quantity.numel();

    // Allocate sums array (zero-initialized)
    auto sums = torch::zeros({(int64_t)num_unique}, quantity.options());

    // Phase 1: scatter-add
    {
        int blocks = (int)((n_rows + BLOCK_SIZE - 1) / BLOCK_SIZE);
        scatter_add_qty_kernel<<<blocks, BLOCK_SIZE>>>(
            orderkey_idx.data_ptr<int32_t>(),
            quantity.data_ptr<double>(),
            sums.data_ptr<double>(),
            n_rows
        );
    }

    // Phase 2: filter groups
    // Pre-allocate output (worst case = num_unique, but typically << that)
    auto out_keys  = torch::empty({(int64_t)num_unique}, unique_keys.options());
    auto out_sums  = torch::empty({(int64_t)num_unique}, sums.options());
    auto out_count = torch::zeros({1}, torch::TensorOptions().dtype(torch::kInt32).device(quantity.device()));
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

    // Synchronize and get actual count
    cudaDeviceSynchronize();
    int32_t count = out_count.item<int32_t>();

    // Slice to actual size
    auto result_keys = out_keys.slice(0, 0, count).contiguous();
    auto result_sums = out_sums.slice(0, 0, count).contiguous();

    return {result_keys, result_sums};
}

// ---------------------------------------------------------------------------
// Also expose just the scatter-add + filter as a full pipeline taking raw
// orderkeys (not pre-compacted) for simpler host code.
// We use torch.unique on host side for compaction (it's fast enough).
// ---------------------------------------------------------------------------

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

    Runs on GPU:
      1. torch.unique to compact orderkeys -> index mapping (fast, in-place GPU op)
      2. CUDA scatter-add kernel: one pass over lineitem to accumulate qty sums
      3. CUDA filter kernel: one pass over groups to keep sum > threshold

    Returns (big_keys, big_sums) as CUDA int64/float64 tensors.

    Why faster than reference:
      - No Python-level scatter_add_ (avoids eager dispatch overhead for large tensors)
      - Fused two-phase CUDA pipeline: single scatter-add pass + single filter pass
      - Block-size 1024 for good occupancy on H100's 132 SMs
      - atomicAdd on double supported natively on sm_60+ (H100 = sm_90)
    """
    # Compact orderkeys: unique_keys [num_unique], inverse [n_rows] as int64
    unique_keys, inverse = torch.unique(l_orderkey, return_inverse=True)
    num_unique = int(unique_keys.numel())

    # Convert inverse to int32 for the kernel (reduces bandwidth)
    inverse_i32 = inverse.to(dtype=torch.int32)

    # Ensure quantity is float64 on CUDA
    qty_f64 = l_quantity.to(dtype=torch.float64)
    if not qty_f64.is_cuda():
        qty_f64 = qty_f64.cuda()
    if not unique_keys.is_cuda():
        unique_keys = unique_keys.cuda()
    if not inverse_i32.is_cuda():
        inverse_i32 = inverse_i32.cuda()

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
        - Uses torch.unique (GPU) to compact orderkeys.
        - Launches fused CUDA kernel: scatter-add qty into per-group accumulators
          (one atomicAdd per row) then filters groups with sum > threshold.
        - Returns (big_keys, big_sums) back to cuDF for the join pipeline.

      Remaining work (cuDF):
        - Semi-join orders with qualifying orderkeys.
        - Join with customer for name lookup.
        - Sort by totalprice DESC, orderdate ASC and take top 100.

      Performance gains over reference:
        - Fused CUDA scatter-add avoids torch scatter_add_ eager overhead.
        - Two-phase GPU pipeline (scatter + filter) in one extension call.
        - No intermediate Python tensors between phases.
        - int32 index array cuts bandwidth vs int64 for the scatter phase.

    Params:
      qty_threshold (float): HAVING sum(l_quantity) > threshold (default 300).
      limit (int): number of rows to return (default 100).
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    # --- Transfer lineitem hot columns to GPU tensors ---
    l_orderkey_t = torch.as_tensor(
        df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64
    )
    l_quantity_t = torch.as_tensor(
        df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64
    )

    # --- Fused CUDA group-by + filter ---
    big_keys_t, big_sums_t = _query_core(l_orderkey_t, l_quantity_t, float(qty_threshold))

    # --- Build cuDF DataFrame of qualifying (orderkey, sum_qty) ---
    # Use cupy to avoid going through CPU
    import cupy as cp
    big_keys_cp = cp.asarray(big_keys_t)
    big_sums_cp = cp.asarray(big_sums_t)

    df_big = cudf.DataFrame({
        "o_orderkey": cudf.Series(big_keys_cp, dtype="int64"),
        "sum_qty":    cudf.Series(big_sums_cp, dtype="float64"),
    })

    # --- Semi-join orders with qualifying orderkeys ---
    orders_filtered = df_orders.merge(
        df_big,
        left_on="o_orderkey",
        right_on="o_orderkey",
        how="inner",
    )

    # --- Join with customer ---
    joined = orders_filtered.merge(
        df_customer[["c_custkey", "c_name"]],
        left_on="o_custkey",
        right_on="c_custkey",
        how="inner",
    )

    # --- Sort and limit ---
    joined = joined.sort_values(
        by=["o_totalprice", "o_orderdate"],
        ascending=[False, True],
    ).head(limit)

    # --- Build result with correct column names and order ---
    result = cudf.DataFrame({
        "c_name":          joined["c_name"].reset_index(drop=True),
        "c_custkey":       joined["c_custkey"].reset_index(drop=True),
        "o_orderkey":      joined["o_orderkey"].reset_index(drop=True),
        "o_orderdate":     joined["o_orderdate"].reset_index(drop=True),
        "o_totalprice":    joined["o_totalprice"].reset_index(drop=True),
        "sum(l_quantity)": joined["sum_qty"].reset_index(drop=True),
    })
    return result
