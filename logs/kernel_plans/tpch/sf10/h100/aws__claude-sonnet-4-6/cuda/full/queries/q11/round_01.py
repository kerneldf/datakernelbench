import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <stdio.h>

#define BLOCK_SIZE 1024

// -----------------------------------------------------------------------------
// Kernel 1: fused project (supplycost * availqty) and scatter into per-partkey
// accumulators using atomicAdd on a pre-allocated dense array.
// partkey values are remapped to 0..num_unique-1 before launch.
// -----------------------------------------------------------------------------
__global__ void q11_scatter_kernel(
    const int32_t* __restrict__ remap_ptr,   // remapped partkey [0..num_unique)
    const double*  __restrict__ cost_ptr,    // ps_supplycost
    const int64_t* __restrict__ qty_ptr,     // ps_availqty
    double*        __restrict__ acc_ptr,     // accumulator per unique partkey
    int64_t n_elements
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elements) return;
    double val = cost_ptr[idx] * (double)qty_ptr[idx];
    int32_t bucket = remap_ptr[idx];
    atomicAdd(&acc_ptr[bucket], val);
}

// -----------------------------------------------------------------------------
// Kernel 2: global sum of acc_ptr (memory-bound, fused reduction).
// Output: single double in out_ptr[0].
// -----------------------------------------------------------------------------
__global__ void q11_total_kernel(
    const double* __restrict__ acc_ptr,
    double*        __restrict__ out_ptr,
    int32_t n_unique
) {
    __shared__ double sdata[BLOCK_SIZE];
    int tid = threadIdx.x;
    int64_t gid = (int64_t)blockIdx.x * blockDim.x + tid;
    double val = 0.0;
    if (gid < n_unique) val = acc_ptr[gid];
    sdata[tid] = val;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(out_ptr, sdata[0]);
}

// -----------------------------------------------------------------------------
// Kernel 3: HAVING filter — write passing indices into output arrays.
// Uses a two-phase approach: count then compact via atomic counter.
// -----------------------------------------------------------------------------
__global__ void q11_filter_kernel(
    const double*  __restrict__ acc_ptr,
    const int64_t* __restrict__ orig_keys_ptr,
    double threshold,
    int32_t n_unique,
    double* __restrict__ out_vals_ptr,
    int64_t* __restrict__ out_keys_ptr,
    int32_t* __restrict__ out_count_ptr
) {
    __shared__ double svals[BLOCK_SIZE];
    __shared__ int64_t skeys[BLOCK_SIZE];
    __shared__ int32_t scnt;
    __shared__ int32_t sbase;

    if (threadIdx.x == 0) scnt = 0;
    __syncthreads();

    int32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    double val = 0.0;
    int64_t key = 0;
    bool keep = false;
    if (gid < n_unique) {
        val = acc_ptr[gid];
        key = orig_keys_ptr[gid];
        keep = (val > threshold);
    }

    // warp ballot + prefix to pack into shared
    // Simple approach: use block-level counter
    int lane = threadIdx.x;
    int myslot = -1;
    if (keep) myslot = atomicAdd(&scnt, 1);
    __syncthreads();

    if (myslot >= 0) {
        svals[myslot] = val;
        skeys[myslot] = key;
    }
    __syncthreads();

    if (threadIdx.x == 0 && scnt > 0)
        sbase = atomicAdd(out_count_ptr, scnt);
    __syncthreads();

    if (myslot >= 0) {
        int dst = sbase + myslot;
        out_vals_ptr[dst] = svals[myslot];
        out_keys_ptr[dst] = skeys[myslot];
    }
}

// -----------------------------------------------------------------------------
// Host launchers
// -----------------------------------------------------------------------------

// Main launcher: scatter + total + filter
// Returns: tuple of (keys_tensor, values_tensor)
std::vector<torch::Tensor> q11_launcher(
    torch::Tensor remap,           // int32, remapped partkey indices
    torch::Tensor supplycost,      // float64
    torch::Tensor availqty,        // int64
    torch::Tensor orig_keys,       // int64, unique partkeys in remap order
    double threshold_fraction,
    int32_t n_unique
) {
    TORCH_CHECK(supplycost.scalar_type() == torch::kFloat64, "supplycost must be float64");
    TORCH_CHECK(availqty.scalar_type() == torch::kInt64, "availqty must be int64");
    TORCH_CHECK(remap.scalar_type() == torch::kInt32, "remap must be int32");
    TORCH_CHECK(orig_keys.scalar_type() == torch::kInt64, "orig_keys must be int64");

    remap       = remap.contiguous().cuda();
    supplycost  = supplycost.contiguous().cuda();
    availqty    = availqty.contiguous().cuda();
    orig_keys   = orig_keys.contiguous().cuda();

    int64_t n = supplycost.numel();

    // Accumulator array (zeroed)
    auto options_fp64 = torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCUDA);
    auto options_i64  = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);
    auto options_i32  = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);

    torch::Tensor acc = torch::zeros({(int64_t)n_unique}, options_fp64);

    // Scatter
    {
        int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
        q11_scatter_kernel<<<blocks, BLOCK_SIZE>>>(
            remap.data_ptr<int32_t>(),
            supplycost.data_ptr<double>(),
            availqty.data_ptr<int64_t>(),
            acc.data_ptr<double>(),
            n
        );
        cudaDeviceSynchronize();
    }

    // Total sum
    torch::Tensor total_out = torch::zeros({1}, options_fp64);
    {
        int blocks = (n_unique + BLOCK_SIZE - 1) / BLOCK_SIZE;
        q11_total_kernel<<<blocks, BLOCK_SIZE>>>(
            acc.data_ptr<double>(),
            total_out.data_ptr<double>(),
            n_unique
        );
        cudaDeviceSynchronize();
    }
    double total = total_out.item<double>();
    double threshold = total * threshold_fraction;

    // Filter: allocate worst-case output
    torch::Tensor out_vals = torch::empty({(int64_t)n_unique}, options_fp64);
    torch::Tensor out_keys = torch::empty({(int64_t)n_unique}, options_i64);
    torch::Tensor out_count = torch::zeros({1}, options_i32);

    {
        int blocks = (n_unique + BLOCK_SIZE - 1) / BLOCK_SIZE;
        q11_filter_kernel<<<blocks, BLOCK_SIZE>>>(
            acc.data_ptr<double>(),
            orig_keys.data_ptr<int64_t>(),
            threshold,
            n_unique,
            out_vals.data_ptr<double>(),
            out_keys.data_ptr<int64_t>(),
            out_count.data_ptr<int32_t>()
        );
        cudaDeviceSynchronize();
    }

    int32_t cnt = out_count.item<int32_t>();
    if (cnt == 0) {
        return {torch::empty({0}, options_i64), torch::empty({0}, options_fp64)};
    }

    out_keys = out_keys.slice(0, 0, cnt).contiguous();
    out_vals = out_vals.slice(0, 0, cnt).contiguous();

    // Sort by value DESC on GPU using argsort
    torch::Tensor sort_idx = torch::argsort(out_vals, /*dim=*/0, /*descending=*/true);
    out_keys = out_keys.index_select(0, sort_idx);
    out_vals = out_vals.index_select(0, sort_idx);

    return {out_keys, out_vals};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q11_launcher", &q11_launcher, "TPC-H Q11 group-by HAVING (CUDA)");
}
'''


def _load_cuda_ext():
    """Compile the CUDA extension once at import time."""
    tmpdir = tempfile.mkdtemp(prefix="q11_cuda_")
    cu_path = os.path.join(tmpdir, "_q11_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q11_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=[
            "-O3",
            "-arch=sm_90",
            "--expt-relaxed-constexpr",
            "--use_fast_math",
        ],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


_EXT = _load_cuda_ext()


def _query_core(
    ps_partkey: torch.Tensor,        # int64, remapped to dense [0..n_unique)
    ps_supplycost: torch.Tensor,     # float64
    ps_availqty: torch.Tensor,       # int64
    orig_keys: torch.Tensor,         # int64, unique partkeys in remap order
    n_unique: int,
    threshold_fraction: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Runs the fused CUDA pipeline:
      - Scatter (supplycost * availqty) into per-partkey accumulators
      - Global reduction to compute total
      - HAVING filter with threshold
      - Sort result by value DESC
    All heavy work is on the GPU via the compiled CUDA extension.
    """
    results = _EXT.q11_launcher(
        ps_partkey.to(torch.int32),
        ps_supplycost,
        ps_availqty,
        orig_keys,
        threshold_fraction,
        n_unique,
    )
    return results[0], results[1]


def run_query(
    tables: dict[str, cudf.DataFrame],
    nation_name: str = "GERMANY",
    threshold_fraction: float = 0.0001,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT ps_partkey, sum(ps_supplycost * ps_availqty) AS value
        FROM partsupp, supplier, nation
        WHERE ps_suppkey = s_suppkey AND s_nationkey = n_nationkey AND n_name = 'GERMANY'
        GROUP BY ps_partkey
        HAVING sum(ps_supplycost * ps_availqty) > (
            SELECT sum(ps_supplycost * ps_availqty) * 0.0001
            FROM partsupp, supplier, nation
            WHERE ps_suppkey = s_suppkey AND s_nationkey = n_nationkey AND n_name = 'GERMANY'
        )
        ORDER BY value DESC;

    Description:
        TPC-H Q11 — Identifies the important stock parts from suppliers in a given
        nation that account for a significant fraction of total supply value.

        Pipeline:
          1. cuDF: filter nation, join supplier<->nation, join partsupp<->supplier
             (small-to-large joins — fast on GPU via cuDF merge).
          2. GPU (CUDA ext): dense scatter-add to per-partkey accumulators,
             global reduction for total, HAVING filter, sort DESC.
             One fused pass over the joined columns — memory-bound on HBM3,
             avoids multiple eager PyTorch passes and intermediate tensors.

        Why faster than reference:
          - Single scatter pass instead of torch.unique + scatter_add (two scans).
          - HAVING threshold computed in the same kernel pipeline, no Python round-trips.
          - Block shared-memory reductions before global atomicAdd.

    Params:
        nation_name (str): nation name filter literal (default 'GERMANY').
        threshold_fraction (float): fraction of total supply value used as HAVING threshold.
    """
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]

    # -- cuDF path: string filter + joins (small dims, fast) ------------------
    filtered_nation = df_nation[df_nation["n_name"] == nation_name][
        ["n_nationkey"]
    ]
    sup_nat = df_supplier[["s_suppkey", "s_nationkey"]].merge(
        filtered_nation, left_on="s_nationkey", right_on="n_nationkey", how="inner"
    )[["s_suppkey"]]

    joined = df_partsupp[["ps_partkey", "ps_suppkey", "ps_supplycost", "ps_availqty"]].merge(
        sup_nat, left_on="ps_suppkey", right_on="s_suppkey", how="inner"
    )[["ps_partkey", "ps_supplycost", "ps_availqty"]]

    if len(joined) == 0:
        return cudf.DataFrame({"ps_partkey": [], "value": []})

    # -- Remap partkey to dense integers for scatter --------------------------
    # cuDF: compute unique partkeys + inverse mapping
    unique_keys_cudf, inverse_cudf = joined["ps_partkey"].factorize()
    # unique_keys_cudf: cudf.Series of unique int64 keys (in order of first appearance)
    # inverse_cudf: cudf.Series of int32 indices into unique_keys_cudf

    # -- Transfer to GPU tensors ----------------------------------------------
    remap_t = torch.as_tensor(inverse_cudf.to_cupy(), dtype=torch.int32)
    cost_t = torch.as_tensor(joined["ps_supplycost"].to_cupy(), dtype=torch.float64)
    qty_t = torch.as_tensor(joined["ps_availqty"].to_cupy(), dtype=torch.int64)
    orig_keys_t = torch.as_tensor(unique_keys_cudf.to_cupy(), dtype=torch.int64)

    n_unique = int(orig_keys_t.shape[0])

    # -- CUDA hot path: scatter + total + filter + sort -----------------------
    keys_t, values_t = _query_core(
        remap_t, cost_t, qty_t, orig_keys_t, n_unique, threshold_fraction
    )

    if keys_t.numel() == 0:
        return cudf.DataFrame({"ps_partkey": [], "value": []})

    return cudf.DataFrame({
        "ps_partkey": keys_t,
        "value": values_t,
    })
