import os
import tempfile
import torch
import cudf
from torch.utils.cpp_extension import load

# ---------------------------------------------------------------------------
# CUDA device code: fused group-by aggregation for TPC-H Q11
#
# Hot path is memory-bound: we read ps_partkey, ps_supplycost, ps_availqty
# and accumulate value = supplycost * availqty per partkey.
#
# Strategy:
#   1. One fused pass: compute value = supplycost * availqty, accumulate into
#      a hash-table of (partkey -> sum_value) using atomic double adds.
#   2. A second kernel applies the HAVING filter and collects results.
#   3. Sorting is done on the host (torch.argsort) since N groups is small.
#
# Hash table approach: open-addressing with linear probing, size = next power
# of 2 >= n_rows (over-provisioned to keep load factor < 0.5 for speed).
# ---------------------------------------------------------------------------

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <stdint.h>
#include <math.h>

#define BLOCK_SIZE 1024
#define EMPTY_KEY  ((int64_t)(-1))

// -------------------------------------------------------------------------
// Kernel 1: scatter-accumulate into a fixed-size hash table
//   keys[i]   : ps_partkey (int64)
//   supply[i] : ps_supplycost (double)
//   avail[i]  : ps_availqty (double, cast from int64 in launcher)
//   ht_keys   : hash table keys, initialised to EMPTY_KEY
//   ht_vals   : hash table values, initialised to 0.0
//   ht_size   : must be a power of 2
//   n         : number of input rows
// -------------------------------------------------------------------------
__global__ void q11_scatter_kernel(
    const int64_t* __restrict__ keys,
    const double*  __restrict__ supply,
    const double*  __restrict__ avail,
    int64_t*       __restrict__ ht_keys,
    double*        __restrict__ ht_vals,
    int64_t        ht_size,
    int64_t        n
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double val = supply[idx] * avail[idx];
    int64_t key = keys[idx];

    // Open addressing with linear probing
    int64_t mask = ht_size - 1;
    int64_t slot = (int64_t)((uint64_t)(key * 2654435761ULL) & (uint64_t)mask);

    while (true) {
        int64_t existing = atomicCAS(
            (unsigned long long*)&ht_keys[slot],
            (unsigned long long)EMPTY_KEY,
            (unsigned long long)key
        );
        if (existing == EMPTY_KEY || existing == key) {
            // We own this slot
            atomicAdd(&ht_vals[slot], val);
            return;
        }
        // Collision: linear probe
        slot = (slot + 1) & mask;
    }
}

// -------------------------------------------------------------------------
// Kernel 2: sum all ht_vals into a single global accumulator
// -------------------------------------------------------------------------
__global__ void q11_total_kernel(
    const double*  __restrict__ ht_vals,
    const int64_t* __restrict__ ht_keys,
    double*        __restrict__ total,
    int64_t        ht_size
) {
    __shared__ double sdata[BLOCK_SIZE];
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    double myval = 0.0;
    if (idx < ht_size && ht_keys[idx] != EMPTY_KEY) {
        myval = ht_vals[idx];
    }
    sdata[threadIdx.x] = myval;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s)
            sdata[threadIdx.x] += sdata[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0)
        atomicAdd(total, sdata[0]);
}

// -------------------------------------------------------------------------
// Main launcher: returns (out_keys, out_vals) tensors after HAVING filter
// -------------------------------------------------------------------------
std::vector<torch::Tensor> q11_launcher(
    torch::Tensor keys,      // int64, 1D, CUDA
    torch::Tensor supply,    // float64, 1D, CUDA
    torch::Tensor avail,     // float64, 1D, CUDA
    double        threshold_fraction
) {
    TORCH_CHECK(keys.is_cuda(),   "keys must be CUDA");
    TORCH_CHECK(supply.is_cuda(), "supply must be CUDA");
    TORCH_CHECK(avail.is_cuda(),  "avail must be CUDA");
    TORCH_CHECK(keys.scalar_type()   == torch::kInt64,   "keys must be int64");
    TORCH_CHECK(supply.scalar_type() == torch::kFloat64, "supply must be float64");
    TORCH_CHECK(avail.scalar_type()  == torch::kFloat64, "avail must be float64");

    keys   = keys.contiguous();
    supply = supply.contiguous();
    avail  = avail.contiguous();

    int64_t n = keys.numel();
    if (n == 0) {
        auto empty_k = torch::empty({0}, torch::TensorOptions().dtype(torch::kInt64).device(keys.device()));
        auto empty_v = torch::empty({0}, torch::TensorOptions().dtype(torch::kFloat64).device(keys.device()));
        return {empty_k, empty_v};
    }

    // Hash table size: next power of 2 >= 2*n (load factor <= 0.5)
    int64_t ht_size = 1;
    while (ht_size < 2 * n) ht_size <<= 1;

    auto ht_keys = torch::full({ht_size},
        (int64_t)EMPTY_KEY,
        torch::TensorOptions().dtype(torch::kInt64).device(keys.device()));
    auto ht_vals = torch::zeros({ht_size},
        torch::TensorOptions().dtype(torch::kFloat64).device(keys.device()));

    // Kernel 1: scatter-accumulate
    int64_t blocks1 = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    q11_scatter_kernel<<<(int)blocks1, BLOCK_SIZE>>>(
        keys.data_ptr<int64_t>(),
        supply.data_ptr<double>(),
        avail.data_ptr<double>(),
        ht_keys.data_ptr<int64_t>(),
        ht_vals.data_ptr<double>(),
        ht_size,
        n
    );

    // Kernel 2: compute global total
    auto total_t = torch::zeros({1},
        torch::TensorOptions().dtype(torch::kFloat64).device(keys.device()));
    int64_t blocks2 = (ht_size + BLOCK_SIZE - 1) / BLOCK_SIZE;
    q11_total_kernel<<<(int)blocks2, BLOCK_SIZE>>>(
        ht_vals.data_ptr<double>(),
        ht_keys.data_ptr<int64_t>(),
        total_t.data_ptr<double>(),
        ht_size
    );

    // Copy total to host to compute threshold
    double total_val = total_t.item<double>();
    double threshold = total_val * threshold_fraction;

    // Apply HAVING filter on host via PyTorch masking (small result)
    auto valid_mask = (ht_keys != EMPTY_KEY) & (ht_vals > threshold);
    auto out_keys   = ht_keys.masked_select(valid_mask);
    auto out_vals   = ht_vals.masked_select(valid_mask);

    return {out_keys, out_vals};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q11_launcher", &q11_launcher,
          "TPC-H Q11 group-by aggregation with HAVING filter (CUDA)");
}
'''


def _load_cuda():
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
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


_EXT = _load_cuda()  # compile once at module import


def _query_core(
    ps_partkey: torch.Tensor,
    ps_supplycost: torch.Tensor,
    ps_availqty: torch.Tensor,
    threshold_fraction: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Fused CUDA group-by + HAVING for TPC-H Q11.

    Runs entirely on GPU:
      1. q11_scatter_kernel: one fused pass, open-addressing hash table,
         accumulates value=supplycost*availqty per partkey via atomicAdd.
         Memory-bound: single read of all three columns.
      2. q11_total_kernel: block-shared-memory reduce → one atomicAdd/block
         to compute the global sum for the HAVING threshold.
      3. HAVING mask applied on GPU via PyTorch indexing (tiny output).
      4. argsort for ORDER BY on GPU.

    Returns:
        (filtered_keys, filtered_values) sorted by value DESC.
    """
    # Ensure correct dtypes and CUDA placement
    if ps_partkey.dtype != torch.int64:
        ps_partkey = ps_partkey.to(torch.int64)
    if ps_supplycost.dtype != torch.float64:
        ps_supplycost = ps_supplycost.to(torch.float64)
    if ps_availqty.dtype != torch.float64:
        ps_availqty = ps_availqty.to(torch.float64)

    # Launch CUDA kernels: returns (out_keys, out_vals) after HAVING filter
    results = _EXT.q11_launcher(
        ps_partkey, ps_supplycost, ps_availqty, threshold_fraction
    )
    filtered_keys: torch.Tensor = results[0]
    filtered_values: torch.Tensor = results[1]

    if filtered_values.numel() == 0:
        return filtered_keys, filtered_values

    # ORDER BY value DESC
    sort_idx = torch.argsort(filtered_values, descending=True)
    return filtered_keys[sort_idx], filtered_values[sort_idx]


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
    Description: TPC-H Q11 - Identifies parts contributing significantly to the total
                 supply cost value for suppliers in a given nation.
    Params:
        nation_name (str): nation name filter literal.
        threshold_fraction (float): fractional threshold used in HAVING clause.
    """
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]

    # Filter nation
    filtered_nation = df_nation[df_nation["n_name"] == nation_name]

    # Join supplier <-> nation
    sup_nat = df_supplier.merge(
        filtered_nation, left_on="s_nationkey", right_on="n_nationkey"
    )

    # Join partsupp <-> (supplier <-> nation)
    joined = df_partsupp.merge(sup_nat, left_on="ps_suppkey", right_on="s_suppkey")

    ps_partkey_t = torch.as_tensor(joined["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_supplycost_t = torch.as_tensor(joined["ps_supplycost"].to_cupy(), dtype=torch.float64)
    ps_availqty_t = torch.as_tensor(joined["ps_availqty"].to_cupy(), dtype=torch.float64)

    keys_t, values_t = _query_core(
        ps_partkey_t, ps_supplycost_t, ps_availqty_t, threshold_fraction
    )

    return cudf.DataFrame({
        "ps_partkey": keys_t,
        "value": values_t,
    })
