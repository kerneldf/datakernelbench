import os
import tempfile
import torch
import cudf
import cupy as cp
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 512

// Scatter: acc[remap[i]] += cost[i] * qty[i]
__global__ void q11_scatter_kernel(
    const int32_t* __restrict__ remap_ptr,
    const double*  __restrict__ cost_ptr,
    const int64_t* __restrict__ qty_ptr,
    double*        __restrict__ acc_ptr,
    int64_t n_elements
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    // Grid-stride loop for better utilization
    for (; idx < n_elements; idx += (int64_t)blockDim.x * gridDim.x) {
        double val = cost_ptr[idx] * (double)qty_ptr[idx];
        atomicAdd(&acc_ptr[remap_ptr[idx]], val);
    }
}

// Block-reduce acc_ptr into a single double
__global__ void q11_total_kernel(
    const double* __restrict__ acc_ptr,
    double*        __restrict__ out_ptr,
    int32_t n_unique
) {
    __shared__ double sdata[BLOCK_SIZE];
    int tid = threadIdx.x;
    double val = 0.0;
    // Grid-stride accumulate
    for (int64_t gid = (int64_t)blockIdx.x * blockDim.x + tid;
         gid < n_unique;
         gid += (int64_t)blockDim.x * gridDim.x) {
        val += acc_ptr[gid];
    }
    sdata[tid] = val;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(out_ptr, sdata[0]);
}

// HAVING filter + compact
__global__ void q11_filter_kernel(
    const double*  __restrict__ acc_ptr,
    const int64_t* __restrict__ orig_keys_ptr,
    double threshold,
    int32_t n_unique,
    double*   __restrict__ out_vals_ptr,
    int64_t*  __restrict__ out_keys_ptr,
    int32_t*  __restrict__ out_count_ptr
) {
    __shared__ double  svals[BLOCK_SIZE];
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

std::vector<torch::Tensor> q11_launcher(
    torch::Tensor remap,
    torch::Tensor supplycost,
    torch::Tensor availqty,
    torch::Tensor orig_keys,
    double threshold_fraction,
    int32_t n_unique
) {
    TORCH_CHECK(supplycost.scalar_type() == torch::kFloat64);
    TORCH_CHECK(availqty.scalar_type()   == torch::kInt64);
    TORCH_CHECK(remap.scalar_type()      == torch::kInt32);
    TORCH_CHECK(orig_keys.scalar_type()  == torch::kInt64);

    // Tensors already on CUDA and contiguous from host
    int64_t n = supplycost.numel();

    auto fp64_opts = torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCUDA);
    auto i64_opts  = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);
    auto i32_opts  = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);

    torch::Tensor acc = torch::zeros({(int64_t)n_unique}, fp64_opts);

    // Scatter: use 132 SMs * 4 blocks each
    {
        int grid = min((int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE), 132 * 4);
        q11_scatter_kernel<<<grid, BLOCK_SIZE>>>(
            remap.data_ptr<int32_t>(),
            supplycost.data_ptr<double>(),
            availqty.data_ptr<int64_t>(),
            acc.data_ptr<double>(),
            n
        );
    }

    // Total sum
    torch::Tensor total_out = torch::zeros({1}, fp64_opts);
    {
        int grid = min((n_unique + BLOCK_SIZE - 1) / BLOCK_SIZE, 132);
        q11_total_kernel<<<grid, BLOCK_SIZE>>>(
            acc.data_ptr<double>(),
            total_out.data_ptr<double>(),
            n_unique
        );
    }

    // Need to sync before reading total
    cudaDeviceSynchronize();
    double total = total_out.item<double>();
    double threshold = total * threshold_fraction;

    // Filter
    torch::Tensor out_vals  = torch::empty({(int64_t)n_unique}, fp64_opts);
    torch::Tensor out_keys  = torch::empty({(int64_t)n_unique}, i64_opts);
    torch::Tensor out_count = torch::zeros({1}, i32_opts);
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
        return {torch::empty({0}, i64_opts), torch::empty({0}, fp64_opts)};
    }

    out_keys = out_keys.slice(0, 0, cnt).contiguous();
    out_vals = out_vals.slice(0, 0, cnt).contiguous();

    // Sort DESC
    torch::Tensor sort_idx = torch::argsort(out_vals, 0, true);
    out_keys = out_keys.index_select(0, sort_idx);
    out_vals = out_vals.index_select(0, sort_idx);

    return {out_keys, out_vals};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q11_launcher", &q11_launcher, "TPC-H Q11 group-by HAVING (CUDA)");
}
'''


def _load_cuda_ext():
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
        extra_cuda_cflags=["-O3", "-arch=sm_90", "--expt-relaxed-constexpr"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


_EXT = _load_cuda_ext()


def _to_cupy(arr) -> cp.ndarray:
    """Convert cudf factorize output (cupy or numpy) to cupy ndarray."""
    if isinstance(arr, cp.ndarray):
        return arr
    return cp.asarray(arr)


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
        TPC-H Q11 - Identifies parts contributing significantly to the total
        supply cost value for suppliers in a given nation.

        Pipeline:
          1. cuDF: nation filter + joins (GPU, string-based small dims).
          2. cuDF factorize: dense remap of ps_partkey -> [0..n_unique).
          3. CUDA hot path: grid-stride scatter-add into dense accumulators,
             block-reduce for total, HAVING filter compact, argsort DESC.
             Faster: fewer passes, block shm reductions, no Python round-trips
             inside the numeric hot path.

    Params:
        nation_name (str): nation name filter (default 'GERMANY').
        threshold_fraction (float): HAVING threshold fraction (default 0.0001).
    """
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]
    df_nation   = tables["nation"]

    # cuDF joins (small dims, GPU merge)
    filtered_nation = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    sup_nat = df_supplier[["s_suppkey", "s_nationkey"]].merge(
        filtered_nation, left_on="s_nationkey", right_on="n_nationkey", how="inner"
    )[["s_suppkey"]]

    joined = df_partsupp[["ps_partkey", "ps_suppkey", "ps_supplycost", "ps_availqty"]].merge(
        sup_nat, left_on="ps_suppkey", right_on="s_suppkey", how="inner"
    )[["ps_partkey", "ps_supplycost", "ps_availqty"]]

    if len(joined) == 0:
        return cudf.DataFrame({"ps_partkey": [], "value": []})

    # cuDF factorize -> dense integer codes
    codes, uniques = joined["ps_partkey"].factorize()

    # codes/uniques may be cupy arrays or numpy arrays depending on cudf version
    codes_cp   = _to_cupy(codes).astype(cp.int32)
    if hasattr(uniques, 'values'):
        uniques_cp = _to_cupy(uniques.values).astype(cp.int64)
    else:
        uniques_cp = _to_cupy(uniques).astype(cp.int64)

    # Build GPU tensors (already on CUDA device via cupy)
    remap_t     = torch.as_tensor(codes_cp,    dtype=torch.int32)
    cost_t      = torch.as_tensor(joined["ps_supplycost"].to_cupy(), dtype=torch.float64)
    qty_t       = torch.as_tensor(joined["ps_availqty"].to_cupy(),   dtype=torch.int64)
    orig_keys_t = torch.as_tensor(uniques_cp,  dtype=torch.int64)

    n_unique = int(orig_keys_t.shape[0])

    results = _EXT.q11_launcher(
        remap_t.contiguous(),
        cost_t.contiguous(),
        qty_t.contiguous(),
        orig_keys_t.contiguous(),
        threshold_fraction,
        n_unique,
    )
    keys_t, values_t = results[0], results[1]

    if keys_t.numel() == 0:
        return cudf.DataFrame({"ps_partkey": [], "value": []})

    return cudf.DataFrame({
        "ps_partkey": keys_t,
        "value":      values_t,
    })
