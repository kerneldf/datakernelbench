import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 1024

__global__ void q11_agg_kernel(
    const int64_t* __restrict__ partkey_ptr,
    const double* __restrict__ cost_ptr,
    const double* __restrict__ qty_ptr,
    double* __restrict__ accum_ptr,
    double* __restrict__ total_ptr,
    int64_t n_elements
) {
    __shared__ double block_total[BLOCK_SIZE];
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    double thread_val = 0.0;
    if (idx < n_elements) {
        double c = cost_ptr[idx];
        double q = qty_ptr[idx];
        thread_val = c * q;
        
        int64_t pk = partkey_ptr[idx];
        // atomicAdd on double is supported on SM_60+
        atomicAdd(&accum_ptr[pk], thread_val);
    }
    
    block_total[threadIdx.x] = thread_val;
    __syncthreads();
    
    // Block reduction
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            block_total[threadIdx.x] += block_total[threadIdx.x + s];
        }
        __syncthreads();
    }
    
    if (threadIdx.x == 0) {
        atomicAdd(total_ptr, block_total[0]);
    }
}

std::vector<torch::Tensor> q11_launcher(
    torch::Tensor partkey,
    torch::Tensor cost,
    torch::Tensor qty,
    int64_t max_partkey,
    double threshold_fraction
) {
    TORCH_CHECK(partkey.scalar_type() == torch::kInt64, "partkey must be int64");
    TORCH_CHECK(cost.scalar_type() == torch::kFloat64, "cost must be float64");
    TORCH_CHECK(qty.scalar_type() == torch::kFloat64, "qty must be float64");
    TORCH_CHECK(partkey.is_cuda(), "partkey must be CUDA");
    
    // Ensure contiguous
    partkey = partkey.contiguous();
    cost = cost.contiguous();
    qty = qty.contiguous();
    
    int64_t n = partkey.numel();
    
    // Accumulator array: 1-based indexing for partkeys, size max_partkey + 1
    auto accum_opts = torch::TensorOptions().dtype(torch::kFloat64).device(partkey.device());
    torch::Tensor accum = torch::zeros({max_partkey + 1}, accum_opts);
    
    // Total sum scalar
    torch::Tensor total = torch::zeros({1}, accum_opts);
    
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    q11_agg_kernel<<<blocks, BLOCK_SIZE>>>(
        partkey.data_ptr<int64_t>(),
        cost.data_ptr<double>(),
        qty.data_ptr<double>(),
        accum.data_ptr<double>(),
        total.data_ptr<double>(),
        n
    );
    
    // Check for errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(err));
    }
    
    // Compute threshold
    double total_val = total.item<double>();
    double threshold = total_val * threshold_fraction;
    
    // Filter and collect on GPU using PyTorch ops (fast enough for ~2M elements)
    // We return accum and threshold to let Python handle filtering/sorting 
    // to keep CUDA code simple and robust, or we can do it here.
    // To minimize host-device sync, we return accum and total.
    // But the reference returns sorted keys/values.
    // Let's return accum and total, and let Python do the mask/sort.
    // Actually, to match _query_core signature, we should return keys, values.
    // But doing sparse extraction in C++ is verbose. 
    // Optimization: Return accum tensor. Python will do nonzero, filter, sort.
    // This is still faster than reference because we avoided unique+scatter.
    
    return {accum, total};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q11_launcher", &q11_launcher, "TPC-H Q11 Aggregation (CUDA)");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q11_cuda_")
    cu_path = os.path.join(tmpdir, "_q11_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    
    # H100 is sm_90
    return load(
        name="q11_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()

def _query_core(
    ps_partkey: torch.Tensor,
    ps_supplycost: torch.Tensor,
    ps_availqty: torch.Tensor,
    threshold_fraction: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Optimized CUDA aggregation for Q11.
    Replaces torch.unique + scatter_add with direct atomic accumulation into a dense array.
    This avoids sorting and intermediate index tensors, reducing memory traffic.
    """
    # Ensure inputs are on CUDA and contiguous
    if not ps_partkey.is_cuda:
        ps_partkey = ps_partkey.cuda()
    if not ps_supplycost.is_cuda:
        ps_supplycost = ps_supplycost.cuda()
    if not ps_availqty.is_cuda:
        ps_availqty = ps_availqty.cuda()
        
    ps_partkey = ps_partkey.contiguous()
    ps_supplycost = ps_supplycost.contiguous()
    ps_availqty = ps_availqty.contiguous()
    
    # Determine max partkey for accumulator size
    # torch.max is fast on GPU
    max_pk = ps_partkey.max().item()
    
    # Launch CUDA kernel
    # Returns [accum_tensor, total_tensor]
    accum, total = _EXT.q11_launcher(
        ps_partkey, ps_supplycost, ps_availqty, int(max_pk), threshold_fraction
    )
    
    total_val = total.item()
    threshold = total_val * threshold_fraction
    
    # Filter: value > threshold
    # accum is dense array where index = partkey
    # We need to extract indices where accum > threshold
    mask = accum > threshold
    
    # Get partkeys (indices) where mask is true
    # nonzero returns coordinates, we need the indices themselves
    # Since accum is 1D, nonzero(as_tuple=True)[0] gives the indices
    filtered_keys = torch.nonzero(mask, as_tuple=True)[0]
    filtered_values = accum[mask]
    
    # Sort by value DESC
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
                 Optimized with fused CUDA kernel for aggregation (atomicAdd into dense array)
                 instead of torch.unique + scatter_add, reducing memory passes and temporaries.
    Params:
        tables (dict[str, cudf.DataFrame]): Input tables (partsupp, supplier, nation).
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

    # Convert to PyTorch tensors on GPU
    # Use float64 for monetary calculations to match reference precision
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
