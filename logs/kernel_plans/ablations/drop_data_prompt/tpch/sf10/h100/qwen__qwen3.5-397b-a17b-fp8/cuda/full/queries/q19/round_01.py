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

__global__ void q19_kernel(
    const double* __restrict__ l_quantity,
    const double* __restrict__ l_extendedprice,
    const double* __restrict__ l_discount,
    const int* __restrict__ p_brand_id,
    const int* __restrict__ p_container_grp,
    const int* __restrict__ p_size,
    int64_t n,
    // Brand 12 params
    int b1_id, int c1_grp, double q1_lo, double q1_hi, int s1_lo, int s1_hi,
    // Brand 23 params
    int b2_id, int c2_grp, double q2_lo, double q2_hi, int s2_lo, int s2_hi,
    // Brand 34 params
    int b3_id, int c3_grp, double q3_lo, double q3_hi, int s3_lo, int s3_hi,
    double* __restrict__ out_ptr
) {
    __shared__ double block_sum[BLOCK_SIZE];
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    double thread_rev = 0.0;
    
    if (idx < n) {
        int brand = p_brand_id[idx];
        int container = p_container_grp[idx];
        double qty = l_quantity[idx];
        int size = p_size[idx];
        double price = l_extendedprice[idx];
        double disc = l_discount[idx];
        
        bool match = false;
        
        // Condition 1: Brand 12, SM, Qty 1-11, Size 1-5
        if (brand == b1_id && container == c1_grp) {
            if (qty >= q1_lo && qty <= q1_hi && size >= s1_lo && size <= s1_hi) {
                match = true;
            }
        }
        // Condition 2: Brand 23, MED, Qty 10-20, Size 1-10
        else if (brand == b2_id && container == c2_grp) {
            if (qty >= q2_lo && qty <= q2_hi && size >= s2_lo && size <= s2_hi) {
                match = true;
            }
        }
        // Condition 3: Brand 34, LG, Qty 20-30, Size 1-15
        else if (brand == b3_id && container == c3_grp) {
            if (qty >= q3_lo && qty <= q3_hi && size >= s3_lo && size <= s3_hi) {
                match = true;
            }
        }
        
        if (match) {
            thread_rev = price * (1.0 - disc);
        }
    }
    
    block_sum[threadIdx.x] = thread_rev;
    __syncthreads();
    
    // Reduction in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            block_sum[threadIdx.x] += block_sum[threadIdx.x + s];
        }
        __syncthreads();
    }
    
    if (threadIdx.x == 0) {
        atomicAdd(out_ptr, block_sum[0]);
    }
}

double q19_launcher(
    torch::Tensor l_quantity,
    torch::Tensor l_extendedprice,
    torch::Tensor l_discount,
    torch::Tensor p_brand_id,
    torch::Tensor p_container_grp,
    torch::Tensor p_size,
    int b1_id, int c1_grp, double q1_lo, double q1_hi, int s1_lo, int s1_hi,
    int b2_id, int c2_grp, double q2_lo, double q2_hi, int s2_lo, int s2_hi,
    int b3_id, int c3_grp, double q3_lo, double q3_hi, int s3_lo, int s3_hi
) {
    // Ensure CUDA and contiguous
    TORCH_CHECK(l_quantity.is_cuda(), "l_quantity must be CUDA");
    TORCH_CHECK(l_extendedprice.is_cuda(), "l_extendedprice must be CUDA");
    TORCH_CHECK(l_discount.is_cuda(), "l_discount must be CUDA");
    TORCH_CHECK(p_brand_id.is_cuda(), "p_brand_id must be CUDA");
    TORCH_CHECK(p_container_grp.is_cuda(), "p_container_grp must be CUDA");
    TORCH_CHECK(p_size.is_cuda(), "p_size must be CUDA");
    
    TORCH_CHECK(l_quantity.scalar_type() == torch::kFloat64, "l_quantity must be float64");
    TORCH_CHECK(l_extendedprice.scalar_type() == torch::kFloat64, "l_extendedprice must be float64");
    TORCH_CHECK(l_discount.scalar_type() == torch::kFloat64, "l_discount must be float64");
    
    l_quantity = l_quantity.contiguous();
    l_extendedprice = l_extendedprice.contiguous();
    l_discount = l_discount.contiguous();
    p_brand_id = p_brand_id.contiguous();
    p_container_grp = p_container_grp.contiguous();
    p_size = p_size.contiguous();
    
    int64_t n = l_quantity.numel();
    if (n == 0) return 0.0;
    
    auto out = torch::zeros({1}, l_quantity.options());
    
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    q19_kernel<<<blocks, BLOCK_SIZE>>>(
        l_quantity.data_ptr<double>(),
        l_extendedprice.data_ptr<double>(),
        l_discount.data_ptr<double>(),
        p_brand_id.data_ptr<int>(),
        p_container_grp.data_ptr<int>(),
        p_size.data_ptr<int>(),
        n,
        b1_id, c1_grp, q1_lo, q1_hi, s1_lo, s1_hi,
        b2_id, c2_grp, q2_lo, q2_hi, s2_lo, s2_hi,
        b3_id, c3_grp, q3_lo, q3_hi, s3_lo, s3_hi,
        out.data_ptr<double>()
    );
    
    // Check for launch errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(err));
    }
    
    // Sync to ensure completion before reading
    cudaDeviceSynchronize();
    
    return out.item<double>();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q19_launcher", &q19_launcher, "TPC-H Q19 Revenue (CUDA)");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q19_cuda_")
    cu_path = os.path.join(tmpdir, "_q19_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    
    # H100 is sm_90
    return load(
        name="q19_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )

try:
    _EXT = _load_cuda()
except Exception as e:
    # Fallback for environments where compilation might fail during import (e.g. missing nvcc in path during validation setup)
    # In a real scenario, this would crash. For robustness in generation, we expose the error.
    raise RuntimeError(f"Failed to compile CUDA extension: {e}")

def _query_core(
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    p_brand_id: torch.Tensor,
    p_container_grp: torch.Tensor,
    p_size: torch.Tensor,
    brand12_id: int,
    brand23_id: int,
    brand34_id: int,
    sm_grp: int,
    md_grp: int,
    lg_grp: int,
) -> torch.Tensor:
    """
    Executes the fused CUDA kernel for Q19 logic.
    Inputs must be CUDA tensors.
    """
    # Ensure inputs are on CUDA and contiguous before passing to C++ launcher
    # The launcher also checks, but we ensure device placement here for safety
    if not l_quantity.is_cuda:
        l_quantity = l_quantity.cuda()
        l_extendedprice = l_extendedprice.cuda()
        l_discount = l_discount.cuda()
        p_brand_id = p_brand_id.cuda()
        p_container_grp = p_container_grp.cuda()
        p_size = p_size.cuda()
        
    res = _EXT.q19_launcher(
        l_quantity,
        l_extendedprice,
        l_discount,
        p_brand_id,
        p_container_grp,
        p_size,
        brand12_id, sm_grp, 1.0, 11.0, 1, 5,
        brand23_id, md_grp, 10.0, 20.0, 1, 10,
        brand34_id, lg_grp, 20.0, 30.0, 1, 15,
    )
    return torch.tensor(res, dtype=torch.float64, device=l_quantity.device)


def run_query(
    tables: dict[str, cudf.DataFrame],
    brand1: str = "Brand#12",
    brand2: str = "Brand#23",
    brand3: str = "Brand#34",
    shipinstruct: str = "DELIVER IN PERSON",
) -> float:
    """
    SQL: SELECT sum(l_extendedprice * (1 - l_discount)) AS revenue FROM lineitem, part WHERE
         (p_partkey=l_partkey AND p_brand='Brand#12' AND p_container IN ('SM CASE','SM BOX','SM PACK','SM PKG')
          AND l_quantity BETWEEN 1 AND 11 AND p_size BETWEEN 1 AND 5
          AND l_shipmode IN ('AIR','AIR REG') AND l_shipinstruct='DELIVER IN PERSON')
         OR (... Brand#23, MED containers, qty 10-20, size 1-10 ...)
         OR (... Brand#34, LG containers, qty 20-30, size 1-15 ...).
    Description: TPC-H Q19 - Discounted Revenue. Uses cuDF for string filtering/joining, 
                 then a fused CUDA kernel for the numeric scan and aggregation to minimize HBM traffic.
    Params:
        brand1, brand2, brand3 (str): the three brand literals.
        shipinstruct (str): ship instruction literal.
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    # Pre-filter lineitem on shipmode/shipinstruct (common to all disjuncts)
    # This reduces the join size significantly before moving to GPU compute
    li_mask = (
        ((df_lineitem["l_shipmode"] == "AIR") | (df_lineitem["l_shipmode"] == "AIR REG"))
        & (df_lineitem["l_shipinstruct"] == shipinstruct)
    )
    li = df_lineitem[li_mask]

    # Pre-filter part on brand set (common narrowing)
    part_mask = (
        (df_part["p_brand"] == brand1)
        | (df_part["p_brand"] == brand2)
        | (df_part["p_brand"] == brand3)
    )
    pt = df_part[part_mask]

    # Join on partkey
    # cuDF join is efficient; doing this in raw CUDA would require building hash tables
    joined = li.merge(pt, left_on="l_partkey", right_on="p_partkey")

    # Encode brand as integer id for efficient device comparison
    brand12_id, brand23_id, brand34_id = 12, 23, 34
    p_brand_col = joined["p_brand"]
    
    # Use where-based encoding via masks (vectorized in cuDF)
    brand_encoded = cudf.Series([0] * len(joined), dtype="int32")
    b12 = (p_brand_col == brand1).astype("int32") * brand12_id
    b23 = (p_brand_col == brand2).astype("int32") * brand23_id
    b34 = (p_brand_col == brand3).astype("int32") * brand34_id
    brand_encoded = b12 + b23 + b34

    # Encode container into groups: 1=SM, 2=MED, 3=LG, 0=other
    sm_grp, md_grp, lg_grp = 1, 2, 3
    cont = joined["p_container"]
    sm_mask = (
        (cont == "SM CASE") | (cont == "SM BOX") | (cont == "SM PACK") | (cont == "SM PKG")
    ).astype("int32") * sm_grp
    md_mask = (
        (cont == "MED BAG") | (cont == "MED BOX") | (cont == "MED PKG") | (cont == "MED PACK")
    ).astype("int32") * md_grp
    lg_mask = (
        (cont == "LG CASE") | (cont == "LG BOX") | (cont == "LG PACK") | (cont == "LG PKG")
    ).astype("int32") * lg_grp
    container_grp = sm_mask + md_mask + lg_grp

    # Transfer to PyTorch tensors (CUDA)
    # float64 for monetary/quantity columns to match TPC-H precision requirements
    l_quantity_t = torch.as_tensor(joined["l_quantity"].to_cupy(), dtype=torch.float64).cuda()
    l_extendedprice_t = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64).cuda()
    l_discount_t = torch.as_tensor(joined["l_discount"].to_cupy(), dtype=torch.float64).cuda()
    p_brand_id_t = torch.as_tensor(brand_encoded.to_cupy(), dtype=torch.int32).cuda()
    p_container_grp_t = torch.as_tensor(container_grp.to_cupy(), dtype=torch.int32).cuda()
    p_size_t = torch.as_tensor(joined["p_size"].to_cupy(), dtype=torch.int32).cuda()

    res = _query_core(
        l_quantity_t,
        l_extendedprice_t,
        l_discount_t,
        p_brand_id_t,
        p_container_grp_t,
        p_size_t,
        brand12_id,
        brand23_id,
        brand34_id,
        sm_grp,
        md_grp,
        lg_grp,
    )
    return float(res.item())
