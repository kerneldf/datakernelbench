import os
import tempfile
import torch
import cudf
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 1024

__global__ void q19_kernel(
    const double* __restrict__ qty_ptr,
    const double* __restrict__ price_ptr,
    const double* __restrict__ disc_ptr,
    const int32_t* __restrict__ brand_ptr,
    const int32_t* __restrict__ container_ptr,
    const int32_t* __restrict__ size_ptr,
    double* __restrict__ out_ptr,
    int64_t n
) {
    __shared__ double block_sum[BLOCK_SIZE];
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    double my_rev = 0.0;
    if (idx < n) {
        double q = qty_ptr[idx];
        double p = price_ptr[idx];
        double d = disc_ptr[idx];
        int32_t b = brand_ptr[idx];
        int32_t c = container_ptr[idx];
        int32_t s = size_ptr[idx];
        
        bool match = false;
        // Cond 1: Brand 12, SM (1), Qty 1-11, Size 1-5
        if (b == 12 && c == 1 && q >= 1.0 && q <= 11.0 && s >= 1 && s <= 5) {
            match = true;
        }
        // Cond 2: Brand 23, MED (2), Qty 10-20, Size 1-10
        else if (b == 23 && c == 2 && q >= 10.0 && q <= 20.0 && s >= 1 && s <= 10) {
            match = true;
        }
        // Cond 3: Brand 34, LG (3), Qty 20-30, Size 1-15
        else if (b == 34 && c == 3 && q >= 20.0 && q <= 30.0 && s >= 1 && s <= 15) {
            match = true;
        }
        
        if (match) {
            my_rev = p * (1.0 - d);
        }
    }
    
    block_sum[threadIdx.x] = my_rev;
    __syncthreads();
    
    // Reduce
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
    torch::Tensor qty,
    torch::Tensor price,
    torch::Tensor disc,
    torch::Tensor brand,
    torch::Tensor container,
    torch::Tensor size
) {
    TORCH_CHECK(qty.scalar_type() == torch::kFloat64);
    TORCH_CHECK(price.scalar_type() == torch::kFloat64);
    TORCH_CHECK(disc.scalar_type() == torch::kFloat64);
    TORCH_CHECK(brand.scalar_type() == torch::kInt32);
    TORCH_CHECK(container.scalar_type() == torch::kInt32);
    TORCH_CHECK(size.scalar_type() == torch::kInt32);
    
    if (!qty.is_cuda()) qty = qty.cuda();
    if (!price.is_cuda()) price = price.cuda();
    if (!disc.is_cuda()) disc = disc.cuda();
    if (!brand.is_cuda()) brand = brand.cuda();
    if (!container.is_cuda()) container = container.cuda();
    if (!size.is_cuda()) size = size.cuda();
    
    qty = qty.contiguous();
    price = price.contiguous();
    disc = disc.contiguous();
    brand = brand.contiguous();
    container = container.contiguous();
    size = size.contiguous();
    
    int64_t n = qty.numel();
    auto out = torch::zeros({1}, qty.options());
    
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    q19_kernel<<<blocks, BLOCK_SIZE>>>(
        qty.data_ptr<double>(),
        price.data_ptr<double>(),
        disc.data_ptr<double>(),
        brand.data_ptr<int32_t>(),
        container.data_ptr<int32_t>(),
        size.data_ptr<int32_t>(),
        out.data_ptr<double>(),
        n
    );
    
    cudaDeviceSynchronize();
    return out.item<double>();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q19_launcher", &q19_launcher, "TPC-H Q19 Revenue");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q19_cuda_")
    cu_path = os.path.join(tmpdir, "_q19_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q19_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )

_EXT = _load_cuda()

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
    Description: TPC-H Q19 - Discounted Revenue. Uses fused CUDA kernel for filter+project+aggregate 
                 to minimize HBM traffic compared to multiple PyTorch tensor operations.
                 cuDF handles joins and string filtering; CUDA handles numeric filtering and summation.
    Params:
        brand1, brand2, brand3 (str): the three brand literals.
        shipinstruct (str): ship instruction literal.
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    # Pre-filter lineitem on shipmode/shipinstruct (common to all disjuncts)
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
    joined = li.merge(pt, left_on="l_partkey", right_on="p_partkey")
    
    if len(joined) == 0:
        return 0.0

    # Encode brand as integer id (12, 23, 34)
    p_brand_col = joined["p_brand"]
    brand_encoded = (
        (p_brand_col == brand1).astype("int32") * 12 +
        (p_brand_col == brand2).astype("int32") * 23 +
        (p_brand_col == brand3).astype("int32") * 34
    )

    # Encode container into groups: 1=SM, 2=MED, 3=LG, 0=other
    cont = joined["p_container"]
    sm_mask = (
        (cont == "SM CASE") | (cont == "SM BOX") | (cont == "SM PACK") | (cont == "SM PKG")
    ).astype("int32") * 1
    md_mask = (
        (cont == "MED BAG") | (cont == "MED BOX") | (cont == "MED PKG") | (cont == "MED PACK")
    ).astype("int32") * 2
    lg_mask = (
        (cont == "LG CASE") | (cont == "LG BOX") | (cont == "LG PACK") | (cont == "LG PKG")
    ).astype("int32") * 3
    container_grp = sm_mask + md_mask + lg_mask

    # Transfer to GPU tensors
    l_quantity_t = torch.as_tensor(joined["l_quantity"].to_cupy(), dtype=torch.float64)
    l_extendedprice_t = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_discount_t = torch.as_tensor(joined["l_discount"].to_cupy(), dtype=torch.float64)
    p_brand_id_t = torch.as_tensor(brand_encoded.to_cupy(), dtype=torch.int32)
    p_container_grp_t = torch.as_tensor(container_grp.to_cupy(), dtype=torch.int32)
    p_size_t = torch.as_tensor(joined["p_size"].to_cupy(), dtype=torch.int32)

    res = _EXT.q19_launcher(
        l_quantity_t,
        l_extendedprice_t,
        l_discount_t,
        p_brand_id_t,
        p_container_grp_t,
        p_size_t,
    )
    return float(res)
