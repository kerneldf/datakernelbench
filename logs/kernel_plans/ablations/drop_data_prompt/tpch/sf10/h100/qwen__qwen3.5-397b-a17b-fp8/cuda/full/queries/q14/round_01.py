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

__global__ void q14_kernel(
    const double* __restrict__ price_ptr,
    const double* __restrict__ discount_ptr,
    const int32_t* __restrict__ shipdate_ptr,
    const bool* __restrict__ is_promo_ptr,
    int32_t date_lo,
    int32_t date_hi,
    double* __restrict__ out_sums,
    int64_t n
) {
    __shared__ double s_total[BLOCK_SIZE];
    __shared__ double s_promo[BLOCK_SIZE];

    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    double my_total = 0.0;
    double my_promo = 0.0;

    if (idx < n) {
        int32_t sd = shipdate_ptr[idx];
        if (sd >= date_lo && sd < date_hi) {
            double rev = price_ptr[idx] * (1.0 - discount_ptr[idx]);
            my_total = rev;
            if (is_promo_ptr[idx]) {
                my_promo = rev;
            }
        }
    }

    s_total[threadIdx.x] = my_total;
    s_promo[threadIdx.x] = my_promo;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_total[threadIdx.x] += s_total[threadIdx.x + s];
            s_promo[threadIdx.x] += s_promo[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(&out_sums[0], s_total[0]);
        atomicAdd(&out_sums[1], s_promo[0]);
    }
}

std::vector<torch::Tensor> q14_launcher(
    torch::Tensor price,
    torch::Tensor discount,
    torch::Tensor shipdate,
    torch::Tensor is_promo,
    int32_t date_lo,
    int32_t date_hi
) {
    TORCH_CHECK(price.scalar_type() == torch::kFloat64, "price must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(shipdate.scalar_type() == torch::kInt32, "shipdate must be int32");
    TORCH_CHECK(is_promo.scalar_type() == torch::kBool, "is_promo must be bool");

    if (!price.is_cuda()) price = price.cuda();
    if (!discount.is_cuda()) discount = discount.cuda();
    if (!shipdate.is_cuda()) shipdate = shipdate.cuda();
    if (!is_promo.is_cuda()) is_promo = is_promo.cuda();

    price = price.contiguous();
    discount = discount.contiguous();
    shipdate = shipdate.contiguous();
    is_promo = is_promo.contiguous();

    int64_t n = price.numel();
    auto out_sums = torch::zeros({2}, price.options());

    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    q14_kernel<<<blocks, BLOCK_SIZE>>>(
        price.data_ptr<double>(),
        discount.data_ptr<double>(),
        shipdate.data_ptr<int32_t>(),
        is_promo.data_ptr<bool>(),
        date_lo,
        date_hi,
        out_sums.data_ptr<double>(),
        n
    );

    return {out_sums};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q14_launcher", &q14_launcher, "TPC-H Q14 fused kernel");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q14_cuda_")
    cu_path = os.path.join(tmpdir, "_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    
    return load(
        name="q14_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()

def run_query(
    tables: dict[str, cudf.DataFrame],
    shipdate_lo: str = "1995-09-01",
    shipdate_hi: str = "1995-10-01",
) -> float:
    """
    SQL: SELECT 100.00 * sum(CASE WHEN p_type LIKE 'PROMO%' THEN l_extendedprice * (1 - l_discount) ELSE 0 END) / sum(l_extendedprice * (1 - l_discount)) AS promo_revenue FROM lineitem, part WHERE l_partkey = p_partkey AND l_shipdate >= date '1995-09-01' AND l_shipdate < CAST('1995-10-01' AS date);
    Description: Computes the percentage of revenue from promotional parts shipped in a given month.
                 Uses a fused CUDA kernel for filter, projection, and aggregation to minimize HBM traffic.
                 cuDF handles the join and string filtering; CUDA handles the numeric scan and reduction.
    Params:
        tables (dict[str, cudf.DataFrame]): Input tables 'lineitem' and 'part'.
        shipdate_lo (str): Inclusive lower bound on l_shipdate (YYYY-MM-DD).
        shipdate_hi (str): Exclusive upper bound on l_shipdate (YYYY-MM-DD).
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # Precompute promo flag on part side before join (string op in cuDF)
    part_proj = cudf.DataFrame({
        "p_partkey": df_part["p_partkey"],
        "p_type_is_promo": df_part["p_type"].str.startswith("PROMO"),
    })

    # Join in cuDF
    joined = df_lineitem.merge(part_proj, left_on="l_partkey", right_on="p_partkey")

    # Extract tensors
    # Date conversion: int64 seconds // 86400 -> int32 days
    l_shipdate_days_t = torch.as_tensor(
        ((joined["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    l_extendedprice_t = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_discount_t = torch.as_tensor(joined["l_discount"].to_cupy(), dtype=torch.float64)
    p_type_is_promo_t = torch.as_tensor(joined["p_type_is_promo"].astype("bool").to_cupy())

    # Launch fused kernel
    out_sums = _EXT.q14_launcher(
        l_extendedprice_t,
        l_discount_t,
        l_shipdate_days_t,
        p_type_is_promo_t,
        shipdate_lo_days,
        shipdate_hi_days,
    )[0]

    total_rev = out_sums[0].item()
    promo_rev = out_sums[1].item()

    if total_rev == 0.0:
        return 0.0
    
    return 100.0 * promo_rev / total_rev
