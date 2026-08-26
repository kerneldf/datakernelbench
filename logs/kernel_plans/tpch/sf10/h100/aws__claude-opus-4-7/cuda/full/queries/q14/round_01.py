import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 512

__global__ void q14_kernel(
    const double* __restrict__ price_ptr,
    const double* __restrict__ discount_ptr,
    const int32_t* __restrict__ shipdate_ptr,
    const bool* __restrict__ promo_ptr,
    int32_t date_lo,
    int32_t date_hi,
    double* __restrict__ out_ptr,  // [0]=promo_sum, [1]=total_sum
    int64_t n_elements
) {
    __shared__ double sh_promo[BLOCK_SIZE];
    __shared__ double sh_total[BLOCK_SIZE];

    int tid = threadIdx.x;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + tid;

    double my_promo = 0.0;
    double my_total = 0.0;

    if (idx < n_elements) {
        int32_t sd = shipdate_ptr[idx];
        if (sd >= date_lo && sd < date_hi) {
            double price = price_ptr[idx];
            double disc = discount_ptr[idx];
            double rev = price * (1.0 - disc);
            my_total = rev;
            if (promo_ptr[idx]) {
                my_promo = rev;
            }
        }
    }

    sh_promo[tid] = my_promo;
    sh_total[tid] = my_total;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sh_promo[tid] += sh_promo[tid + s];
            sh_total[tid] += sh_total[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(&out_ptr[0], sh_promo[0]);
        atomicAdd(&out_ptr[1], sh_total[0]);
    }
}

std::vector<double> q14_launcher(
    torch::Tensor price,
    torch::Tensor discount,
    torch::Tensor shipdate_days,
    torch::Tensor promo,
    int64_t date_lo,
    int64_t date_hi
) {
    TORCH_CHECK(price.scalar_type() == torch::kFloat64, "price must be fp64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be fp64");
    TORCH_CHECK(shipdate_days.scalar_type() == torch::kInt32, "shipdate must be int32");
    TORCH_CHECK(promo.scalar_type() == torch::kBool, "promo must be bool");

    price = price.contiguous();
    discount = discount.contiguous();
    shipdate_days = shipdate_days.contiguous();
    promo = promo.contiguous();

    int64_t n = price.numel();
    auto opts = torch::TensorOptions().dtype(torch::kFloat64).device(price.device());
    auto out = torch::zeros({2}, opts);

    int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    if (blocks > 0) {
        q14_kernel<<<blocks, BLOCK_SIZE>>>(
            price.data_ptr<double>(),
            discount.data_ptr<double>(),
            shipdate_days.data_ptr<int32_t>(),
            promo.data_ptr<bool>(),
            (int32_t)date_lo,
            (int32_t)date_hi,
            out.data_ptr<double>(),
            n
        );
    }

    auto out_cpu = out.cpu();
    double promo_sum = out_cpu[0].item<double>();
    double total_sum = out_cpu[1].item<double>();
    return {promo_sum, total_sum};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q14_launcher", &q14_launcher, "TPC-H Q14 fused promo revenue (CUDA)");
}
'''


def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q14_cuda_")
    cu_path = os.path.join(tmpdir, "_q14_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q14_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90", "--use_fast_math"],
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
    Description:
        cuDF: precompute p_type_is_promo on the small part dim, then merge with lineitem on partkey.
        CUDA (fused): single pass over joined rows applying shipdate filter, projection
        revenue = price*(1-discount), and dual reduction of (promo_sum, total_sum) via
        block-level shared-memory reduce + one atomicAdd per block per accumulator.
        This eliminates the multi-kernel eager-Torch path (mask, where, two sums) into one HBM pass.
    Params:
        shipdate_lo (str): inclusive lower bound on l_shipdate.
        shipdate_hi (str): exclusive upper bound on l_shipdate.
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # Small dim projection on cuDF
    part_proj = cudf.DataFrame({
        "p_partkey": df_part["p_partkey"],
        "p_type_is_promo": df_part["p_type"].str.startswith("PROMO"),
    })

    joined = df_lineitem.merge(part_proj, left_on="l_partkey", right_on="p_partkey")

    l_shipdate_days_t = torch.as_tensor(
        ((joined["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    l_extendedprice_t = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_discount_t = torch.as_tensor(joined["l_discount"].to_cupy(), dtype=torch.float64)
    p_type_is_promo_t = torch.as_tensor(joined["p_type_is_promo"].astype("bool").to_cupy())

    promo_sum, total_sum = _EXT.q14_launcher(
        l_extendedprice_t,
        l_discount_t,
        l_shipdate_days_t,
        p_type_is_promo_t,
        shipdate_lo_days,
        shipdate_hi_days,
    )

    return float(100.0 * promo_sum / total_sum)
