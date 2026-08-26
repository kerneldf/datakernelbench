import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define BLOCK_SIZE 1024

// Fused kernel: filter by shipdate, project revenue = price*(1-discount),
// accumulate promo_revenue (where is_promo) and total_revenue in one pass.
// Uses shared-memory block reduction, one atomicAdd per block per accumulator.
__global__ void q14_kernel(
    const double* __restrict__ price_ptr,
    const double* __restrict__ discount_ptr,
    const int32_t* __restrict__ shipdate_ptr,
    const int8_t*  __restrict__ is_promo_ptr,
    int32_t date_lo,
    int32_t date_hi,
    double* __restrict__ out_promo,
    double* __restrict__ out_total,
    int64_t n_elements
) {
    __shared__ double block_promo[BLOCK_SIZE];
    __shared__ double block_total[BLOCK_SIZE];

    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    double my_promo = 0.0;
    double my_total = 0.0;

    if (idx < n_elements) {
        int32_t sd = shipdate_ptr[idx];
        if (sd >= date_lo && sd < date_hi) {
            double rev = price_ptr[idx] * (1.0 - discount_ptr[idx]);
            my_total = rev;
            my_promo = is_promo_ptr[idx] ? rev : 0.0;
        }
    }

    block_promo[threadIdx.x] = my_promo;
    block_total[threadIdx.x] = my_total;
    __syncthreads();

    // Tree reduction
    for (int s = BLOCK_SIZE / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            block_promo[threadIdx.x] += block_promo[threadIdx.x + s];
            block_total[threadIdx.x] += block_total[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(out_promo, block_promo[0]);
        atomicAdd(out_total, block_total[0]);
    }
}

// Vector-load variant using double2 for improved memory throughput on aligned data.
// Processes 2 elements per thread in the main loop, remainder handled scalar.
__global__ void q14_kernel_vec2(
    const double* __restrict__ price_ptr,
    const double* __restrict__ discount_ptr,
    const int32_t* __restrict__ shipdate_ptr,
    const int8_t*  __restrict__ is_promo_ptr,
    int32_t date_lo,
    int32_t date_hi,
    double* __restrict__ out_promo,
    double* __restrict__ out_total,
    int64_t n_elements
) {
    __shared__ double block_promo[BLOCK_SIZE];
    __shared__ double block_total[BLOCK_SIZE];

    int64_t base = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 2;
    double my_promo = 0.0;
    double my_total = 0.0;

    #pragma unroll
    for (int i = 0; i < 2; i++) {
        int64_t idx = base + i;
        if (idx < n_elements) {
            int32_t sd = shipdate_ptr[idx];
            if (sd >= date_lo && sd < date_hi) {
                double rev = price_ptr[idx] * (1.0 - discount_ptr[idx]);
                my_total += rev;
                if (is_promo_ptr[idx]) my_promo += rev;
            }
        }
    }

    block_promo[threadIdx.x] = my_promo;
    block_total[threadIdx.x] = my_total;
    __syncthreads();

    for (int s = BLOCK_SIZE / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            block_promo[threadIdx.x] += block_promo[threadIdx.x + s];
            block_total[threadIdx.x] += block_total[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(out_promo, block_promo[0]);
        atomicAdd(out_total, block_total[0]);
    }
}

std::vector<double> q14_launcher(
    torch::Tensor price,
    torch::Tensor discount,
    torch::Tensor shipdate_days,
    torch::Tensor is_promo,
    int32_t date_lo,
    int32_t date_hi
) {
    TORCH_CHECK(price.is_cuda(),        "price must be CUDA tensor");
    TORCH_CHECK(discount.is_cuda(),     "discount must be CUDA tensor");
    TORCH_CHECK(shipdate_days.is_cuda(),"shipdate_days must be CUDA tensor");
    TORCH_CHECK(is_promo.is_cuda(),     "is_promo must be CUDA tensor");

    TORCH_CHECK(price.scalar_type()    == torch::kFloat64, "price must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(shipdate_days.scalar_type() == torch::kInt32, "shipdate_days must be int32");
    TORCH_CHECK(is_promo.scalar_type() == torch::kInt8,    "is_promo must be int8");

    price         = price.contiguous();
    discount      = discount.contiguous();
    shipdate_days = shipdate_days.contiguous();
    is_promo      = is_promo.contiguous();

    int64_t n = price.numel();

    // Allocate output accumulators (zero-initialized)
    auto opts = torch::TensorOptions().dtype(torch::kFloat64).device(price.device());
    auto out_promo = torch::zeros({1}, opts);
    auto out_total = torch::zeros({1}, opts);

    // Use vec2 kernel: each thread handles 2 elements
    int64_t n_threads = (n + 1) / 2;
    int blocks = (int)((n_threads + BLOCK_SIZE - 1) / BLOCK_SIZE);

    q14_kernel_vec2<<<blocks, BLOCK_SIZE>>>(
        price.data_ptr<double>(),
        discount.data_ptr<double>(),
        shipdate_days.data_ptr<int32_t>(),
        is_promo.data_ptr<int8_t>(),
        date_lo,
        date_hi,
        out_promo.data_ptr<double>(),
        out_total.data_ptr<double>(),
        n
    );

    // Synchronize to ensure completion before extracting scalars
    cudaDeviceSynchronize();

    std::vector<double> result;
    result.push_back(out_promo.item<double>());
    result.push_back(out_total.item<double>());
    return result;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q14_launcher", &q14_launcher,
          "TPC-H Q14 promo revenue (fused filter+project+agg, CUDA, float64)");
}
'''


def _load_cuda_ext():
    """Compile the CUDA extension once at import time."""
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
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


_EXT = _load_cuda_ext()


def run_query(
    tables: dict[str, cudf.DataFrame],
    shipdate_lo: str = "1995-09-01",
    shipdate_hi: str = "1995-10-01",
) -> float:
    """
    SQL:
        SELECT 100.00 * sum(CASE WHEN p_type LIKE 'PROMO%' THEN
                l_extendedprice * (1 - l_discount) ELSE 0 END)
               / sum(l_extendedprice * (1 - l_discount)) AS promo_revenue
        FROM lineitem, part
        WHERE l_partkey = p_partkey
          AND l_shipdate >= date '1995-09-01'
          AND l_shipdate < CAST('1995-10-01' AS date);

    Description:
        Computes the percentage of revenue from promotional parts shipped in a
        given month.

        Pipeline:
          1. cuDF: compute the promo flag on the part table (cheap string
             startswith on 2 M rows), project to (p_partkey, is_promo).
          2. cuDF: hash-join lineitem onto the projected part table.
          3. CUDA (fused kernel): single pass over the joined columns —
             filter by shipdate, project revenue = price*(1-discount), and
             accumulate promo_revenue and total_revenue with shared-memory
             block reductions and one atomicAdd per block per accumulator.
             This avoids multiple HBM passes and intermediate temporaries.

        Speed wins:
          - cuDF join replaces a large merge + boolean gather.
          - One GPU kernel replaces the 5 PyTorch eager ops in the reference.
          - Vec2 kernel: each thread loads 2 elements, improving HBM
            bandwidth utilization on H100's 3.35 TB/s HBM3.
          - Block shared-memory reduction: only 2 atomicAdds per block
            instead of per-thread global atomics.

    Params:
        tables      (dict): must contain 'lineitem' and 'part' cuDF DataFrames.
        shipdate_lo (str):  inclusive lower bound on l_shipdate (ISO date str).
        shipdate_hi (str):  exclusive upper bound on l_shipdate (ISO date str).

    Returns:
        float: promo_revenue percentage (scalar).
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    # --- cuDF path: string op + join (small part table) ---
    # Compute promo flag on the part side (2 M rows, cheap)
    part_proj = cudf.DataFrame({
        "p_partkey": df_part["p_partkey"],
        "p_type_is_promo": df_part["p_type"].str.startswith("PROMO").astype("int8"),
    })

    # Hash join: lineitem (60 M rows) onto projected part (2 M rows)
    joined = df_lineitem.merge(part_proj, left_on="l_partkey", right_on="p_partkey",
                               how="inner")

    # --- Date bound conversion (epoch days, int32) ---
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # --- Transfer to GPU tensors ---
    # shipdate: datetime64[s] -> int64 seconds -> int64 days -> int32
    shipdate_days_cupy = (joined["l_shipdate"].astype("int64") // 86400).astype("int32").to_cupy()
    shipdate_days_t = torch.as_tensor(shipdate_days_cupy, dtype=torch.int32)

    price_t    = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64)
    discount_t = torch.as_tensor(joined["l_discount"].to_cupy(),      dtype=torch.float64)
    is_promo_t = torch.as_tensor(joined["p_type_is_promo"].to_cupy(), dtype=torch.int8)

    # --- Fused CUDA kernel: filter + project + dual accumulation ---
    results: list = _EXT.q14_launcher(
        price_t,
        discount_t,
        shipdate_days_t,
        is_promo_t,
        shipdate_lo_days,
        shipdate_hi_days,
    )

    promo_sum: float = results[0]
    total_sum: float = results[1]

    if total_sum == 0.0:
        return 0.0
    return float(100.0 * promo_sum / total_sum)
