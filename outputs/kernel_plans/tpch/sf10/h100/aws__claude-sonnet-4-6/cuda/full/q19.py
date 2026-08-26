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

/*
 * TPC-H Q19 fused kernel:
 * For each row in the joined (lineitem x part) data, evaluate three
 * disjunctive predicates in registers, accumulate revenue in shared memory,
 * then one atomicAdd per block to global output.
 *
 * All float columns are double (float64) to match TPC-H precision.
 * brand_id encoded: 12=Brand#12, 23=Brand#23, 34=Brand#34
 * container_grp encoded: 1=SM, 2=MD, 3=LG
 */
__global__ void q19_kernel(
    const double* __restrict__ quantity_ptr,
    const double* __restrict__ price_ptr,
    const double* __restrict__ discount_ptr,
    const int32_t* __restrict__ brand_id_ptr,
    const int32_t* __restrict__ container_grp_ptr,
    const int64_t* __restrict__ p_size_ptr,
    int32_t brand12_id,
    int32_t brand23_id,
    int32_t brand34_id,
    int32_t sm_grp,
    int32_t md_grp,
    int32_t lg_grp,
    double* __restrict__ out_ptr,
    int64_t n_elements
) {
    __shared__ double block_revenue[BLOCK_SIZE];
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    double my_rev = 0.0;

    if (idx < n_elements) {
        double qty   = quantity_ptr[idx];
        int32_t brand = brand_id_ptr[idx];
        int32_t cgrp  = container_grp_ptr[idx];
        int64_t psize = p_size_ptr[idx];

        bool cond1 = (brand == brand12_id)
                  && (cgrp  == sm_grp)
                  && (qty   >= 1.0)
                  && (qty   <= 11.0)
                  && (psize >= 1)
                  && (psize <= 5);

        bool cond2 = (brand == brand23_id)
                  && (cgrp  == md_grp)
                  && (qty   >= 10.0)
                  && (qty   <= 20.0)
                  && (psize >= 1)
                  && (psize <= 10);

        bool cond3 = (brand == brand34_id)
                  && (cgrp  == lg_grp)
                  && (qty   >= 20.0)
                  && (qty   <= 30.0)
                  && (psize >= 1)
                  && (psize <= 15);

        if (cond1 || cond2 || cond3) {
            double price    = price_ptr[idx];
            double discount = discount_ptr[idx];
            my_rev = price * (1.0 - discount);
        }
    }

    block_revenue[threadIdx.x] = my_rev;
    __syncthreads();

    // Tree reduction in shared memory
    for (int s = BLOCK_SIZE / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s)
            block_revenue[threadIdx.x] += block_revenue[threadIdx.x + s];
        __syncthreads();
    }

    if (threadIdx.x == 0)
        atomicAdd(out_ptr, block_revenue[0]);
}

double q19_launcher(
    torch::Tensor quantity,
    torch::Tensor price,
    torch::Tensor discount,
    torch::Tensor brand_id,
    torch::Tensor container_grp,
    torch::Tensor p_size,
    int32_t brand12_id,
    int32_t brand23_id,
    int32_t brand34_id,
    int32_t sm_grp,
    int32_t md_grp,
    int32_t lg_grp
) {
    TORCH_CHECK(quantity.scalar_type()   == torch::kFloat64, "quantity must be float64");
    TORCH_CHECK(price.scalar_type()      == torch::kFloat64, "price must be float64");
    TORCH_CHECK(discount.scalar_type()   == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(brand_id.scalar_type()   == torch::kInt32,   "brand_id must be int32");
    TORCH_CHECK(container_grp.scalar_type() == torch::kInt32,"container_grp must be int32");
    TORCH_CHECK(p_size.scalar_type()     == torch::kInt64,   "p_size must be int64");

    // Ensure contiguous CUDA tensors
    quantity      = quantity.contiguous().cuda();
    price         = price.contiguous().cuda();
    discount      = discount.contiguous().cuda();
    brand_id      = brand_id.contiguous().cuda();
    container_grp = container_grp.contiguous().cuda();
    p_size        = p_size.contiguous().cuda();

    int64_t n = quantity.numel();
    auto out = torch::zeros({1}, torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCUDA));

    int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);

    q19_kernel<<<blocks, BLOCK_SIZE>>>(
        quantity.data_ptr<double>(),
        price.data_ptr<double>(),
        discount.data_ptr<double>(),
        brand_id.data_ptr<int32_t>(),
        container_grp.data_ptr<int32_t>(),
        p_size.data_ptr<int64_t>(),
        brand12_id, brand23_id, brand34_id,
        sm_grp, md_grp, lg_grp,
        out.data_ptr<double>(),
        n
    );

    cudaDeviceSynchronize();
    return out.item<double>();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q19_launcher", &q19_launcher,
          "TPC-H Q19 fused filter+project+aggregate (CUDA, float64)");
}
'''


def _load_cuda():
    """Compile the CUDA extension once at import time."""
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
    SQL:
        SELECT sum(l_extendedprice * (1 - l_discount)) AS revenue
        FROM lineitem, part
        WHERE
          (p_partkey = l_partkey AND p_brand = 'Brand#12'
           AND p_container IN ('SM CASE','SM BOX','SM PACK','SM PKG')
           AND l_quantity BETWEEN 1 AND 11 AND p_size BETWEEN 1 AND 5
           AND l_shipmode IN ('AIR','AIR REG')
           AND l_shipinstruct = 'DELIVER IN PERSON')
        OR
          (p_partkey = l_partkey AND p_brand = 'Brand#23'
           AND p_container IN ('MED BAG','MED BOX','MED PKG','MED PACK')
           AND l_quantity BETWEEN 10 AND 20 AND p_size BETWEEN 1 AND 10
           AND l_shipmode IN ('AIR','AIR REG')
           AND l_shipinstruct = 'DELIVER IN PERSON')
        OR
          (p_partkey = l_partkey AND p_brand = 'Brand#34'
           AND p_container IN ('LG CASE','LG BOX','LG PACK','LG PKG')
           AND l_quantity BETWEEN 20 AND 30 AND p_size BETWEEN 1 AND 15
           AND l_shipmode IN ('AIR','AIR REG')
           AND l_shipinstruct = 'DELIVER IN PERSON');

    Description:
        TPC-H Q19 — Discounted Revenue with multi-disjunction predicates.

        Pipeline:
        1. cuDF: pre-filter lineitem on shipmode ∈ {AIR, AIR REG} and
           shipinstruct = 'DELIVER IN PERSON' (string ops, selective).
        2. cuDF: pre-filter part to the three target brands (selective).
        3. cuDF: merge filtered lineitem × part on partkey (hash join).
        4. cuDF: encode p_brand → int32 id, p_container → group id (SM/MD/LG).
           These are simple integer arithmetic ops on the filtered join result.
        5. CUDA kernel: one fused pass over the joined float64 columns.
           Per thread: evaluate three disjunctive predicates in registers,
           conditionally load price/discount and accumulate revenue.
           Block-level shared-memory tree reduction → one atomicAdd per block.
           This replaces multiple eager PyTorch boolean masks and intermediary
           tensors, cutting HBM traffic to a single read pass.

        Why faster:
        - Single HBM pass over all joined columns (memory-bound workload).
        - Predicates evaluated in registers; price/discount loaded only when needed.
        - Block reduce in shared memory → few global atomics (132 SMs × blocks).
        - Avoids materializing intermediate boolean mask tensors.

    Params:
        tables (dict): must contain 'lineitem' and 'part' cuDF DataFrames.
        brand1 (str): first brand literal, default 'Brand#12'.
        brand2 (str): second brand literal, default 'Brand#23'.
        brand3 (str): third brand literal, default 'Brand#34'.
        shipinstruct (str): ship instruction filter, default 'DELIVER IN PERSON'.

    Returns:
        float: sum of l_extendedprice * (1 - l_discount) for qualifying rows.
    """
    df_lineitem = tables["lineitem"]
    df_part     = tables["part"]

    # --- cuDF: pre-filter lineitem (string predicates, selective) ---
    li_mode_mask = (
        (df_lineitem["l_shipmode"] == "AIR") |
        (df_lineitem["l_shipmode"] == "AIR REG")
    )
    li_inst_mask = (df_lineitem["l_shipinstruct"] == shipinstruct)
    li = df_lineitem[li_mode_mask & li_inst_mask]

    # --- cuDF: pre-filter part to the three brands ---
    part_mask = (
        (df_part["p_brand"] == brand1) |
        (df_part["p_brand"] == brand2) |
        (df_part["p_brand"] == brand3)
    )
    pt = df_part[part_mask]

    # --- cuDF: hash join on partkey ---
    joined = li.merge(pt, left_on="l_partkey", right_on="p_partkey", how="inner")

    if len(joined) == 0:
        return 0.0

    # --- cuDF: encode brand → int32 id ---
    brand12_id, brand23_id, brand34_id = 12, 23, 34
    p_brand_col = joined["p_brand"]
    b12 = (p_brand_col == brand1).astype("int32") * brand12_id
    b23 = (p_brand_col == brand2).astype("int32") * brand23_id
    b34 = (p_brand_col == brand3).astype("int32") * brand34_id
    brand_encoded: cudf.Series = b12 + b23 + b34

    # --- cuDF: encode container → group id (1=SM, 2=MD, 3=LG) ---
    sm_grp, md_grp, lg_grp = 1, 2, 3
    cont = joined["p_container"]
    sm_mask = (
        (cont == "SM CASE") | (cont == "SM BOX") |
        (cont == "SM PACK") | (cont == "SM PKG")
    ).astype("int32") * sm_grp
    md_mask = (
        (cont == "MED BAG") | (cont == "MED BOX") |
        (cont == "MED PKG") | (cont == "MED PACK")
    ).astype("int32") * md_grp
    lg_mask = (
        (cont == "LG CASE") | (cont == "LG BOX") |
        (cont == "LG PACK") | (cont == "LG PKG")
    ).astype("int32") * lg_grp
    container_grp: cudf.Series = sm_mask + md_mask + lg_mask

    # --- Transfer to GPU tensors (zero-copy via cupy) ---
    l_quantity_t      = torch.as_tensor(joined["l_quantity"].to_cupy(),      dtype=torch.float64)
    l_extendedprice_t = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_discount_t      = torch.as_tensor(joined["l_discount"].to_cupy(),      dtype=torch.float64)
    p_brand_id_t      = torch.as_tensor(brand_encoded.to_cupy(),             dtype=torch.int32)
    p_container_grp_t = torch.as_tensor(container_grp.to_cupy(),             dtype=torch.int32)
    # p_size is int64 in the schema
    p_size_t          = torch.as_tensor(joined["p_size"].to_cupy(),          dtype=torch.int64)

    # --- CUDA fused kernel: filter + project + aggregate ---
    rev: float = _EXT.q19_launcher(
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
    return float(rev)
