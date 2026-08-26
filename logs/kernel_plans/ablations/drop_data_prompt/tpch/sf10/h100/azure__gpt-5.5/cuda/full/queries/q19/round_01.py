import os
import tempfile
from typing import Any

import cudf
import torch
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <cstdint>

#define BLOCK_SIZE 1024

__global__ void q19_kernel(
    const double* __restrict__ quantity_ptr,
    const double* __restrict__ price_ptr,
    const double* __restrict__ discount_ptr,
    const int32_t* __restrict__ case_ptr,
    double* __restrict__ out_ptr,
    int64_t n_elements
) {
    __shared__ double block_revenue[BLOCK_SIZE];

    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    double my_rev = 0.0;

    if (idx < n_elements) {
        const int32_t c = case_ptr[idx];
        const double q = quantity_ptr[idx];

        const bool keep =
            ((c == 1) && (q >= 1.0)  && (q <= 11.0)) ||
            ((c == 2) && (q >= 10.0) && (q <= 20.0)) ||
            ((c == 3) && (q >= 20.0) && (q <= 30.0));

        if (keep) {
            const double price = price_ptr[idx];
            const double disc = discount_ptr[idx];
            my_rev = price * (1.0 - disc);
        }
    }

    block_revenue[threadIdx.x] = my_rev;
    __syncthreads();

    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            block_revenue[threadIdx.x] += block_revenue[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(out_ptr, block_revenue[0]);
    }
}

double q19_launcher(
    torch::Tensor quantity,
    torch::Tensor price,
    torch::Tensor discount,
    torch::Tensor case_id
) {
    TORCH_CHECK(quantity.scalar_type() == torch::kFloat64, "quantity must be float64");
    TORCH_CHECK(price.scalar_type() == torch::kFloat64, "price must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(case_id.scalar_type() == torch::kInt32, "case_id must be int32");

    if (!quantity.is_cuda()) quantity = quantity.to(torch::Device(torch::kCUDA));
    if (!price.is_cuda()) price = price.to(torch::Device(torch::kCUDA));
    if (!discount.is_cuda()) discount = discount.to(torch::Device(torch::kCUDA));
    if (!case_id.is_cuda()) case_id = case_id.to(torch::Device(torch::kCUDA));

    quantity = quantity.contiguous();
    price = price.contiguous();
    discount = discount.contiguous();
    case_id = case_id.contiguous();

    const int64_t n = quantity.numel();
    TORCH_CHECK(price.numel() == n, "price length mismatch");
    TORCH_CHECK(discount.numel() == n, "discount length mismatch");
    TORCH_CHECK(case_id.numel() == n, "case_id length mismatch");

    if (n == 0) {
        return 0.0;
    }

    TORCH_CHECK(price.get_device() == quantity.get_device(), "price device mismatch");
    TORCH_CHECK(discount.get_device() == quantity.get_device(), "discount device mismatch");
    TORCH_CHECK(case_id.get_device() == quantity.get_device(), "case_id device mismatch");

    c10::cuda::CUDAGuard device_guard(quantity.device());

    auto out = torch::zeros({1}, quantity.options().dtype(torch::kFloat64));
    const int blocks = static_cast<int>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    q19_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
        quantity.data_ptr<double>(),
        price.data_ptr<double>(),
        discount.data_ptr<double>(),
        case_id.data_ptr<int32_t>(),
        out.data_ptr<double>(),
        n
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out.item<double>();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q19_launcher", &q19_launcher, "TPC-H Q19 fused quantity filter and revenue reduction (CUDA)");
}
'''


def _load_cuda() -> Any:
    """
    Compile the CUDA extension from the in-module source string.

    The device hot path is a fused CUDA scan/reduction kernel.  Keeping the
    filter, projection, and sum in one kernel avoids the multiple PyTorch eager
    masks, temporary boolean tensors, masked gathers, and separate reduction
    used by the reference tensor core.
    """
    tmpdir = tempfile.mkdtemp(prefix="q19_cuda_")
    cu_path = os.path.join(tmpdir, "_q19_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)

    return load(
        name="q19_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=["-O3", "-std=c++17", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


_EXT: Any = _load_cuda()


def _launch_q19_value(
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    p_case_id: torch.Tensor,
) -> float:
    """
    Run the CUDA hot path for joined rows.

    Inputs are already prepared by cuDF: strings and the join are handled in
    cuDF, while CUDA performs the memory-bound numeric scan in one coalesced
    pass.  The kernel loads price/discount only for rows whose case-specific
    quantity predicate passes, then uses a shared-memory block reduction and one
    global atomic add per block.
    """
    return float(_EXT.q19_launcher(l_quantity, l_extendedprice, l_discount, p_case_id))


def _query_core(
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    p_case_id: torch.Tensor,
) -> torch.Tensor:
    """
    CUDA implementation of the numeric Q19 core.

    cuDF has already joined lineitem to a compact part classification
    p_case_id: 1 for the Brand#12/SM/size case, 2 for Brand#23/MED/size, and
    3 for Brand#34/LG/size.  This function launches the fused CUDA
    filter-project-aggregate kernel and returns a float64 CUDA tensor matching
    the reference aggregate dtype.
    """
    rev = _launch_q19_value(l_quantity, l_extendedprice, l_discount, p_case_id)
    return torch.tensor(rev, dtype=torch.float64, device=l_quantity.device)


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
        WHERE (p_partkey = l_partkey
            AND p_brand = 'Brand#12'
            AND p_container IN ('SM CASE', 'SM BOX', 'SM PACK', 'SM PKG')
            AND l_quantity >= 1 AND l_quantity <= 11
            AND p_size BETWEEN 1 AND 5
            AND l_shipmode IN ('AIR', 'AIR REG')
            AND l_shipinstruct = 'DELIVER IN PERSON')
        OR (p_partkey = l_partkey
            AND p_brand = 'Brand#23'
            AND p_container IN ('MED BAG', 'MED BOX', 'MED PKG', 'MED PACK')
            AND l_quantity >= 10 AND l_quantity <= 20
            AND p_size BETWEEN 1 AND 10
            AND l_shipmode IN ('AIR', 'AIR REG')
            AND l_shipinstruct = 'DELIVER IN PERSON')
        OR (p_partkey = l_partkey
            AND p_brand = 'Brand#34'
            AND p_container IN ('LG CASE', 'LG BOX', 'LG PACK', 'LG PKG')
            AND l_quantity >= 20 AND l_quantity <= 30
            AND p_size BETWEEN 1 AND 15
            AND l_shipmode IN ('AIR', 'AIR REG')
            AND l_shipinstruct = 'DELIVER IN PERSON').

    Description:
        TPC-H Q19 discounted revenue.  cuDF performs string predicates, safe
        part-side predicate pushdown, lineitem common predicate pushdown, and
        the partkey join.  The joined table carries only numeric columns plus a
        compact part-case id.  A hand-written CUDA kernel then performs the
        remaining case-specific quantity filter and revenue sum in one fused
        memory-bound pass, reducing temporary allocations and eager PyTorch
        mask/gather kernels from the reference.

    Params:
        tables: dict containing cudf DataFrames "lineitem" and "part".
        brand1, brand2, brand3: brand literals for the three Q19 disjuncts.
        shipinstruct: ship instruction literal, default "DELIVER IN PERSON".
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    brand12_id = 12
    brand23_id = 23
    brand34_id = 34
    sm_grp = 1
    md_grp = 2
    lg_grp = 3

    p_brand_col = df_part["p_brand"]
    brand_encoded = (
        (p_brand_col == brand1).astype("int32") * brand12_id
        + (p_brand_col == brand2).astype("int32") * brand23_id
        + (p_brand_col == brand3).astype("int32") * brand34_id
    )

    cont = df_part["p_container"]
    container_grp = (
        (
            (cont == "SM CASE")
            | (cont == "SM BOX")
            | (cont == "SM PACK")
            | (cont == "SM PKG")
        ).astype("int32")
        * sm_grp
        + (
            (cont == "MED BAG")
            | (cont == "MED BOX")
            | (cont == "MED PKG")
            | (cont == "MED PACK")
        ).astype("int32")
        * md_grp
        + (
            (cont == "LG CASE")
            | (cont == "LG BOX")
            | (cont == "LG PACK")
            | (cont == "LG PKG")
        ).astype("int32")
        * lg_grp
    )

    p_size = df_part["p_size"]
    part_case = (
        (
            (brand_encoded == brand12_id)
            & (container_grp == sm_grp)
            & (p_size >= 1)
            & (p_size <= 5)
        ).astype("int32")
        + (
            (
                (brand_encoded == brand23_id)
                & (container_grp == md_grp)
                & (p_size >= 1)
                & (p_size <= 10)
            ).astype("int32")
            * 2
        )
        + (
            (
                (brand_encoded == brand34_id)
                & (container_grp == lg_grp)
                & (p_size >= 1)
                & (p_size <= 15)
            ).astype("int32")
            * 3
        )
    ).astype("int32")

    part_mask = part_case != 0
    if len(df_part) == 0:
        return 0.0

    pt = cudf.DataFrame()
    pt["p_partkey"] = df_part["p_partkey"][part_mask]
    pt["p_case_id"] = part_case[part_mask].astype("int32")

    if len(pt) == 0:
        return 0.0

    li_qty = df_lineitem["l_quantity"]
    li_mask = (
        ((df_lineitem["l_shipmode"] == "AIR") | (df_lineitem["l_shipmode"] == "AIR REG"))
        & (df_lineitem["l_shipinstruct"] == shipinstruct)
        & (li_qty >= 1.0)
        & (li_qty <= 30.0)
    )

    li = df_lineitem.loc[
        li_mask,
        ["l_partkey", "l_quantity", "l_extendedprice", "l_discount"],
    ]

    if len(li) == 0:
        return 0.0

    joined = li.merge(pt, left_on="l_partkey", right_on="p_partkey")

    if len(joined) == 0:
        return 0.0

    l_quantity_t = torch.as_tensor(joined["l_quantity"].to_cupy(), dtype=torch.float64)
    l_extendedprice_t = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_discount_t = torch.as_tensor(joined["l_discount"].to_cupy(), dtype=torch.float64)
    p_case_id_t = torch.as_tensor(joined["p_case_id"].to_cupy(), dtype=torch.int32)

    return _launch_q19_value(
        l_quantity_t,
        l_extendedprice_t,
        l_discount_t,
        p_case_id_t,
    )
