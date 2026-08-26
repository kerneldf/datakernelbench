import os
import tempfile
from typing import Any

import cudf
import torch
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cstdint>

#define BLOCK_SIZE 1024

__global__ void q19_class_kernel(
    const double* __restrict__ price_ptr,
    const double* __restrict__ discount_ptr,
    const double* __restrict__ quantity_ptr,
    const int32_t* __restrict__ class_ptr,
    double* __restrict__ out_ptr,
    int64_t n_elements
) {
    __shared__ double block_revenue[BLOCK_SIZE];

    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    double my_rev = 0.0;

    if (idx < n_elements) {
        const int32_t cls = class_ptr[idx];
        const double qty = quantity_ptr[idx];

        const bool keep =
            ((cls == 1) && (qty >= 1.0)  && (qty <= 11.0)) ||
            ((cls == 2) && (qty >= 10.0) && (qty <= 20.0)) ||
            ((cls == 3) && (qty >= 20.0) && (qty <= 30.0));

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

__global__ void q19_general_kernel(
    const double* __restrict__ price_ptr,
    const double* __restrict__ discount_ptr,
    const double* __restrict__ quantity_ptr,
    const int32_t* __restrict__ brand_id_ptr,
    const int32_t* __restrict__ container_grp_ptr,
    const int32_t* __restrict__ size_ptr,
    double* __restrict__ out_ptr,
    int64_t n_elements
) {
    __shared__ double block_revenue[BLOCK_SIZE];

    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    double my_rev = 0.0;

    if (idx < n_elements) {
        const double qty = quantity_ptr[idx];
        const int32_t bid = brand_id_ptr[idx];
        const int32_t cgrp = container_grp_ptr[idx];
        const int32_t psz = size_ptr[idx];

        const bool keep =
            ((bid == 12) && (cgrp == 1) && (qty >= 1.0)  && (qty <= 11.0) && (psz >= 1) && (psz <= 5)) ||
            ((bid == 23) && (cgrp == 2) && (qty >= 10.0) && (qty <= 20.0) && (psz >= 1) && (psz <= 10)) ||
            ((bid == 34) && (cgrp == 3) && (qty >= 20.0) && (qty <= 30.0) && (psz >= 1) && (psz <= 15));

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

double q19_class_launcher(
    torch::Tensor price,
    torch::Tensor discount,
    torch::Tensor quantity,
    torch::Tensor q19_class
) {
    TORCH_CHECK(price.scalar_type() == torch::kFloat64, "price must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(quantity.scalar_type() == torch::kFloat64, "quantity must be float64");
    TORCH_CHECK(q19_class.scalar_type() == torch::kInt32, "q19_class must be int32");

    if (!price.is_cuda()) price = price.to(torch::kCUDA);
    if (!discount.is_cuda()) discount = discount.to(torch::kCUDA);
    if (!quantity.is_cuda()) quantity = quantity.to(torch::kCUDA);
    if (!q19_class.is_cuda()) q19_class = q19_class.to(torch::kCUDA);

    price = price.contiguous();
    discount = discount.contiguous();
    quantity = quantity.contiguous();
    q19_class = q19_class.contiguous();

    const int64_t n = price.numel();
    TORCH_CHECK(discount.numel() == n && quantity.numel() == n && q19_class.numel() == n,
                "all tensors must have the same number of elements");

    if (n == 0) {
        return 0.0;
    }

    auto out = torch::zeros({1}, price.options());
    const int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);

    q19_class_kernel<<<blocks, BLOCK_SIZE, 0, at::cuda::getCurrentCUDAStream()>>>(
        price.data_ptr<double>(),
        discount.data_ptr<double>(),
        quantity.data_ptr<double>(),
        q19_class.data_ptr<int32_t>(),
        out.data_ptr<double>(),
        n
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out.item<double>();
}

double q19_general_launcher(
    torch::Tensor price,
    torch::Tensor discount,
    torch::Tensor quantity,
    torch::Tensor brand_id,
    torch::Tensor container_grp,
    torch::Tensor p_size
) {
    TORCH_CHECK(price.scalar_type() == torch::kFloat64, "price must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(quantity.scalar_type() == torch::kFloat64, "quantity must be float64");
    TORCH_CHECK(brand_id.scalar_type() == torch::kInt32, "brand_id must be int32");
    TORCH_CHECK(container_grp.scalar_type() == torch::kInt32, "container_grp must be int32");
    TORCH_CHECK(p_size.scalar_type() == torch::kInt32, "p_size must be int32");

    if (!price.is_cuda()) price = price.to(torch::kCUDA);
    if (!discount.is_cuda()) discount = discount.to(torch::kCUDA);
    if (!quantity.is_cuda()) quantity = quantity.to(torch::kCUDA);
    if (!brand_id.is_cuda()) brand_id = brand_id.to(torch::kCUDA);
    if (!container_grp.is_cuda()) container_grp = container_grp.to(torch::kCUDA);
    if (!p_size.is_cuda()) p_size = p_size.to(torch::kCUDA);

    price = price.contiguous();
    discount = discount.contiguous();
    quantity = quantity.contiguous();
    brand_id = brand_id.contiguous();
    container_grp = container_grp.contiguous();
    p_size = p_size.contiguous();

    const int64_t n = price.numel();
    TORCH_CHECK(discount.numel() == n && quantity.numel() == n && brand_id.numel() == n &&
                container_grp.numel() == n && p_size.numel() == n,
                "all tensors must have the same number of elements");

    if (n == 0) {
        return 0.0;
    }

    auto out = torch::zeros({1}, price.options());
    const int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);

    q19_general_kernel<<<blocks, BLOCK_SIZE, 0, at::cuda::getCurrentCUDAStream()>>>(
        price.data_ptr<double>(),
        discount.data_ptr<double>(),
        quantity.data_ptr<double>(),
        brand_id.data_ptr<int32_t>(),
        container_grp.data_ptr<int32_t>(),
        p_size.data_ptr<int32_t>(),
        out.data_ptr<double>(),
        n
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out.item<double>();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q19_class_launcher", &q19_class_launcher, "TPC-H Q19 class-prefiltered revenue (CUDA)");
    m.def("q19_general_launcher", &q19_general_launcher, "TPC-H Q19 general revenue (CUDA)");
}
'''


def _load_cuda() -> Any:
    """Compile the CUDA extension from the embedded .cu source at import time."""
    tmpdir = tempfile.mkdtemp(prefix="q19_cuda_")
    cu_path = os.path.join(tmpdir, "_q19_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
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


def _to_torch(series: cudf.Series, dtype: torch.dtype) -> torch.Tensor:
    """Zero-copy-wrap a cuDF column through CuPy as a CUDA torch tensor where dtype already matches."""
    return torch.as_tensor(series.to_cupy(), dtype=dtype)


def _brands_distinct(brand1: str, brand2: str, brand3: str) -> bool:
    """Return whether the fast disjoint-disjunct part prefilter exactly matches reference encoding."""
    return (brand1 != brand2) and (brand1 != brand3) and (brand2 != brand3)


def _build_lineitem(df_lineitem: cudf.DataFrame, shipinstruct: str) -> cudf.DataFrame:
    """
    cuDF-side common lineitem pruning.

    This runs string predicates and the safe global quantity envelope before the join, reducing join rows.
    The CUDA kernel still applies the exact disjunct-specific quantity ranges.
    """
    li_mask = (
        ((df_lineitem["l_shipmode"] == "AIR") | (df_lineitem["l_shipmode"] == "AIR REG"))
        & (df_lineitem["l_shipinstruct"] == shipinstruct)
        & (df_lineitem["l_quantity"] >= 1.0)
        & (df_lineitem["l_quantity"] <= 30.0)
    )
    return df_lineitem.loc[
        li_mask,
        ["l_partkey", "l_quantity", "l_extendedprice", "l_discount"],
    ]


def _build_class_part(
    df_part: cudf.DataFrame,
    brand1: str,
    brand2: str,
    brand3: str,
) -> cudf.DataFrame:
    """
    cuDF-side part pruning for the fast path.

    Brand/container/size predicates are evaluated before the join and compressed to a tiny int32 class.
    The joined CUDA scan then reads fewer columns and fuses quantity filtering with revenue reduction.
    """
    cont = df_part["p_container"]
    size = df_part["p_size"]
    brand = df_part["p_brand"]

    sm_mask = (cont == "SM CASE") | (cont == "SM BOX") | (cont == "SM PACK") | (cont == "SM PKG")
    md_mask = (cont == "MED BAG") | (cont == "MED BOX") | (cont == "MED PKG") | (cont == "MED PACK")
    lg_mask = (cont == "LG CASE") | (cont == "LG BOX") | (cont == "LG PACK") | (cont == "LG PKG")

    mask1 = (brand == brand1) & sm_mask & (size >= 1) & (size <= 5)
    mask2 = (brand == brand2) & md_mask & (size >= 1) & (size <= 10)
    mask3 = (brand == brand3) & lg_mask & (size >= 1) & (size <= 15)

    pt1 = df_part.loc[mask1, ["p_partkey"]].copy()
    pt2 = df_part.loc[mask2, ["p_partkey"]].copy()
    pt3 = df_part.loc[mask3, ["p_partkey"]].copy()

    pt1["q19_cls"] = 1
    pt2["q19_cls"] = 2
    pt3["q19_cls"] = 3

    pt = cudf.concat([pt1, pt2, pt3], ignore_index=True)
    pt["q19_cls"] = pt["q19_cls"].astype("int32")
    return pt


def _build_general_part(
    df_part: cudf.DataFrame,
    brand1: str,
    brand2: str,
    brand3: str,
) -> cudf.DataFrame:
    """
    cuDF-side fallback part prep that preserves the reference where-based brand encoding.

    This path is used if brand parameters overlap. It still prunes impossible containers/sizes before
    join, then CUDA fuses the final three-way predicate and revenue reduction.
    """
    cont = df_part["p_container"]
    size = df_part["p_size"]
    brand = df_part["p_brand"]

    sm_mask = (cont == "SM CASE") | (cont == "SM BOX") | (cont == "SM PACK") | (cont == "SM PKG")
    md_mask = (cont == "MED BAG") | (cont == "MED BOX") | (cont == "MED PKG") | (cont == "MED PACK")
    lg_mask = (cont == "LG CASE") | (cont == "LG BOX") | (cont == "LG PACK") | (cont == "LG PKG")
    brand_mask = (brand == brand1) | (brand == brand2) | (brand == brand3)

    part_mask = brand_mask & (sm_mask | md_mask | lg_mask) & (size >= 1) & (size <= 15)
    pt = df_part.loc[part_mask, ["p_partkey", "p_size", "p_brand", "p_container"]].copy()

    pt_brand = pt["p_brand"]
    pt_cont = pt["p_container"]

    pt["p_brand_id"] = (
        (pt_brand == brand1).astype("int32") * 12
        + (pt_brand == brand2).astype("int32") * 23
        + (pt_brand == brand3).astype("int32") * 34
    )
    pt["p_container_grp"] = (
        (
            (pt_cont == "SM CASE")
            | (pt_cont == "SM BOX")
            | (pt_cont == "SM PACK")
            | (pt_cont == "SM PKG")
        ).astype("int32")
        * 1
        + (
            (pt_cont == "MED BAG")
            | (pt_cont == "MED BOX")
            | (pt_cont == "MED PKG")
            | (pt_cont == "MED PACK")
        ).astype("int32")
        * 2
        + (
            (pt_cont == "LG CASE")
            | (pt_cont == "LG BOX")
            | (pt_cont == "LG PACK")
            | (pt_cont == "LG PKG")
        ).astype("int32")
        * 3
    )
    pt["p_size"] = pt["p_size"].astype("int32")
    return pt[["p_partkey", "p_size", "p_brand_id", "p_container_grp"]]


def _query_core(
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    q19_class: torch.Tensor,
) -> torch.Tensor:
    """
    GPU CUDA hot path for the fast class-prefiltered plan.

    One CUDA kernel performs class-specific quantity filtering, conditional revenue loads, and a
    block-reduced global sum. This avoids eager PyTorch masks, temporary tensors, and multiple passes.
    """
    revenue = _EXT.q19_class_launcher(l_extendedprice, l_discount, l_quantity, q19_class)
    return torch.tensor(revenue, dtype=torch.float64, device=l_extendedprice.device)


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
          AND p_container IN ('SM CASE','SM BOX','SM PACK','SM PKG')
          AND l_quantity BETWEEN 1 AND 11
          AND p_size BETWEEN 1 AND 5
          AND l_shipmode IN ('AIR','AIR REG')
          AND l_shipinstruct = 'DELIVER IN PERSON')
        OR (p_partkey = l_partkey
          AND p_brand = 'Brand#23'
          AND p_container IN ('MED BAG','MED BOX','MED PKG','MED PACK')
          AND l_quantity BETWEEN 10 AND 20
          AND p_size BETWEEN 1 AND 10
          AND l_shipmode IN ('AIR','AIR REG')
          AND l_shipinstruct = 'DELIVER IN PERSON')
        OR (p_partkey = l_partkey
          AND p_brand = 'Brand#34'
          AND p_container IN ('LG CASE','LG BOX','LG PACK','LG PKG')
          AND l_quantity BETWEEN 20 AND 30
          AND p_size BETWEEN 1 AND 15
          AND l_shipmode IN ('AIR','AIR REG')
          AND l_shipinstruct = 'DELIVER IN PERSON').

    Description:
        TPC-H Q19 discounted revenue. cuDF handles string filters, safe pre-pruning, and the
        lineitem-part join. The hot numeric scan runs in hand-written CUDA: predicates, projection,
        and sum are fused into one coalesced pass with one double atomicAdd per block, reducing
        memory traffic and temporary allocations versus eager PyTorch masks.

    Params:
        tables: Dictionary containing cuDF DataFrames "lineitem" and "part".
        brand1, brand2, brand3: Brand literals for the three SQL disjuncts.
        shipinstruct: Ship instruction literal.
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    li = _build_lineitem(df_lineitem, shipinstruct)

    if _brands_distinct(brand1, brand2, brand3):
        pt = _build_class_part(df_part, brand1, brand2, brand3)
        joined = li.merge(pt, left_on="l_partkey", right_on="p_partkey", how="inner")

        l_quantity_t = _to_torch(joined["l_quantity"], torch.float64)
        l_extendedprice_t = _to_torch(joined["l_extendedprice"], torch.float64)
        l_discount_t = _to_torch(joined["l_discount"], torch.float64)
        q19_class_t = _to_torch(joined["q19_cls"], torch.int32)

        revenue = _EXT.q19_class_launcher(
            l_extendedprice_t,
            l_discount_t,
            l_quantity_t,
            q19_class_t,
        )
        return float(revenue)

    pt_general = _build_general_part(df_part, brand1, brand2, brand3)
    joined_general = li.merge(pt_general, left_on="l_partkey", right_on="p_partkey", how="inner")

    l_quantity_g = _to_torch(joined_general["l_quantity"], torch.float64)
    l_extendedprice_g = _to_torch(joined_general["l_extendedprice"], torch.float64)
    l_discount_g = _to_torch(joined_general["l_discount"], torch.float64)
    p_brand_id_g = _to_torch(joined_general["p_brand_id"], torch.int32)
    p_container_grp_g = _to_torch(joined_general["p_container_grp"], torch.int32)
    p_size_g = _to_torch(joined_general["p_size"], torch.int32)

    revenue_general = _EXT.q19_general_launcher(
        l_extendedprice_g,
        l_discount_g,
        l_quantity_g,
        p_brand_id_g,
        p_container_grp_g,
        p_size_g,
    )
    return float(revenue_general)
