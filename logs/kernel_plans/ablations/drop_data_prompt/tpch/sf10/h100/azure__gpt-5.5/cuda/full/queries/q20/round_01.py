import os
import tempfile
from typing import Any

import cudf
import pandas as pd
import torch
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#define BLOCK_SIZE 256

__global__ void q20_date_mask_kernel(
    const int32_t* __restrict__ shipdate_days,
    int32_t date_lo,
    int32_t date_hi,
    bool* __restrict__ out_mask,
    int64_t n
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        int32_t d = shipdate_days[idx];
        out_mask[idx] = (d >= date_lo) && (d < date_hi);
    }
}

__global__ void q20_partsupp_qual_kernel(
    const int64_t* __restrict__ ps_availqty,
    const double* __restrict__ sum_qty,
    bool* __restrict__ out_mask,
    int64_t n
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        double s = sum_qty[idx];
        double a = static_cast<double>(ps_availqty[idx]);
        out_mask[idx] = (s > 0.0) && (a > 0.5 * s);
    }
}

torch::Tensor q20_date_mask_launcher(
    torch::Tensor shipdate_days,
    int32_t date_lo,
    int32_t date_hi
) {
    if (!shipdate_days.is_cuda()) {
        shipdate_days = shipdate_days.cuda();
    }
    shipdate_days = shipdate_days.contiguous();

    TORCH_CHECK(shipdate_days.scalar_type() == torch::kInt32, "shipdate_days must be int32 epoch days");
    TORCH_CHECK(shipdate_days.dim() == 1, "shipdate_days must be 1-D");

    const at::cuda::OptionalCUDAGuard device_guard(device_of(shipdate_days));
    int64_t n = shipdate_days.numel();
    auto out = torch::empty({n}, shipdate_days.options().dtype(torch::kBool));

    if (n > 0) {
        int blocks = static_cast<int>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
        q20_date_mask_kernel<<<blocks, BLOCK_SIZE, 0, at::cuda::getCurrentCUDAStream()>>>(
            shipdate_days.data_ptr<int32_t>(),
            date_lo,
            date_hi,
            out.data_ptr<bool>(),
            n
        );
        cudaError_t err = cudaGetLastError();
        TORCH_CHECK(err == cudaSuccess, "q20_date_mask_kernel launch failed: ", cudaGetErrorString(err));
    }
    return out;
}

torch::Tensor q20_partsupp_qual_launcher(
    torch::Tensor ps_availqty,
    torch::Tensor sum_qty
) {
    if (!ps_availqty.is_cuda()) {
        ps_availqty = ps_availqty.cuda();
    }
    if (!sum_qty.is_cuda()) {
        sum_qty = sum_qty.cuda();
    }
    ps_availqty = ps_availqty.contiguous();
    sum_qty = sum_qty.contiguous();

    TORCH_CHECK(ps_availqty.scalar_type() == torch::kInt64, "ps_availqty must be int64");
    TORCH_CHECK(sum_qty.scalar_type() == torch::kFloat64, "sum_qty must be float64");
    TORCH_CHECK(ps_availqty.dim() == 1 && sum_qty.dim() == 1, "inputs must be 1-D");
    TORCH_CHECK(ps_availqty.numel() == sum_qty.numel(), "input lengths must match");

    const at::cuda::OptionalCUDAGuard device_guard(device_of(ps_availqty));
    int64_t n = ps_availqty.numel();
    auto out = torch::empty({n}, ps_availqty.options().dtype(torch::kBool));

    if (n > 0) {
        int blocks = static_cast<int>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
        q20_partsupp_qual_kernel<<<blocks, BLOCK_SIZE, 0, at::cuda::getCurrentCUDAStream()>>>(
            ps_availqty.data_ptr<int64_t>(),
            sum_qty.data_ptr<double>(),
            out.data_ptr<bool>(),
            n
        );
        cudaError_t err = cudaGetLastError();
        TORCH_CHECK(err == cudaSuccess, "q20_partsupp_qual_kernel launch failed: ", cudaGetErrorString(err));
    }
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q20_date_mask_launcher", &q20_date_mask_launcher, "TPC-H Q20 lineitem shipdate mask (CUDA)");
    m.def("q20_partsupp_qual_launcher", &q20_partsupp_qual_launcher, "TPC-H Q20 partsupp qualification mask (CUDA)");
}
'''


def _load_cuda() -> Any:
    """Compile the small CUDA extension once at import time.

    The device code runs two memory-bound boolean-mask passes on the GPU:
    one for lineitem date filtering and one for the post-aggregation
    partsupp availability predicate.  Keeping these predicates in CUDA
    avoids eager PyTorch expression temporaries and lets cuDF consume the
    resulting device masks directly.
    """
    tmpdir = tempfile.mkdtemp(prefix="q20_cuda_")
    cu_path = os.path.join(tmpdir, "_q20_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)

    return load(
        name="q20_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


_EXT = _load_cuda()


def _lineitem_date_mask(
    l_shipdate_days: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> torch.Tensor:
    """Return a CUDA boolean mask for the lineitem shipdate range.

    Runs in the hand-written CUDA extension over int32 epoch-day tensors.
    This is a coalesced, one-pass, memory-bound scan that replaces separate
    eager comparison kernels and a temporary conjunction mask.
    """
    return _EXT.q20_date_mask_launcher(
        l_shipdate_days,
        int(shipdate_lo_days),
        int(shipdate_hi_days),
    )


def _partsupp_qual_mask(
    ps_availqty: torch.Tensor,
    sum_qty: torch.Tensor,
) -> torch.Tensor:
    """Return a CUDA boolean mask for ``ps_availqty > 0.5 * sum(l_quantity)``.

    Runs in the hand-written CUDA extension after cuDF has produced the
    grouped lineitem sums and joined them to candidate partsupp rows.  The
    predicate is fused into one coalesced CUDA pass and preserves the
    reference's float64 aggregate comparison semantics.
    """
    return _EXT.q20_partsupp_qual_launcher(ps_availqty, sum_qty)


def run_query(
    tables: dict[str, cudf.DataFrame],
    name_prefix: str = "forest",
    nation_name: str = "CANADA",
    shipdate_lo: str = "1994-01-01",
    shipdate_hi: str = "1995-01-01",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT s_name, s_address
        FROM supplier, nation
        WHERE s_suppkey IN (
            SELECT ps_suppkey
            FROM partsupp
            WHERE ps_partkey IN (
                SELECT p_partkey
                FROM part
                WHERE p_name LIKE 'forest%')
              AND ps_availqty > (
                SELECT 0.5 * sum(l_quantity)
                FROM lineitem
                WHERE l_partkey = ps_partkey
                  AND l_suppkey = ps_suppkey
                  AND l_shipdate >= DATE '1994-01-01'
                  AND l_shipdate <  DATE '1995-01-01'))
          AND s_nationkey = n_nationkey
          AND n_name = 'CANADA'
        ORDER BY s_name;

    Description:
        TPC-H Q20.  cuDF performs string filtering, hash joins, grouping, and
        final ordering.  The bulk memory-bound predicate scans run in fused
        hand-written CUDA kernels: one pass builds the lineitem date mask over
        int32 epoch days, and one pass applies the availability-vs-float64-sum
        predicate after the groupby/join.  This avoids the reference plan's
        expensive PyTorch pair-wise unique/scatter path and reduces temporary
        tensor work while keeping the same output columns, order, and dtypes.

    Params:
        tables: Dictionary containing cudf DataFrames for supplier, nation,
            partsupp, part, and lineitem.
        name_prefix: Prefix used for p_name LIKE '<prefix>%'.
        nation_name: Nation name filter.
        shipdate_lo: Inclusive lower shipdate bound.
        shipdate_hi: Exclusive upper shipdate bound.
    """
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]
    df_partsupp = tables["partsupp"]
    df_part = tables["part"]
    df_lineitem = tables["lineitem"]

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    part_mask = df_part["p_name"].str.startswith(name_prefix)
    filtered_part = df_part.loc[part_mask, ["p_partkey"]]

    filtered_partsupp = df_partsupp.merge(
        filtered_part,
        left_on="ps_partkey",
        right_on="p_partkey",
        how="inner",
    )[["ps_partkey", "ps_suppkey", "ps_availqty"]]

    l_shipdate_days_series = (
        (df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")
    )
    l_shipdate_days_t = torch.as_tensor(
        l_shipdate_days_series.to_cupy(),
        dtype=torch.int32,
    )
    li_mask_t = _lineitem_date_mask(
        l_shipdate_days_t,
        shipdate_lo_days,
        shipdate_hi_days,
    )
    li_mask = cudf.Series(li_mask_t)

    filtered_lineitem = df_lineitem.loc[
        li_mask,
        ["l_partkey", "l_suppkey", "l_quantity"],
    ]
    filtered_lineitem["l_quantity"] = filtered_lineitem["l_quantity"].astype("float64")

    li_agg = filtered_lineitem.groupby(
        ["l_partkey", "l_suppkey"],
        as_index=False,
    ).agg({"l_quantity": "sum"})

    ps_with_sum = filtered_partsupp.merge(
        li_agg,
        left_on=["ps_partkey", "ps_suppkey"],
        right_on=["l_partkey", "l_suppkey"],
        how="inner",
    )

    ps_availqty_t = torch.as_tensor(
        ps_with_sum["ps_availqty"].to_cupy(),
        dtype=torch.int64,
    )
    sum_qty_t = torch.as_tensor(
        ps_with_sum["l_quantity"].to_cupy(),
        dtype=torch.float64,
    )
    qual_mask_t = _partsupp_qual_mask(ps_availqty_t, sum_qty_t)
    qual_mask = cudf.Series(qual_mask_t)

    qualifying_suppkeys = (
        ps_with_sum.loc[qual_mask, ["ps_suppkey"]]
        .drop_duplicates()
        .rename(columns={"ps_suppkey": "s_suppkey"})
    )

    nation_filtered = df_nation.loc[
        df_nation["n_name"] == nation_name,
        ["n_nationkey"],
    ]
    supplier_in_nation = df_supplier.merge(
        nation_filtered,
        left_on="s_nationkey",
        right_on="n_nationkey",
        how="inner",
    )

    result = supplier_in_nation.merge(
        qualifying_suppkeys,
        on="s_suppkey",
        how="inner",
    )[["s_name", "s_address"]]

    result = result.sort_values("s_name").reset_index(drop=True)
    return result
