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
#include <c10/cuda/CUDAException.h>
#include <cstdint>

#define BLOCK_SIZE 256
#define NUM_WARPS (BLOCK_SIZE / 32)

__inline__ __device__ double warp_reduce_sum(double v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffff, v, offset);
    }
    return v;
}

__global__ void q7_kernel(
    const int32_t* __restrict__ supp_code,
    const int32_t* __restrict__ cust_code,
    const int32_t* __restrict__ shipdate_days,
    const double* __restrict__ extendedprice,
    const double* __restrict__ discount,
    int32_t date_lo,
    int32_t date_hi,
    int32_t y1995_start,
    int32_t y1996_start,
    int32_t y1997_start,
    double* __restrict__ out,
    int64_t n
) {
    __shared__ double warp_sums[NUM_WARPS * 8];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;

    int key = -1;
    double rev = 0.0;

    if (idx < n) {
        const int32_t sd = shipdate_days[idx];
        const int32_t s = supp_code[idx];
        const int32_t c = cust_code[idx];

        const bool keep =
            (sd >= date_lo) && (sd <= date_hi) &&
            (sd >= y1995_start) && (sd < y1997_start) &&
            (s != c);

        if (keep) {
            const int32_t year_off = (sd >= y1996_start) ? 1 : 0;
            key = static_cast<int>(s) * 4 + static_cast<int>(c) * 2 + static_cast<int>(year_off);

            const double p = extendedprice[idx];
            const double d = discount[idx];
            rev = p * (1.0 - d);
        }
    }

    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        const double v = (key == g) ? rev : 0.0;
        const double wsum = warp_reduce_sum(v);
        if (lane == 0) {
            warp_sums[warp * 8 + g] = wsum;
        }
    }

    __syncthreads();

    if (warp == 0) {
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            double v = (lane < NUM_WARPS) ? warp_sums[lane * 8 + g] : 0.0;
            v = warp_reduce_sum(v);
            if (lane == 0 && v != 0.0) {
                atomicAdd(out + g, v);
            }
        }
    }
}

torch::Tensor q7_launcher(
    torch::Tensor supp_code,
    torch::Tensor cust_code,
    torch::Tensor shipdate_days,
    torch::Tensor extendedprice,
    torch::Tensor discount,
    int32_t date_lo,
    int32_t date_hi,
    int32_t y1995_start,
    int32_t y1996_start,
    int32_t y1997_start
) {
    if (!supp_code.is_cuda()) supp_code = supp_code.to(torch::kCUDA);
    if (!cust_code.is_cuda()) cust_code = cust_code.to(torch::kCUDA);
    if (!shipdate_days.is_cuda()) shipdate_days = shipdate_days.to(torch::kCUDA);
    if (!extendedprice.is_cuda()) extendedprice = extendedprice.to(torch::kCUDA);
    if (!discount.is_cuda()) discount = discount.to(torch::kCUDA);

    supp_code = supp_code.contiguous();
    cust_code = cust_code.contiguous();
    shipdate_days = shipdate_days.contiguous();
    extendedprice = extendedprice.contiguous();
    discount = discount.contiguous();

    TORCH_CHECK(supp_code.scalar_type() == torch::kInt32, "supp_code must be int32");
    TORCH_CHECK(cust_code.scalar_type() == torch::kInt32, "cust_code must be int32");
    TORCH_CHECK(shipdate_days.scalar_type() == torch::kInt32, "shipdate_days must be int32");
    TORCH_CHECK(extendedprice.scalar_type() == torch::kFloat64, "extendedprice must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");

    const int64_t n = supp_code.numel();
    TORCH_CHECK(cust_code.numel() == n, "cust_code length mismatch");
    TORCH_CHECK(shipdate_days.numel() == n, "shipdate_days length mismatch");
    TORCH_CHECK(extendedprice.numel() == n, "extendedprice length mismatch");
    TORCH_CHECK(discount.numel() == n, "discount length mismatch");

    auto out = torch::zeros({8}, extendedprice.options());

    if (n > 0) {
        const int blocks = static_cast<int>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
        q7_kernel<<<blocks, BLOCK_SIZE, 0, at::cuda::getCurrentCUDAStream()>>>(
            supp_code.data_ptr<int32_t>(),
            cust_code.data_ptr<int32_t>(),
            shipdate_days.data_ptr<int32_t>(),
            extendedprice.data_ptr<double>(),
            discount.data_ptr<double>(),
            date_lo,
            date_hi,
            y1995_start,
            y1996_start,
            y1997_start,
            out.data_ptr<double>(),
            n
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q7_launcher", &q7_launcher, "TPC-H Q7 fixed-group revenue aggregation (CUDA)");
}
'''


def _load_cuda() -> Any:
    """Compile the CUDA extension from the in-module .cu string on disk."""
    tmpdir = tempfile.mkdtemp(prefix="q7_cuda_")
    cu_path = os.path.join(tmpdir, "_q7_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)

    return load(
        name="q7_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


_EXT = _load_cuda()


def _epoch_days(date_text: str) -> int:
    """Return int32-compatible Unix epoch days on CPU for SQL date bounds."""
    return int(pd.to_datetime(date_text).timestamp() // 86400)


def _empty_result() -> cudf.DataFrame:
    """Create an empty cuDF result with the exact query columns and dtypes."""
    return cudf.DataFrame(
        {
            "supp_nation": cudf.Series([], dtype="object"),
            "cust_nation": cudf.Series([], dtype="object"),
            "l_year": cudf.Series([], dtype="int32"),
            "revenue": cudf.Series([], dtype="float64"),
        }
    )


def _query_core(
    supp_nation_code: torch.Tensor,
    cust_nation_code: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Run the hot aggregation on GPU in one fused CUDA kernel.

    The kernel scans compact joined tensors once, applies the remaining date and
    cross-nation predicates in registers, conditionally loads price/discount only
    for kept rows, computes volume, and reduces into the eight fixed Q7 groups
    using warp/block reductions plus one atomic add per group per block. This
    replaces multiple eager PyTorch masks, temporary tensors, and scatter_add.
    """
    y1995_start = _epoch_days("1995-01-01")
    y1996_start = _epoch_days("1996-01-01")
    y1997_start = _epoch_days("1997-01-01")

    revenue = _EXT.q7_launcher(
        supp_nation_code,
        cust_nation_code,
        l_shipdate_days,
        l_extendedprice,
        l_discount,
        int(shipdate_lo_days),
        int(shipdate_hi_days),
        int(y1995_start),
        int(y1996_start),
        int(y1997_start),
    )

    group_ids = torch.arange(8, dtype=torch.int64, device=revenue.device)
    out_supp = (group_ids // 4).to(torch.int32)
    out_cust = ((group_ids // 2) % 2).to(torch.int32)
    out_year = (group_ids % 2).to(torch.int32) + 1995

    valid = (((out_supp == 0) & (out_cust == 1)) | ((out_supp == 1) & (out_cust == 0))) & (
        revenue > 0
    )
    return out_supp[valid], out_cust[valid], out_year[valid], revenue[valid]


def run_query(
    tables: dict[str, cudf.DataFrame],
    nation_a: str = "FRANCE",
    nation_b: str = "GERMANY",
    shipdate_lo: str = "1995-01-01",
    shipdate_hi: str = "1996-12-31",
) -> cudf.DataFrame:
    """
    SQL:
      SELECT supp_nation, cust_nation, l_year, sum(volume) AS revenue
      FROM (
        SELECT n1.n_name AS supp_nation, n2.n_name AS cust_nation,
               extract(year FROM l_shipdate) AS l_year,
               l_extendedprice * (1 - l_discount) AS volume
        FROM supplier, lineitem, orders, customer, nation n1, nation n2
        WHERE s_suppkey = l_suppkey
          AND o_orderkey = l_orderkey
          AND c_custkey = o_custkey
          AND s_nationkey = n1.n_nationkey
          AND c_nationkey = n2.n_nationkey
          AND ((n1.n_name = 'FRANCE' AND n2.n_name = 'GERMANY')
            OR (n1.n_name = 'GERMANY' AND n2.n_name = 'FRANCE'))
          AND l_shipdate BETWEEN DATE '1995-01-01' AND DATE '1996-12-31'
      ) AS shipping
      GROUP BY supp_nation, cust_nation, l_year
      ORDER BY supp_nation, cust_nation, l_year;

    Description:
      TPC-H Q7 shipping revenue between two nation pairs by year. cuDF performs
      string handling, dimension filtering, and relational joins, with the
      lineitem date predicate pushed before joins to reduce join volume. The bulk
      numeric filter/project/group-by over the compact joined columns runs in a
      fused hand-written CUDA kernel, avoiding PyTorch mask materialization,
      multiple tensor passes, and scatter_add temporaries. The scan is primarily
      memory-bound, so the CUDA path uses coalesced loads, conditional decimal
      loads, and block reductions before global atomics.

    Params:
      tables: Mapping of TPC-H table names to cuDF DataFrames.
      nation_a: First nation name; encoded as code 0.
      nation_b: Second nation name; encoded as code 1.
      shipdate_lo: Inclusive lower l_shipdate bound.
      shipdate_hi: Inclusive upper l_shipdate bound.
    """
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_customer = tables["customer"]
    df_nation = tables["nation"]

    shipdate_lo_days = _epoch_days(shipdate_lo)
    shipdate_hi_days = _epoch_days(shipdate_hi)

    nations2 = df_nation[df_nation["n_name"].isin([nation_a, nation_b])][
        ["n_nationkey", "n_name"]
    ].copy()
    if len(nations2) == 0:
        return _empty_result()

    nations2["nation_code"] = (nations2["n_name"] == nation_b).astype("int32")

    sup_nation = nations2[["n_nationkey", "nation_code"]].rename(
        columns={"n_nationkey": "s_nationkey", "nation_code": "supp_code"}
    )
    cust_nation = nations2[["n_nationkey", "nation_code"]].rename(
        columns={"n_nationkey": "c_nationkey", "nation_code": "cust_code"}
    )

    sup = df_supplier[["s_suppkey", "s_nationkey"]].merge(
        sup_nation, on="s_nationkey", how="inner"
    )[["s_suppkey", "supp_code"]]
    cust = df_customer[["c_custkey", "c_nationkey"]].merge(
        cust_nation, on="c_nationkey", how="inner"
    )[["c_custkey", "cust_code"]]

    if len(sup) == 0 or len(cust) == 0:
        return _empty_result()

    l_shipdate_days_all = (
        (df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")
    )
    date_mask = (l_shipdate_days_all >= shipdate_lo_days) & (
        l_shipdate_days_all <= shipdate_hi_days
    )

    li = df_lineitem.loc[
        date_mask,
        ["l_orderkey", "l_suppkey", "l_extendedprice", "l_discount"],
    ].copy()
    li["l_shipdate_days"] = l_shipdate_days_all[date_mask]

    if len(li) == 0:
        return _empty_result()

    li = li.merge(sup, left_on="l_suppkey", right_on="s_suppkey", how="inner")
    if len(li) == 0:
        return _empty_result()

    oc = df_orders[["o_orderkey", "o_custkey"]].merge(
        cust, left_on="o_custkey", right_on="c_custkey", how="inner"
    )[["o_orderkey", "cust_code"]]
    if len(oc) == 0:
        return _empty_result()

    joined = li.merge(oc, left_on="l_orderkey", right_on="o_orderkey", how="inner")
    if len(joined) == 0:
        return _empty_result()

    supp_t = torch.as_tensor(joined["supp_code"].to_cupy(), dtype=torch.int32)
    cust_t = torch.as_tensor(joined["cust_code"].to_cupy(), dtype=torch.int32)
    ship_t = torch.as_tensor(joined["l_shipdate_days"].to_cupy(), dtype=torch.int32)
    price_t = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64)
    disc_t = torch.as_tensor(joined["l_discount"].to_cupy(), dtype=torch.float64)

    supp_out, cust_out, year_out, rev_out = _query_core(
        supp_t,
        cust_t,
        ship_t,
        price_t,
        disc_t,
        shipdate_lo_days,
        shipdate_hi_days,
    )

    supp_cpu = supp_out.cpu().numpy()
    cust_cpu = cust_out.cpu().numpy()
    year_cpu = year_out.cpu().numpy()
    rev_cpu = rev_out.cpu().numpy()

    supp_names = [nation_a if int(v) == 0 else nation_b for v in supp_cpu]
    cust_names = [nation_a if int(v) == 0 else nation_b for v in cust_cpu]

    result = cudf.DataFrame(
        {
            "supp_nation": cudf.Series(supp_names),
            "cust_nation": cudf.Series(cust_names),
            "l_year": year_cpu,
            "revenue": rev_cpu,
        }
    )
    result = result.sort_values(["supp_nation", "cust_nation", "l_year"]).reset_index(drop=True)
    return result
