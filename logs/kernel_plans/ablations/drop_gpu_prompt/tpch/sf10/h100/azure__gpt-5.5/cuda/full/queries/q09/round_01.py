import os
import tempfile
from typing import Any

import cupy as cp
import cudf
import torch
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

#include <cstdint>
#include <vector>

#define BLOCK_SIZE 256
#define MAX_BINS 2048

__global__ void q9_profit_kernel(
    const double* __restrict__ price,
    const double* __restrict__ discount,
    const double* __restrict__ supplycost,
    const double* __restrict__ quantity,
    const int64_t* __restrict__ nationkey,
    const int32_t* __restrict__ years,
    int64_t n_rows,
    int64_t n_nations,
    int32_t year_min,
    int32_t year_span,
    double* __restrict__ out_sums,
    int64_t* __restrict__ out_counts
) {
    __shared__ double s_sums[MAX_BINS];
    __shared__ unsigned long long s_counts[MAX_BINS];

    const int tid = threadIdx.x;
    const int64_t n_bins64 = n_nations * static_cast<int64_t>(year_span);
    const int n_bins = static_cast<int>(n_bins64);

    for (int b = tid; b < n_bins; b += blockDim.x) {
        s_sums[b] = 0.0;
        s_counts[b] = 0ULL;
    }
    __syncthreads();

    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;
         idx < n_rows;
         idx += stride) {
        const int64_t nat = nationkey[idx];
        const int32_t yr = years[idx];
        const int32_t yoff = yr - year_min;

        if (nat >= 0 && nat < n_nations && yoff >= 0 && yoff < year_span) {
            const double amount =
                price[idx] * (1.0 - discount[idx]) - supplycost[idx] * quantity[idx];
            const int bin = static_cast<int>(nat * static_cast<int64_t>(year_span) + yoff);
            atomicAdd(&s_sums[bin], amount);
            atomicAdd(&s_counts[bin], 1ULL);
        }
    }
    __syncthreads();

    for (int b = tid; b < n_bins; b += blockDim.x) {
        const unsigned long long c = s_counts[b];
        if (c != 0ULL) {
            atomicAdd(&out_sums[b], s_sums[b]);
            atomicAdd(reinterpret_cast<unsigned long long*>(&out_counts[b]), c);
        }
    }
}

std::vector<torch::Tensor> q9_profit_launcher(
    torch::Tensor price,
    torch::Tensor discount,
    torch::Tensor supplycost,
    torch::Tensor quantity,
    torch::Tensor nationkey,
    torch::Tensor years,
    int64_t n_nations,
    int32_t year_min,
    int32_t year_span
) {
    TORCH_CHECK(price.scalar_type() == torch::kFloat64, "price must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(supplycost.scalar_type() == torch::kFloat64, "supplycost must be float64");
    TORCH_CHECK(quantity.scalar_type() == torch::kFloat64, "quantity must be float64");
    TORCH_CHECK(nationkey.scalar_type() == torch::kInt64, "nationkey must be int64");
    TORCH_CHECK(years.scalar_type() == torch::kInt32, "years must be int32");

    if (!price.is_cuda()) price = price.cuda();
    if (!discount.is_cuda()) discount = discount.cuda();
    if (!supplycost.is_cuda()) supplycost = supplycost.cuda();
    if (!quantity.is_cuda()) quantity = quantity.cuda();
    if (!nationkey.is_cuda()) nationkey = nationkey.cuda();
    if (!years.is_cuda()) years = years.cuda();

    price = price.contiguous();
    discount = discount.contiguous();
    supplycost = supplycost.contiguous();
    quantity = quantity.contiguous();
    nationkey = nationkey.contiguous();
    years = years.contiguous();

    const int64_t n_rows = price.numel();
    TORCH_CHECK(discount.numel() == n_rows, "discount length mismatch");
    TORCH_CHECK(supplycost.numel() == n_rows, "supplycost length mismatch");
    TORCH_CHECK(quantity.numel() == n_rows, "quantity length mismatch");
    TORCH_CHECK(nationkey.numel() == n_rows, "nationkey length mismatch");
    TORCH_CHECK(years.numel() == n_rows, "years length mismatch");
    TORCH_CHECK(n_nations > 0, "n_nations must be positive");
    TORCH_CHECK(year_span > 0, "year_span must be positive");

    const int64_t n_bins = n_nations * static_cast<int64_t>(year_span);
    TORCH_CHECK(n_bins <= MAX_BINS, "too many nation/year bins for q9 CUDA kernel");

    auto sums = torch::zeros({n_bins}, price.options());
    auto counts = torch::zeros(
        {n_bins},
        torch::TensorOptions().dtype(torch::kInt64).device(price.device())
    );

    if (n_rows > 0) {
        int blocks = static_cast<int>((n_rows + BLOCK_SIZE - 1) / BLOCK_SIZE);
        if (blocks > 4096) {
            blocks = 4096;
        }
        const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        q9_profit_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
            price.data_ptr<double>(),
            discount.data_ptr<double>(),
            supplycost.data_ptr<double>(),
            quantity.data_ptr<double>(),
            nationkey.data_ptr<int64_t>(),
            years.data_ptr<int32_t>(),
            n_rows,
            n_nations,
            year_min,
            year_span,
            sums.data_ptr<double>(),
            counts.data_ptr<int64_t>()
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return {sums, counts};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q9_profit_launcher", &q9_profit_launcher, "TPC-H Q9 nation/year profit aggregation (CUDA)");
}
'''


def _load_cuda() -> Any:
    """Compile the CUDA extension from the in-module source string."""
    tmpdir = tempfile.mkdtemp(prefix="q9_cuda_")
    cu_path = os.path.join(tmpdir, "_q9_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q9_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


_EXT = _load_cuda()


def _torch_to_cudf_series(tensor: torch.Tensor) -> cudf.Series:
    """Create a cuDF Series from a CUDA torch tensor through DLPack without a host copy."""
    tensor = tensor.contiguous()
    arr = cp.from_dlpack(tensor)
    return cudf.Series(arr)


def _empty_result(df_nation: cudf.DataFrame) -> cudf.DataFrame:
    """Return an empty result with the same public schema as the SQL query."""
    return cudf.DataFrame(
        {
            "nation": cudf.Series([], dtype=df_nation["n_name"].dtype),
            "o_year": cudf.Series([], dtype="int32"),
            "sum_profit": cudf.Series([], dtype="float64"),
        }
    )


def _query_core(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    ps_supplycost: torch.Tensor,
    l_quantity: torch.Tensor,
    s_nationkey: torch.Tensor,
    o_year: torch.Tensor,
    n_nations: int,
    year_min: int,
    year_span: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Run the numeric hot path on GPU in one hand-written CUDA kernel.

    The kernel fuses projection and fixed-size GROUP BY aggregation:
    amount = l_extendedprice * (1 - l_discount) - ps_supplycost * l_quantity,
    accumulated into nation/year bins.  It avoids materializing the per-row
    amount column and replaces a large cuDF groupby over joined rows with one
    coalesced CUDA pass plus per-block shared-memory aggregation.
    """
    sums, counts = _EXT.q9_profit_launcher(
        l_extendedprice,
        l_discount,
        ps_supplycost,
        l_quantity,
        s_nationkey,
        o_year,
        int(n_nations),
        int(year_min),
        int(year_span),
    )
    return sums, counts


def run_query(tables: dict[str, cudf.DataFrame], name_pattern: str = "green") -> cudf.DataFrame:
    """
    SQL:
        SELECT nation, o_year, sum(amount) AS sum_profit
        FROM (
            SELECT n_name AS nation,
                   extract(year FROM o_orderdate) AS o_year,
                   l_extendedprice * (1 - l_discount) - ps_supplycost * l_quantity AS amount
            FROM part, supplier, lineitem, partsupp, orders, nation
            WHERE s_suppkey = l_suppkey
              AND ps_suppkey = l_suppkey
              AND ps_partkey = l_partkey
              AND p_partkey = l_partkey
              AND o_orderkey = l_orderkey
              AND s_nationkey = n_nationkey
              AND p_name LIKE '%green%'
        ) AS profit
        GROUP BY nation, o_year
        ORDER BY nation, o_year DESC;

    Description:
        TPC-H Q9 - Product Type Profit Measure.  cuDF performs string filtering
        and relational joins, where its hash joins and string kernels are the
        appropriate execution path.  After the joined row set is compacted to
        only the needed numeric columns, a custom CUDA kernel computes profit
        and aggregates directly into small nation/year bins in one GPU pass.
        This is faster than materializing an amount column followed by a large
        cuDF groupby because it reduces temporary memory traffic and uses
        shared-memory per-block aggregation with only one global atomic per
        populated bin per block.

    Params:
        tables: Mapping of TPC-H table names to cuDF DataFrames.
        name_pattern: Substring pattern used by the reference
            p_name.str.contains(name_pattern.replace('%', '')) filter.
    """
    df_part = tables["part"]
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_partsupp = tables["partsupp"]
    df_orders = tables["orders"]
    df_nation = tables["nation"]

    pat = name_pattern.replace("%", "")

    parts_filtered = df_part[df_part["p_name"].str.contains(pat)][["p_partkey"]]
    if len(parts_filtered) == 0:
        return _empty_result(df_nation)

    li_cols = [
        "l_partkey",
        "l_suppkey",
        "l_orderkey",
        "l_extendedprice",
        "l_discount",
        "l_quantity",
    ]
    li_parts = df_lineitem[li_cols].merge(
        parts_filtered,
        left_on="l_partkey",
        right_on="p_partkey",
        how="inner",
    )
    if len(li_parts) == 0:
        return _empty_result(df_nation)
    if "p_partkey" in li_parts._column_names:
        li_parts = li_parts.drop(columns=["p_partkey"])

    ps_cols = ["ps_partkey", "ps_suppkey", "ps_supplycost"]
    li_ps = li_parts.merge(
        df_partsupp[ps_cols],
        left_on=["l_partkey", "l_suppkey"],
        right_on=["ps_partkey", "ps_suppkey"],
        how="inner",
    )
    if len(li_ps) == 0:
        return _empty_result(df_nation)
    drop_cols = [c for c in ("ps_partkey", "ps_suppkey") if c in li_ps._column_names]
    if drop_cols:
        li_ps = li_ps.drop(columns=drop_cols)

    supp_cols = ["s_suppkey", "s_nationkey"]
    li_ps_s = li_ps.merge(
        df_supplier[supp_cols],
        left_on="l_suppkey",
        right_on="s_suppkey",
        how="inner",
    )
    if len(li_ps_s) == 0:
        return _empty_result(df_nation)
    if "s_suppkey" in li_ps_s._column_names:
        li_ps_s = li_ps_s.drop(columns=["s_suppkey"])

    orders_year = cudf.DataFrame(
        {
            "o_orderkey": df_orders["o_orderkey"],
            "o_year": df_orders["o_orderdate"].dt.year.astype("int32"),
        }
    )
    joined = li_ps_s.merge(
        orders_year,
        left_on="l_orderkey",
        right_on="o_orderkey",
        how="inner",
    )
    if len(joined) == 0:
        return _empty_result(df_nation)

    year_min = int(orders_year["o_year"].min())
    year_max = int(orders_year["o_year"].max())
    year_span = year_max - year_min + 1
    n_nations = int(df_nation["n_nationkey"].max()) + 1

    price_t = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64)
    discount_t = torch.as_tensor(joined["l_discount"].to_cupy(), dtype=torch.float64)
    supplycost_t = torch.as_tensor(joined["ps_supplycost"].to_cupy(), dtype=torch.float64)
    quantity_t = torch.as_tensor(joined["l_quantity"].to_cupy(), dtype=torch.float64)
    nation_t = torch.as_tensor(joined["s_nationkey"].to_cupy(), dtype=torch.int64)
    year_t = torch.as_tensor(joined["o_year"].to_cupy(), dtype=torch.int32)

    sums_t, counts_t = _query_core(
        price_t,
        discount_t,
        supplycost_t,
        quantity_t,
        nation_t,
        year_t,
        n_nations,
        year_min,
        year_span,
    )

    n_bins = n_nations * year_span
    dense = cudf.DataFrame(
        {
            "n_nationkey": cudf.Series(
                [bin_id // year_span for bin_id in range(n_bins)], dtype="int64"
            ),
            "o_year": cudf.Series(
                [year_min + (bin_id % year_span) for bin_id in range(n_bins)], dtype="int32"
            ),
            "sum_profit": _torch_to_cudf_series(sums_t),
            "_cnt": _torch_to_cudf_series(counts_t),
        }
    )

    dense = dense[dense["_cnt"] > 0].drop(columns=["_cnt"])
    if len(dense) == 0:
        return _empty_result(df_nation)

    grouped = dense.merge(
        df_nation[["n_nationkey", "n_name"]],
        on="n_nationkey",
        how="inner",
    )
    grouped = grouped.rename(columns={"n_name": "nation"})
    grouped = grouped.sort_values(
        ["nation", "o_year"],
        ascending=[True, False],
    ).reset_index(drop=True)

    return cudf.DataFrame(
        {
            "nation": grouped["nation"],
            "o_year": grouped["o_year"],
            "sum_profit": grouped["sum_profit"],
        }
    )
