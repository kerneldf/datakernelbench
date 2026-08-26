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
#include <cuda_runtime.h>
#include <vector>
#include <cstdint>

#define BLOCK_SIZE 1024

__global__ void q9_agg_kernel(
    const double* __restrict__ extendedprice,
    const double* __restrict__ discount,
    const double* __restrict__ supplycost,
    const double* __restrict__ quantity,
    const int32_t* __restrict__ nationkey,
    const int32_t* __restrict__ order_year,
    int32_t n_nations,
    int32_t year_min,
    int32_t year_span,
    double* __restrict__ global_sums,
    unsigned long long* __restrict__ global_counts,
    int64_t n_rows,
    int32_t n_groups
) {
    extern __shared__ unsigned char smem[];
    double* block_sums = reinterpret_cast<double*>(smem);
    unsigned long long* block_counts = reinterpret_cast<unsigned long long*>(block_sums + n_groups);

    int tid = threadIdx.x;

    for (int g = tid; g < n_groups; g += blockDim.x) {
        block_sums[g] = 0.0;
        block_counts[g] = 0ULL;
    }
    __syncthreads();

    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;
    if (idx < n_rows) {
        int32_t nk = nationkey[idx];
        int32_t yr = order_year[idx];
        int32_t yoff = yr - year_min;

        if (nk >= 0 && nk < n_nations && yoff >= 0 && yoff < year_span) {
            int32_t g = nk * year_span + yoff;
            double amount = extendedprice[idx] * (1.0 - discount[idx]) - supplycost[idx] * quantity[idx];
            atomicAdd(&block_sums[g], amount);
            atomicAdd(&block_counts[g], 1ULL);
        }
    }
    __syncthreads();

    for (int g = tid; g < n_groups; g += blockDim.x) {
        double s = block_sums[g];
        unsigned long long c = block_counts[g];
        if (c != 0ULL) {
            atomicAdd(&global_sums[g], s);
            atomicAdd(&global_counts[g], c);
        }
    }
}

std::vector<torch::Tensor> q9_agg_launcher(
    torch::Tensor extendedprice,
    torch::Tensor discount,
    torch::Tensor supplycost,
    torch::Tensor quantity,
    torch::Tensor nationkey,
    torch::Tensor order_year,
    int32_t n_nations,
    int32_t year_min,
    int32_t year_max
) {
    TORCH_CHECK(extendedprice.scalar_type() == torch::kFloat64, "extendedprice must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(supplycost.scalar_type() == torch::kFloat64, "supplycost must be float64");
    TORCH_CHECK(quantity.scalar_type() == torch::kFloat64, "quantity must be float64");
    TORCH_CHECK(nationkey.scalar_type() == torch::kInt32, "nationkey must be int32");
    TORCH_CHECK(order_year.scalar_type() == torch::kInt32, "order_year must be int32");

    if (!extendedprice.is_cuda()) extendedprice = extendedprice.cuda();
    if (!discount.is_cuda()) discount = discount.cuda();
    if (!supplycost.is_cuda()) supplycost = supplycost.cuda();
    if (!quantity.is_cuda()) quantity = quantity.cuda();
    if (!nationkey.is_cuda()) nationkey = nationkey.cuda();
    if (!order_year.is_cuda()) order_year = order_year.cuda();

    extendedprice = extendedprice.contiguous();
    discount = discount.contiguous();
    supplycost = supplycost.contiguous();
    quantity = quantity.contiguous();
    nationkey = nationkey.contiguous();
    order_year = order_year.contiguous();

    int64_t n_rows = extendedprice.numel();
    TORCH_CHECK(discount.numel() == n_rows, "discount length mismatch");
    TORCH_CHECK(supplycost.numel() == n_rows, "supplycost length mismatch");
    TORCH_CHECK(quantity.numel() == n_rows, "quantity length mismatch");
    TORCH_CHECK(nationkey.numel() == n_rows, "nationkey length mismatch");
    TORCH_CHECK(order_year.numel() == n_rows, "order_year length mismatch");
    TORCH_CHECK(n_nations >= 0, "n_nations must be non-negative");
    TORCH_CHECK(year_max >= year_min, "invalid year range");

    int32_t year_span = year_max - year_min + 1;
    int64_t n_groups_64 = static_cast<int64_t>(n_nations) * static_cast<int64_t>(year_span);
    TORCH_CHECK(n_groups_64 <= static_cast<int64_t>(INT32_MAX), "too many groups for q9 CUDA kernel");
    int32_t n_groups = static_cast<int32_t>(n_groups_64);

    auto sum_options = extendedprice.options().dtype(torch::kFloat64);
    auto count_options = torch::TensorOptions().dtype(torch::kInt64).device(extendedprice.device());
    torch::Tensor sums = torch::zeros({n_groups_64}, sum_options);
    torch::Tensor counts = torch::zeros({n_groups_64}, count_options);

    if (n_rows == 0 || n_groups == 0) {
        return {sums, counts};
    }

    size_t shared_bytes = static_cast<size_t>(n_groups) * (sizeof(double) + sizeof(unsigned long long));
    TORCH_CHECK(shared_bytes <= 98304, "q9 CUDA shared-memory group table is too large");

    if (shared_bytes > 49152) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(
            q9_agg_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(shared_bytes)
        ));
    }

    int blocks = static_cast<int>((n_rows + BLOCK_SIZE - 1) / BLOCK_SIZE);
    q9_agg_kernel<<<blocks, BLOCK_SIZE, shared_bytes, at::cuda::getCurrentCUDAStream()>>>(
        extendedprice.data_ptr<double>(),
        discount.data_ptr<double>(),
        supplycost.data_ptr<double>(),
        quantity.data_ptr<double>(),
        nationkey.data_ptr<int32_t>(),
        order_year.data_ptr<int32_t>(),
        n_nations,
        year_min,
        year_span,
        sums.data_ptr<double>(),
        reinterpret_cast<unsigned long long*>(counts.data_ptr<int64_t>()),
        n_rows,
        n_groups
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {sums, counts};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q9_agg_launcher", &q9_agg_launcher, "TPC-H Q9 grouped profit aggregation (CUDA)");
}
'''


def _load_cuda() -> Any:
    """
    Compile the hand-written CUDA extension from the embedded .cu source.

    The CUDA code runs the memory-bound Q9 projection and small-cardinality
    GROUP BY accumulation in one fused GPU pass, avoiding materializing the
    per-row amount column and avoiding a large cuDF groupby over joined rows.
    """
    tmpdir = tempfile.mkdtemp(prefix="q9_cuda_")
    cu_path = os.path.join(tmpdir, "_q9_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)

    return load(
        name="q9_cuda_ext_h100_v1",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


_EXT: Any = _load_cuda()


def _empty_result(df_nation: cudf.DataFrame) -> cudf.DataFrame:
    """
    Build an empty cuDF result with the exact public schema.

    This runs on the cuDF side and is used for degenerate inputs where no row
    can survive the joins/filter, matching SQL GROUP BY semantics.
    """
    nation_dtype = df_nation["n_name"].dtype if "n_name" in df_nation._data else "str"
    return cudf.DataFrame(
        {
            "nation": cudf.Series([], dtype=nation_dtype),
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
    year_max: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Run the fused CUDA hot path for Q9 profit aggregation.

    Inputs are already joined/filtered by cuDF. The CUDA kernel computes
    amount = extendedprice * (1 - discount) - supplycost * quantity and
    aggregates directly into fixed nation/year bins using per-block shared
    accumulators and one global atomic per non-empty bin per block. This is
    faster than eager PyTorch amount materialization followed by a large cuDF
    groupby because it performs one coalesced pass over numeric columns and
    writes only a tiny grouped result.
    """
    outs = _EXT.q9_agg_launcher(
        l_extendedprice,
        l_discount,
        ps_supplycost,
        l_quantity,
        s_nationkey,
        o_year,
        int(n_nations),
        int(year_min),
        int(year_max),
    )
    return outs[0], outs[1]


def run_query(tables: dict[str, cudf.DataFrame], name_pattern: str = "green") -> cudf.DataFrame:
    """
    SQL:
        SELECT
            nation,
            o_year,
            sum(amount) AS sum_profit
        FROM (
            SELECT
                n_name AS nation,
                extract(year FROM o_orderdate) AS o_year,
                l_extendedprice * (1 - l_discount) - ps_supplycost * l_quantity AS amount
            FROM
                part, supplier, lineitem, partsupp, orders, nation
            WHERE
                s_suppkey = l_suppkey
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
        TPC-H Q9 - Product Type Profit Measure. cuDF performs string filtering
        and relational joins, which are irregular and already optimized in libcudf.
        The numeric hot path after the joins runs in a hand-written CUDA kernel:
        it fuses amount projection with nation/year aggregation, uses float64
        arithmetic, uses shared-memory block accumulators, and emits only a small
        grouped table. This avoids the reference plan's full-length PyTorch amount
        temporary and large cuDF groupby over all joined rows.

    Params:
        tables: Mapping of TPC-H table names to cuDF DataFrames.
        name_pattern: Substring pattern used for p_name LIKE; '%' characters are
            stripped to match the reference behavior.
    """
    df_part = tables["part"]
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_partsupp = tables["partsupp"]
    df_orders = tables["orders"]
    df_nation = tables["nation"]

    if len(df_nation) == 0:
        return _empty_result(df_nation)

    pat = name_pattern.replace("%", "")
    parts_filtered = df_part[df_part["p_name"].str.contains(pat)][["p_partkey"]]
    if len(parts_filtered) == 0:
        return _empty_result(df_nation)

    line_cols = df_lineitem[
        [
            "l_orderkey",
            "l_partkey",
            "l_suppkey",
            "l_extendedprice",
            "l_discount",
            "l_quantity",
        ]
    ]

    li_parts = line_cols.merge(
        parts_filtered,
        left_on="l_partkey",
        right_on="p_partkey",
        how="inner",
    )
    if len(li_parts) == 0:
        return _empty_result(df_nation)

    partsupp_cols = df_partsupp[["ps_partkey", "ps_suppkey", "ps_supplycost"]]
    li_ps = li_parts.merge(
        partsupp_cols,
        left_on=["l_partkey", "l_suppkey"],
        right_on=["ps_partkey", "ps_suppkey"],
        how="inner",
    )
    if len(li_ps) == 0:
        return _empty_result(df_nation)

    supplier_cols = df_supplier[["s_suppkey", "s_nationkey"]]
    li_ps_s = li_ps.merge(
        supplier_cols,
        left_on="l_suppkey",
        right_on="s_suppkey",
        how="inner",
    )
    if len(li_ps_s) == 0:
        return _empty_result(df_nation)

    orders_small = cudf.DataFrame(
        {
            "o_orderkey": df_orders["o_orderkey"],
            "o_year": df_orders["o_orderdate"].dt.year.astype("int32"),
        }
    )
    joined = li_ps_s.merge(
        orders_small,
        left_on="l_orderkey",
        right_on="o_orderkey",
        how="inner",
    )
    if len(joined) == 0:
        return _empty_result(df_nation)

    year_min = int(joined["o_year"].min())
    year_max = int(joined["o_year"].max())
    n_nations = int(df_nation["n_nationkey"].max()) + 1
    if n_nations <= 0:
        return _empty_result(df_nation)

    l_extendedprice = torch.as_tensor(
        joined["l_extendedprice"].astype("float64").to_cupy(),
        dtype=torch.float64,
    )
    l_discount = torch.as_tensor(
        joined["l_discount"].astype("float64").to_cupy(),
        dtype=torch.float64,
    )
    ps_supplycost = torch.as_tensor(
        joined["ps_supplycost"].astype("float64").to_cupy(),
        dtype=torch.float64,
    )
    l_quantity = torch.as_tensor(
        joined["l_quantity"].astype("float64").to_cupy(),
        dtype=torch.float64,
    )
    s_nationkey = torch.as_tensor(
        joined["s_nationkey"].astype("int32").to_cupy(),
        dtype=torch.int32,
    )
    o_year = torch.as_tensor(
        joined["o_year"].astype("int32").to_cupy(),
        dtype=torch.int32,
    )

    sums, counts = _query_core(
        l_extendedprice,
        l_discount,
        ps_supplycost,
        l_quantity,
        s_nationkey,
        o_year,
        n_nations,
        year_min,
        year_max,
    )

    year_span = year_max - year_min + 1
    total_groups = n_nations * year_span
    idx = torch.arange(total_groups, device=sums.device, dtype=torch.int64)
    nation_keys = idx // year_span
    years = ((idx % year_span) + year_min).to(torch.int32)

    grouped_bins = cudf.DataFrame(
        {
            "s_nationkey": cudf.Series(nation_keys),
            "o_year": cudf.Series(years),
            "sum_profit": cudf.Series(sums),
            "cnt": cudf.Series(counts),
        }
    )
    grouped_bins = grouped_bins[grouped_bins["cnt"] > 0][
        ["s_nationkey", "o_year", "sum_profit"]
    ]
    if len(grouped_bins) == 0:
        return _empty_result(df_nation)

    nation_small = cudf.DataFrame(
        {
            "n_nationkey": df_nation["n_nationkey"].astype("int64"),
            "n_name": df_nation["n_name"],
        }
    )
    named = grouped_bins.merge(
        nation_small,
        left_on="s_nationkey",
        right_on="n_nationkey",
        how="inner",
    )
    if len(named) == 0:
        return _empty_result(df_nation)

    result = cudf.DataFrame(
        {
            "nation": named["n_name"],
            "o_year": named["o_year"].astype("int32"),
            "sum_profit": named["sum_profit"].astype("float64"),
        }
    )
    result = result.sort_values(
        ["nation", "o_year"],
        ascending=[True, False],
    ).reset_index(drop=True)

    return cudf.DataFrame(
        {
            "nation": result["nation"],
            "o_year": result["o_year"],
            "sum_profit": result["sum_profit"],
        }
    )
