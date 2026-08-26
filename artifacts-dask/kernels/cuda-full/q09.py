import os
import tempfile
from typing import Any

import cudf
import dask_cudf
import torch
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <vector>

#define BLOCK_SIZE 1024
#define N_NATIONS 25

__device__ __forceinline__ int32_t epoch_day_to_year_device(int32_t epoch_day) {
    long long z = (long long)epoch_day + 719468LL;
    long long era = z / 146097LL;
    long long doe = z - era * 146097LL;
    long long yoe = (doe - doe / 1460LL + doe / 36524LL - doe / 146096LL) / 365LL;
    long long y = yoe + era * 400LL;
    long long doy = doe - (365LL * yoe + yoe / 4LL - yoe / 100LL);
    long long mp = (5LL * doy + 2LL) / 153LL;
    long long month = mp + 3LL - 12LL * (mp / 10LL);
    long long year = y + ((month <= 2LL) ? 1LL : 0LL);
    return (int32_t)year;
}

__global__ void q9_fixed_group_kernel(
    const int32_t* __restrict__ order_day,
    const double* __restrict__ extendedprice,
    const double* __restrict__ discount,
    const double* __restrict__ supplycost,
    const double* __restrict__ quantity,
    const int64_t* __restrict__ nationkey,
    double* __restrict__ global_sums,
    int64_t* __restrict__ global_counts,
    int64_t n_elements,
    int32_t year_base,
    int32_t num_years
) {
    extern __shared__ unsigned char smem[];
    int32_t n_groups = N_NATIONS * num_years;
    double* sums = reinterpret_cast<double*>(smem);
    unsigned long long* counts = reinterpret_cast<unsigned long long*>(sums + n_groups);

    for (int32_t g = threadIdx.x; g < n_groups; g += blockDim.x) {
        sums[g] = 0.0;
        counts[g] = 0ULL;
    }
    __syncthreads();

    int64_t idx = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    if (idx < n_elements) {
        int64_t nk64 = nationkey[idx];
        int32_t yr = epoch_day_to_year_device(order_day[idx]);
        int32_t yoff = yr - year_base;

        if ((nk64 >= 0LL) && (nk64 < (int64_t)N_NATIONS) && (yoff >= 0) && (yoff < num_years)) {
            int32_t g = ((int32_t)nk64) * num_years + yoff;
            double amount = extendedprice[idx] * (1.0 - discount[idx]) - supplycost[idx] * quantity[idx];
            atomicAdd(&sums[g], amount);
            atomicAdd(&counts[g], 1ULL);
        }
    }
    __syncthreads();

    for (int32_t g = threadIdx.x; g < n_groups; g += blockDim.x) {
        unsigned long long c = counts[g];
        if (c != 0ULL) {
            atomicAdd(&global_sums[g], sums[g]);
            atomicAdd(reinterpret_cast<unsigned long long*>(&global_counts[g]), c);
        }
    }
}

std::vector<torch::Tensor> q9_agg_launcher(
    torch::Tensor order_day,
    torch::Tensor extendedprice,
    torch::Tensor discount,
    torch::Tensor supplycost,
    torch::Tensor quantity,
    torch::Tensor nationkey,
    int32_t year_base,
    int32_t num_years
) {
    TORCH_CHECK(order_day.is_cuda(), "order_day must be CUDA");
    TORCH_CHECK(extendedprice.is_cuda(), "extendedprice must be CUDA");
    TORCH_CHECK(discount.is_cuda(), "discount must be CUDA");
    TORCH_CHECK(supplycost.is_cuda(), "supplycost must be CUDA");
    TORCH_CHECK(quantity.is_cuda(), "quantity must be CUDA");
    TORCH_CHECK(nationkey.is_cuda(), "nationkey must be CUDA");

    TORCH_CHECK(order_day.scalar_type() == torch::kInt32, "order_day must be int32");
    TORCH_CHECK(extendedprice.scalar_type() == torch::kFloat64, "extendedprice must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(supplycost.scalar_type() == torch::kFloat64, "supplycost must be float64");
    TORCH_CHECK(quantity.scalar_type() == torch::kFloat64, "quantity must be float64");
    TORCH_CHECK(nationkey.scalar_type() == torch::kInt64, "nationkey must be int64");

    order_day = order_day.contiguous();
    extendedprice = extendedprice.contiguous();
    discount = discount.contiguous();
    supplycost = supplycost.contiguous();
    quantity = quantity.contiguous();
    nationkey = nationkey.contiguous();

    int64_t n = order_day.numel();
    TORCH_CHECK(extendedprice.numel() == n, "extendedprice length mismatch");
    TORCH_CHECK(discount.numel() == n, "discount length mismatch");
    TORCH_CHECK(supplycost.numel() == n, "supplycost length mismatch");
    TORCH_CHECK(quantity.numel() == n, "quantity length mismatch");
    TORCH_CHECK(nationkey.numel() == n, "nationkey length mismatch");
    TORCH_CHECK(num_years > 0 && num_years <= 128, "unsupported num_years");

    int64_t n_groups64 = (int64_t)N_NATIONS * (int64_t)num_years;
    auto sums = torch::zeros({n_groups64}, extendedprice.options());
    auto counts = torch::zeros({n_groups64}, nationkey.options());

    if (n > 0) {
        int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
        size_t shmem = (size_t)n_groups64 * (sizeof(double) + sizeof(unsigned long long));
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();

        q9_fixed_group_kernel<<<blocks, BLOCK_SIZE, shmem, stream>>>(
            order_day.data_ptr<int32_t>(),
            extendedprice.data_ptr<double>(),
            discount.data_ptr<double>(),
            supplycost.data_ptr<double>(),
            quantity.data_ptr<double>(),
            nationkey.data_ptr<int64_t>(),
            sums.data_ptr<double>(),
            counts.data_ptr<int64_t>(),
            n,
            year_base,
            num_years
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return {sums, counts};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q9_agg_launcher", &q9_agg_launcher, "TPC-H Q9 fixed nation/year profit aggregation (CUDA)");
}
'''


_EXT: Any = None
_YEAR_BASE: int = 1990
_NUM_YEARS: int = 16


def _load_cuda() -> Any:
    """Compile the CUDA extension from an in-module .cu string on the local worker."""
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


def _get_ext() -> Any:
    """Lazily load the CUDA extension; this global stores compiled code only, never query data."""
    global _EXT
    if _EXT is None:
        _EXT = _load_cuda()
    return _EXT


def _empty_partial() -> cudf.DataFrame:
    """Return an empty partition-local aggregate with the dtypes expected by dask-cuDF."""
    return cudf.DataFrame(
        {
            "nationkey": cudf.Series([], dtype="int64"),
            "o_year": cudf.Series([], dtype="int32"),
            "sum_profit": cudf.Series([], dtype="float64"),
            "row_count": cudf.Series([], dtype="int64"),
        }
    )


def _query_core_agg(
    order_day: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    ps_supplycost: torch.Tensor,
    l_quantity: torch.Tensor,
    s_nationkey: torch.Tensor,
    year_base: int,
    num_years: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    GPU tensor core for partition-local Q9 aggregation.

    Runs inside a dask worker after cuDF columns have been converted to Torch CUDA tensors.
    A hand-written CUDA kernel scans the joined partition once, computes Gregorian order
    year and profit amount in registers, and accumulates directly into fixed
    nation/year buckets. This removes the reference plan's large temporary amount column
    and per-partition cuDF string groupby from the hot path.
    """
    sums, counts = _get_ext().q9_agg_launcher(
        order_day,
        l_extendedprice,
        l_discount,
        ps_supplycost,
        l_quantity,
        s_nationkey,
        int(year_base),
        int(num_years),
    )
    return sums, counts


def _process_partition_agg(
    df_part: cudf.DataFrame,
    year_base: int = _YEAR_BASE,
    num_years: int = _NUM_YEARS,
) -> cudf.DataFrame:
    """
    Partition cuDF wrapper.

    Runs as dask-cuDF ``map_partitions`` on each joined partition. It normalizes
    ``o_orderdate`` to int32 epoch days, converts numeric columns to Torch CUDA tensors,
    launches the fused CUDA fixed-group aggregation, and returns only non-empty
    nation/year partial groups as a small cuDF DataFrame for the final dask reduction.
    """
    if df_part.shape[0] == 0:
        return _empty_partial()

    df_work = df_part.reset_index(drop=True)
    order_day = (df_work["o_orderdate"].astype("int64") // 86400).astype("int32")

    sums_t, counts_t = _query_core_agg(
        torch.as_tensor(order_day.to_cupy(), dtype=torch.int32),
        torch.as_tensor(df_work["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_work["l_discount"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_work["ps_supplycost"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_work["l_quantity"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_work["s_nationkey"].to_cupy(), dtype=torch.int64),
        int(year_base),
        int(num_years),
    )

    nz = torch.nonzero(counts_t > 0, as_tuple=False).flatten()
    if int(nz.numel()) == 0:
        return _empty_partial()

    nationkey_t = (nz // int(num_years)).to(torch.int64)
    o_year_t = (int(year_base) + (nz % int(num_years))).to(torch.int32)
    sum_profit_t = sums_t.index_select(0, nz).to(torch.float64)
    row_count_t = counts_t.index_select(0, nz).to(torch.int64)

    return cudf.DataFrame(
        {
            "nationkey": cudf.Series(nationkey_t),
            "o_year": cudf.Series(o_year_t),
            "sum_profit": cudf.Series(sum_profit_t),
            "row_count": cudf.Series(row_count_t),
        }
    )


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    part_name_substr: str = "green",
) -> cudf.DataFrame:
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
                part,
                supplier,
                lineitem,
                partsupp,
                orders,
                nation
            WHERE
                s_suppkey = l_suppkey
                AND ps_suppkey = l_suppkey
                AND ps_partkey = l_partkey
                AND p_partkey = l_partkey
                AND o_orderkey = l_orderkey
                AND s_nationkey = n_nationkey
                AND p_name LIKE '%green%') AS profit
        GROUP BY
            nation,
            o_year
        ORDER BY
            nation,
            o_year DESC;

    Description:
        dask-cuDF performs the lazy string filter, column pruning, and relational joins,
        but the large join avoids carrying the nation string column; it carries numeric
        ``s_nationkey`` instead and joins the tiny nation table only after aggregation.
        Each joined partition is sent through ``map_partitions`` where cuDF columns are
        converted to Torch CUDA tensors and a hand-written CUDA kernel does a single
        fused scan: extract order year, compute profit amount, and aggregate into fixed
        25-nation by year buckets. dask-cuDF then reduces the small partial aggregates,
        joins nation names, materializes, and sorts. This is faster than the reference
        hot path because it avoids per-row Torch temporaries and replaces a large
        partition-local cuDF string groupby with one fused numeric CUDA aggregation.

    Params:
        part_name_substr (str): substring literal from p_name LIKE '%green%'.
    """
    df_part = tables["part"]
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_partsupp = tables["partsupp"]
    df_orders = tables["orders"]
    df_nation = tables["nation"]

    df_part_filtered = df_part[
        df_part["p_name"].str.contains(part_name_substr, regex=False)
    ][["p_partkey"]]

    df_partsupp_pruned = df_partsupp[
        ["ps_partkey", "ps_suppkey", "ps_supplycost"]
    ]

    df_ps_green = df_partsupp_pruned.merge(
        df_part_filtered,
        left_on="ps_partkey",
        right_on="p_partkey",
        how="inner",
    )[["ps_partkey", "ps_suppkey", "ps_supplycost"]]

    df_lineitem_pruned = df_lineitem[
        [
            "l_orderkey",
            "l_partkey",
            "l_suppkey",
            "l_extendedprice",
            "l_discount",
            "l_quantity",
        ]
    ]

    joined = df_lineitem_pruned.merge(
        df_ps_green,
        left_on=["l_partkey", "l_suppkey"],
        right_on=["ps_partkey", "ps_suppkey"],
        how="inner",
    )[
        [
            "l_orderkey",
            "l_suppkey",
            "l_extendedprice",
            "l_discount",
            "l_quantity",
            "ps_supplycost",
        ]
    ]

    df_orders_pruned = df_orders[["o_orderkey", "o_orderdate"]]
    joined = joined.merge(
        df_orders_pruned,
        left_on="l_orderkey",
        right_on="o_orderkey",
        how="inner",
    )[
        [
            "l_suppkey",
            "l_extendedprice",
            "l_discount",
            "l_quantity",
            "ps_supplycost",
            "o_orderdate",
        ]
    ]

    df_supplier_pruned = df_supplier[["s_suppkey", "s_nationkey"]]
    joined = joined.merge(
        df_supplier_pruned,
        left_on="l_suppkey",
        right_on="s_suppkey",
        how="inner",
    )[
        [
            "s_nationkey",
            "o_orderdate",
            "l_extendedprice",
            "l_discount",
            "ps_supplycost",
            "l_quantity",
        ]
    ]

    meta = cudf.DataFrame(
        {
            "nationkey": cudf.Series([], dtype="int64"),
            "o_year": cudf.Series([], dtype="int32"),
            "sum_profit": cudf.Series([], dtype="float64"),
            "row_count": cudf.Series([], dtype="int64"),
        }
    )

    partials = joined.map_partitions(
        _process_partition_agg,
        _YEAR_BASE,
        _NUM_YEARS,
        meta=meta,
    )

    final_ddf = (
        partials.groupby(["nationkey", "o_year"])
        .agg({"sum_profit": "sum", "row_count": "sum"})
        .reset_index()
    )

    out_keys = final_ddf.compute()
    if out_keys.shape[0] == 0:
        return cudf.DataFrame(
            {
                "nation": cudf.Series([], dtype="object"),
                "o_year": cudf.Series([], dtype="int32"),
                "sum_profit": cudf.Series([], dtype="float64"),
            }
        )

    out_keys = out_keys[out_keys["row_count"] > 0][
        ["nationkey", "o_year", "sum_profit"]
    ]

    nation_map = df_nation[["n_nationkey", "n_name"]].compute().rename(
        columns={"n_nationkey": "nationkey", "n_name": "nation"}
    )

    out = out_keys.merge(nation_map, on="nationkey", how="left")
    out = out[["nation", "o_year", "sum_profit"]]
    out = out.sort_values(
        ["nation", "o_year"],
        ascending=[True, False],
    ).reset_index(drop=True)

    return out
