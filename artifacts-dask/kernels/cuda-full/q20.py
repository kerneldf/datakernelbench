import os
import tempfile
from typing import Any

import cupy as cp
import cudf
import dask_cudf
import pandas as pd
import torch
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cstdint>

#define BLOCK_SIZE 256

__global__ void avail_mask_kernel(
    const int64_t* __restrict__ availqty_ptr,
    const double* __restrict__ qty_sum_ptr,
    double quantity_factor,
    bool* __restrict__ out_ptr,
    int64_t n_elements
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_elements) {
        double threshold = quantity_factor * qty_sum_ptr[idx];
        out_ptr[idx] = static_cast<double>(availqty_ptr[idx]) > threshold;
    }
}

torch::Tensor avail_mask_launcher(
    torch::Tensor ps_availqty,
    torch::Tensor qty_sum,
    double quantity_factor
) {
    TORCH_CHECK(ps_availqty.scalar_type() == torch::kInt64, "ps_availqty must be int64");
    TORCH_CHECK(qty_sum.scalar_type() == torch::kFloat64, "qty_sum must be float64");

    if (!ps_availqty.is_cuda()) ps_availqty = ps_availqty.cuda();
    if (!qty_sum.is_cuda()) qty_sum = qty_sum.cuda();

    ps_availqty = ps_availqty.contiguous();
    qty_sum = qty_sum.contiguous();

    TORCH_CHECK(ps_availqty.numel() == qty_sum.numel(), "input lengths must match");

    int64_t n = ps_availqty.numel();
    auto out = torch::empty({n}, ps_availqty.options().dtype(torch::kBool));

    if (n > 0) {
        int blocks = static_cast<int>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
        avail_mask_kernel<<<blocks, BLOCK_SIZE>>>(
            ps_availqty.data_ptr<int64_t>(),
            qty_sum.data_ptr<double>(),
            quantity_factor,
            out.data_ptr<bool>(),
            n
        );
        cudaError_t err = cudaGetLastError();
        TORCH_CHECK(err == cudaSuccess, "avail_mask_kernel launch failed: ", cudaGetErrorString(err));
        err = cudaDeviceSynchronize();
        TORCH_CHECK(err == cudaSuccess, "avail_mask_kernel execution failed: ", cudaGetErrorString(err));
    }

    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("avail_mask_launcher", &avail_mask_launcher, "TPC-H Q20 availability predicate mask (CUDA)");
}
'''


_EXT: Any = None


def _load_cuda() -> Any:
    """Compile the CUDA extension from the embedded .cu source on the local worker."""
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


def _get_ext() -> Any:
    """Lazily load the CUDA extension; module-level state stores only compiled code."""
    global _EXT
    if _EXT is None:
        _EXT = _load_cuda()
    return _EXT


def _tensor_to_cudf_series(t: torch.Tensor) -> cudf.Series:
    """Convert a GPU torch tensor to a cudf Series through DLPack without host copies."""
    arr = cp.from_dlpack(torch.utils.dlpack.to_dlpack(t.detach().contiguous()))
    return cudf.Series(arr)


def _query_core_avail_mask(
    ps_availqty: torch.Tensor,
    qty_sum: torch.Tensor,
    quantity_factor: float,
) -> torch.Tensor:
    """
    GPU tensor core for the Q20 partsupp availability predicate.

    Runs in the hand-written CUDA extension. It fuses the decimal comparison
    `ps_availqty > quantity_factor * qty_sum` into one coalesced pass and returns
    a boolean GPU mask, avoiding temporary Torch expressions inside each dask
    partition.
    """
    return _get_ext().avail_mask_launcher(ps_availqty, qty_sum, float(quantity_factor))


def _process_partition_avail_filter(
    df_part: cudf.DataFrame,
    quantity_factor: float,
) -> cudf.DataFrame:
    """
    Partition-level cudf -> tensor -> CUDA wrapper.

    Dask-cuDF calls this on each grouped candidate partition. The partition stays
    on GPU; cudf columns are viewed as torch tensors, a CUDA kernel computes the
    availability predicate mask, and cudf applies that mask before the global
    dask `drop_duplicates`.
    """
    if len(df_part) == 0:
        return cudf.DataFrame({"s_suppkey": cudf.Series([], dtype="int64")})

    mask_t = _query_core_avail_mask(
        torch.as_tensor(df_part["ps_availqty"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_part["qty_sum"].to_cupy(), dtype=torch.float64),
        quantity_factor,
    )
    mask_s = _tensor_to_cudf_series(mask_t)

    out = df_part.loc[mask_s, ["ps_suppkey"]].rename(columns={"ps_suppkey": "s_suppkey"})
    return out


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    part_name_prefix: str = "forest",
    start_date: str = "1994-01-01",
    end_date: str = "1995-01-01",
    quantity_factor: float = 0.5,
    nation_name: str = "CANADA",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            s_name,
            s_address
        FROM
            supplier,
            nation
        WHERE
            s_suppkey IN (
                SELECT
                    ps_suppkey
                FROM
                    partsupp
                WHERE
                    ps_partkey IN (
                        SELECT
                            p_partkey
                        FROM
                            part
                        WHERE
                            p_name LIKE 'forest%')
                    AND ps_availqty > (
                        SELECT
                            0.5 * sum(l_quantity)
                        FROM
                            lineitem
                        WHERE
                            l_partkey = ps_partkey
                            AND l_suppkey = ps_suppkey
                            AND l_shipdate >= CAST('1994-01-01' AS date)
                            AND l_shipdate < CAST('1995-01-01' AS date)))
            AND s_nationkey = n_nationkey
            AND n_name = 'CANADA'
        ORDER BY
            s_name;

    Description:
        Full-level rewrite of TPC-H Q20. Dask-cuDF performs the relational work:
        prefix filtering on part names, nation/supplier filtering, semi-join
        pushdown to keep only Canadian forest partsupp candidates, date filtering
        on lineitem using int32 epoch-day bounds, joins, and the large variable
        group-by SUM(l_quantity). This changes the expensive reference order from
        "aggregate all dated lineitems, then join" to "join only relevant
        Canadian forest partsupp pairs, then aggregate", reducing rows entering
        the large group-by while preserving SQL semantics because non-Canadian
        suppliers cannot appear in the final result.

        The partition GPU tensor stage is the availability predicate after the
        grouped sums are available. Each grouped partition is converted from cudf
        columns to torch CUDA tensors, and a hand-written CUDA kernel computes
        `ps_availqty > quantity_factor * qty_sum` in one coalesced pass. The
        resulting cudf mask is used before a dask-wide duplicate removal and the
        final supplier join/sort.

    Params:
        part_name_prefix (str): Prefix for p_name LIKE '<prefix>%'.
        start_date (str): Inclusive lower l_shipdate bound.
        end_date (str): Exclusive upper l_shipdate bound.
        quantity_factor (float): Multiplier applied to SUM(l_quantity).
        nation_name (str): Nation name filter.
    """
    start_day = int(pd.to_datetime(start_date).timestamp() // 86400)
    end_day = int(pd.to_datetime(end_date).timestamp() // 86400)

    df_nation = tables["nation"][["n_nationkey", "n_name"]]
    nation_filtered = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]

    df_supplier = tables["supplier"][["s_suppkey", "s_name", "s_address", "s_nationkey"]]
    canada_suppliers = df_supplier.merge(
        nation_filtered,
        left_on="s_nationkey",
        right_on="n_nationkey",
        how="inner",
    )[["s_suppkey", "s_name", "s_address"]]

    canada_supplier_keys = canada_suppliers[["s_suppkey"]]

    df_part = tables["part"][["p_partkey", "p_name"]]
    forest_parts = df_part[df_part["p_name"].str.startswith(part_name_prefix)][["p_partkey"]]

    df_partsupp = tables["partsupp"][["ps_partkey", "ps_suppkey", "ps_availqty"]]

    candidate_partsupp = df_partsupp.merge(
        forest_parts,
        left_on="ps_partkey",
        right_on="p_partkey",
        how="inner",
    )[["ps_partkey", "ps_suppkey", "ps_availqty"]]

    candidate_partsupp = candidate_partsupp.merge(
        canada_supplier_keys,
        left_on="ps_suppkey",
        right_on="s_suppkey",
        how="inner",
    )[["ps_partkey", "ps_suppkey", "ps_availqty"]]

    df_lineitem = tables["lineitem"][["l_partkey", "l_suppkey", "l_shipdate", "l_quantity"]]
    ship_day = (df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")
    lineitem_in_window = df_lineitem[
        (ship_day >= start_day) & (ship_day < end_day)
    ][["l_partkey", "l_suppkey", "l_quantity"]]

    joined = candidate_partsupp.merge(
        lineitem_in_window,
        left_on=["ps_partkey", "ps_suppkey"],
        right_on=["l_partkey", "l_suppkey"],
        how="inner",
    )[["ps_partkey", "ps_suppkey", "ps_availqty", "l_quantity"]]

    qty_by_candidate = (
        joined.groupby(["ps_partkey", "ps_suppkey", "ps_availqty"])["l_quantity"]
        .sum()
        .reset_index()
        .rename(columns={"l_quantity": "qty_sum"})
    )[["ps_suppkey", "ps_availqty", "qty_sum"]]

    meta_suppkeys = cudf.DataFrame({"s_suppkey": cudf.Series([], dtype="int64")})

    qualifying_suppkeys = (
        qty_by_candidate.map_partitions(
            _process_partition_avail_filter,
            quantity_factor,
            meta=meta_suppkeys,
        )
        .drop_duplicates()
    )

    result = canada_suppliers.merge(
        qualifying_suppkeys,
        on="s_suppkey",
        how="inner",
    )[["s_name", "s_address"]]

    out = result.sort_values("s_name").compute()
    return out.reset_index(drop=True)
