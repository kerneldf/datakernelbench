import os
import tempfile
from typing import Any

import cupy as cp
import cudf
import dask_cudf
import torch
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cstdint>

#define BLOCK_SIZE 256

__global__ void q21_late_mask_kernel(
    const int64_t* __restrict__ receipt_sec,
    const int64_t* __restrict__ commit_sec,
    uint8_t* __restrict__ out_mask,
    int64_t n
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        out_mask[idx] = static_cast<uint8_t>(receipt_sec[idx] > commit_sec[idx]);
    }
}

torch::Tensor q21_late_mask_launcher(
    torch::Tensor receipt_sec,
    torch::Tensor commit_sec
) {
    TORCH_CHECK(receipt_sec.is_cuda(), "receipt_sec must be a CUDA tensor");
    TORCH_CHECK(commit_sec.is_cuda(), "commit_sec must be a CUDA tensor");
    TORCH_CHECK(receipt_sec.scalar_type() == torch::kInt64, "receipt_sec must be int64 seconds");
    TORCH_CHECK(commit_sec.scalar_type() == torch::kInt64, "commit_sec must be int64 seconds");
    TORCH_CHECK(receipt_sec.numel() == commit_sec.numel(), "date columns must have the same length");

    receipt_sec = receipt_sec.contiguous();
    commit_sec = commit_sec.contiguous();

    const int64_t n = receipt_sec.numel();
    auto out = torch::empty({n}, receipt_sec.options().dtype(torch::kUInt8));

    if (n == 0) {
        return out;
    }

    const int blocks = static_cast<int>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    auto stream = at::cuda::getCurrentCUDAStream();

    q21_late_mask_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
        receipt_sec.data_ptr<int64_t>(),
        commit_sec.data_ptr<int64_t>(),
        out.data_ptr<uint8_t>(),
        n
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q21_late_mask_launcher", &q21_late_mask_launcher, "TPC-H Q21 late-line mask (CUDA)");
}
'''


_EXT: Any = None


def _load_cuda() -> Any:
    """Compile the small CUDA extension from the embedded source on the local worker."""
    tmpdir = tempfile.mkdtemp(prefix="q21_cuda_")
    cu_path = os.path.join(tmpdir, "_q21_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)

    return load(
        name="q21_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


def _get_ext() -> Any:
    """Lazy-load the CUDA extension; module state stores only compiled code, never query data."""
    global _EXT
    if _EXT is None:
        _EXT = _load_cuda()
    return _EXT


def _empty_late_rows() -> cudf.DataFrame:
    """Return an empty partition-local late-row projection with the exact expected dtypes."""
    return cudf.DataFrame(
        {
            "l_orderkey": cudf.Series(dtype="int64"),
            "l_suppkey": cudf.Series(dtype="int64"),
        }
    )


def _query_core_late_mask(
    l_receipt_sec: torch.Tensor,
    l_commit_sec: torch.Tensor,
) -> torch.Tensor:
    """
    GPU tensor core for the partition stage.

    Runs a hand-written CUDA kernel over contiguous int64 datetime-second tensors and emits a
    uint8 mask for l_receiptdate > l_commitdate. This replaces a Torch boolean expression and
    avoids building several temporary Torch tensors; the subsequent variable-size groupby remains
    in cuDF where large hash aggregation is efficient and bounded.
    """
    return _get_ext().q21_late_mask_launcher(l_receipt_sec, l_commit_sec)


def _process_partition_late_rows(df_part: cudf.DataFrame) -> cudf.DataFrame:
    """
    Partition cuDF -> GPU tensor -> partition cuDF stage.

    Dask calls this once per lineitem partition. cuDF exposes datetime columns as int64 seconds,
    the CUDA kernel creates the late-line mask in one coalesced pass, and cuDF applies the mask to
    project only (l_orderkey, l_suppkey) for late rows. Large/variable grouping is intentionally
    left to cuDF groupby after this filter.
    """
    n = int(df_part.shape[0])
    if n == 0:
        return _empty_late_rows()

    receipt_sec = torch.as_tensor(
        df_part["l_receiptdate"].astype("int64").to_cupy(),
        dtype=torch.int64,
    )
    commit_sec = torch.as_tensor(
        df_part["l_commitdate"].astype("int64").to_cupy(),
        dtype=torch.int64,
    )

    mask_t = _query_core_late_mask(receipt_sec, commit_sec)
    mask_cp = cp.from_dlpack(mask_t.contiguous()).astype(cp.bool_, copy=False)
    mask_s = cudf.Series(mask_cp)
    mask_s.index = df_part.index

    late_orderkey = df_part["l_orderkey"][mask_s].reset_index(drop=True)
    late_suppkey = df_part["l_suppkey"][mask_s].reset_index(drop=True)

    return cudf.DataFrame(
        {
            "l_orderkey": late_orderkey,
            "l_suppkey": late_suppkey,
        }
    )


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    orderstatus: str = "F",
    nation_name: str = "SAUDI ARABIA",
    limit: int = 100,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            s_name,
            count(*) AS numwait
        FROM
            supplier,
            lineitem l1,
            orders,
            nation
        WHERE
            s_suppkey = l1.l_suppkey
            AND o_orderkey = l1.l_orderkey
            AND o_orderstatus = 'F'
            AND l1.l_receiptdate > l1.l_commitdate
            AND EXISTS (
                SELECT *
                FROM lineitem l2
                WHERE
                    l2.l_orderkey = l1.l_orderkey
                    AND l2.l_suppkey <> l1.l_suppkey)
            AND NOT EXISTS (
                SELECT *
                FROM lineitem l3
                WHERE
                    l3.l_orderkey = l1.l_orderkey
                    AND l3.l_suppkey <> l1.l_suppkey
                    AND l3.l_receiptdate > l3.l_commitdate)
            AND s_nationkey = n_nationkey
            AND n_name = 'SAUDI ARABIA'
        GROUP BY
            s_name
        ORDER BY
            numwait DESC,
            s_name
        LIMIT 100;

    Description:
        Implements TPC-H Q21 supplier wait counting with a hybrid CUDA/cuDF plan. Dask-cuDF keeps
        orchestration lazy, performs the large variable-key groupbys and joins, and materializes
        only the final result. Per lineitem partition, a hand-written CUDA kernel scans receipt and
        commit datetime columns once to build the late-line mask; cuDF then filters/project late
        (order, supplier) rows. Supplier min/max by order is computed with a single cuDF groupby
        over duplicated supplier columns, avoiding the reference's Torch unique/scatter temporary
        pipeline. This is faster for the memory-bound scan/filter stage and uses cuDF for unbounded
        hash aggregation rather than unsafe custom atomics.

    Params:
        orderstatus (str): order status literal, default 'F'.
        nation_name (str): nation name literal, default 'SAUDI ARABIA'.
        limit (int): final row limit, default 100.
    """
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]

    lineitem_keys = df_lineitem[["l_orderkey", "l_suppkey"]]
    supp_range_input = lineitem_keys.assign(
        min_suppkey=lineitem_keys["l_suppkey"],
        max_suppkey=lineitem_keys["l_suppkey"],
    )[["l_orderkey", "min_suppkey", "max_suppkey"]]

    supp_range_global = (
        supp_range_input.groupby("l_orderkey")
        .agg({"min_suppkey": "min", "max_suppkey": "max"})
        .reset_index()
    )

    multi_supplier_orders = supp_range_global[
        supp_range_global["min_suppkey"] != supp_range_global["max_suppkey"]
    ][["l_orderkey"]]

    meta_late_rows = cudf.DataFrame(
        {
            "l_orderkey": cudf.Series(dtype="int64"),
            "l_suppkey": cudf.Series(dtype="int64"),
        }
    )

    late_rows = df_lineitem[
        ["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]
    ].map_partitions(
        _process_partition_late_rows,
        meta=meta_late_rows,
    )

    late_rows = late_rows.assign(late_count=1)

    late_by_order_supplier = (
        late_rows.groupby(["l_orderkey", "l_suppkey"])["late_count"]
        .sum()
        .reset_index()
    )

    late_by_order_supplier = late_by_order_supplier.assign(supp_count=1)

    late_by_order = (
        late_by_order_supplier.groupby("l_orderkey")
        .agg(
            {
                "l_suppkey": "min",
                "late_count": "sum",
                "supp_count": "sum",
            }
        )
        .reset_index()
    )

    unique_late_supplier_orders = late_by_order[late_by_order["supp_count"] == 1][
        ["l_orderkey", "l_suppkey", "late_count"]
    ]

    final_orders = df_orders[df_orders["o_orderstatus"] == orderstatus][
        ["o_orderkey"]
    ].rename(columns={"o_orderkey": "l_orderkey"})

    saudi_nations = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]

    saudi_suppliers = (
        df_supplier[["s_suppkey", "s_name", "s_nationkey"]]
        .merge(
            saudi_nations,
            left_on="s_nationkey",
            right_on="n_nationkey",
        )[["s_suppkey", "s_name"]]
        .rename(columns={"s_suppkey": "l_suppkey"})
    )

    eligible = (
        unique_late_supplier_orders.merge(multi_supplier_orders, on="l_orderkey")
        .merge(final_orders, on="l_orderkey")
        .merge(saudi_suppliers, on="l_suppkey")
    )

    grouped = (
        eligible.groupby("s_name")["late_count"]
        .sum()
        .reset_index()
        .rename(columns={"late_count": "numwait"})
    )

    result = grouped.compute()

    if result.shape[0] == 0:
        return cudf.DataFrame(
            {
                "s_name": cudf.Series(dtype="object"),
                "numwait": cudf.Series(dtype="int64"),
            }
        )

    result = result.sort_values(
        ["numwait", "s_name"],
        ascending=[False, True],
    ).head(limit)

    return result.reset_index(drop=True)
