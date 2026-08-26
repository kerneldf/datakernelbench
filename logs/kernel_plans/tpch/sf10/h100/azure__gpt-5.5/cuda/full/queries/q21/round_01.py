from __future__ import annotations

import os
import tempfile
from typing import Any

import cudf
import torch
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <stdint.h>

#define BLOCK_SIZE 256

__global__ void q21_count_kernel(
    const int64_t* __restrict__ l1_orderkeys,
    const int32_t* __restrict__ supp_ids,
    const int64_t* __restrict__ lo_orderkeys,
    const int32_t* __restrict__ lo_distinct_supp,
    const int32_t* __restrict__ lo_late_distinct_supp,
    int64_t n_l1,
    int64_t n_orders,
    int64_t num_suppliers,
    int64_t* __restrict__ counts
) {
    int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= n_l1) {
        return;
    }

    int64_t key = l1_orderkeys[row];

    int64_t lo = 0;
    int64_t hi = n_orders;
    while (lo < hi) {
        int64_t mid = lo + ((hi - lo) >> 1);
        int64_t mid_key = lo_orderkeys[mid];
        if (mid_key < key) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }

    if (lo < n_orders && lo_orderkeys[lo] == key) {
        int32_t distinct_supp = lo_distinct_supp[lo];
        int32_t late_distinct_supp = lo_late_distinct_supp[lo];

        if (distinct_supp >= 2 && late_distinct_supp <= 1) {
            int32_t sid = supp_ids[row];
            if (sid >= 0 && static_cast<int64_t>(sid) < num_suppliers) {
                atomicAdd(
                    reinterpret_cast<unsigned long long int*>(&counts[sid]),
                    1ULL
                );
            }
        }
    }
}

torch::Tensor q21_count_launcher(
    torch::Tensor l1_orderkeys,
    torch::Tensor supp_ids,
    torch::Tensor lo_orderkeys,
    torch::Tensor lo_distinct_supp,
    torch::Tensor lo_late_distinct_supp,
    int64_t num_suppliers
) {
    TORCH_CHECK(l1_orderkeys.is_cuda(), "l1_orderkeys must be a CUDA tensor");
    TORCH_CHECK(supp_ids.is_cuda(), "supp_ids must be a CUDA tensor");
    TORCH_CHECK(lo_orderkeys.is_cuda(), "lo_orderkeys must be a CUDA tensor");
    TORCH_CHECK(lo_distinct_supp.is_cuda(), "lo_distinct_supp must be a CUDA tensor");
    TORCH_CHECK(lo_late_distinct_supp.is_cuda(), "lo_late_distinct_supp must be a CUDA tensor");

    TORCH_CHECK(l1_orderkeys.scalar_type() == torch::kInt64, "l1_orderkeys must be int64");
    TORCH_CHECK(supp_ids.scalar_type() == torch::kInt32, "supp_ids must be int32");
    TORCH_CHECK(lo_orderkeys.scalar_type() == torch::kInt64, "lo_orderkeys must be int64");
    TORCH_CHECK(lo_distinct_supp.scalar_type() == torch::kInt32, "lo_distinct_supp must be int32");
    TORCH_CHECK(lo_late_distinct_supp.scalar_type() == torch::kInt32, "lo_late_distinct_supp must be int32");

    l1_orderkeys = l1_orderkeys.contiguous();
    supp_ids = supp_ids.contiguous();
    lo_orderkeys = lo_orderkeys.contiguous();
    lo_distinct_supp = lo_distinct_supp.contiguous();
    lo_late_distinct_supp = lo_late_distinct_supp.contiguous();

    int64_t n_l1 = l1_orderkeys.numel();
    int64_t n_orders = lo_orderkeys.numel();

    auto counts = torch::zeros(
        {num_suppliers},
        torch::TensorOptions().device(l1_orderkeys.device()).dtype(torch::kInt64)
    );

    if (n_l1 > 0 && n_orders > 0 && num_suppliers > 0) {
        int blocks = static_cast<int>((n_l1 + BLOCK_SIZE - 1) / BLOCK_SIZE);
        q21_count_kernel<<<blocks, BLOCK_SIZE>>>(
            l1_orderkeys.data_ptr<int64_t>(),
            supp_ids.data_ptr<int32_t>(),
            lo_orderkeys.data_ptr<int64_t>(),
            lo_distinct_supp.data_ptr<int32_t>(),
            lo_late_distinct_supp.data_ptr<int32_t>(),
            n_l1,
            n_orders,
            num_suppliers,
            counts.data_ptr<int64_t>()
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return counts;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q21_count_launcher", &q21_count_launcher, "TPC-H Q21 final supplier wait-count aggregation (CUDA)");
}
'''


def _load_cuda() -> Any:
    """Compile the CUDA extension from the embedded .cu source at import time."""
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


_EXT: Any = _load_cuda()


def _series_to_torch_i64(s: cudf.Series) -> torch.Tensor:
    """Convert a cuDF numeric column to an int64 CUDA tensor without leaving the GPU."""
    return torch.as_tensor(s.to_cupy(), dtype=torch.int64)


def _series_to_torch_i32(s: cudf.Series) -> torch.Tensor:
    """Convert a cuDF numeric column to an int32 CUDA tensor without leaving the GPU."""
    return torch.as_tensor(s.to_cupy(), dtype=torch.int32)


def _query_core(
    l1_orderkey: torch.Tensor,
    supp_ids: torch.Tensor,
    lo_orderkeys: torch.Tensor,
    lo_distinct_supp: torch.Tensor,
    lo_late_distinct_supp: torch.Tensor,
    num_suppliers: int,
) -> torch.Tensor:
    """
    Run the final Q21 predicate lookup and supplier count on the GPU in one CUDA kernel.

    cuDF prepares compact relational inputs: late candidate lineitems for suppliers in the
    requested nation, plus sorted per-order distinct-supplier statistics. CUDA then fuses
    binary-search lookup, EXISTS / NOT EXISTS predicates, and count aggregation into a
    single pass, avoiding PyTorch searchsorted masks, temporary tensors, and scatter_add.
    """
    return _EXT.q21_count_launcher(
        l1_orderkey,
        supp_ids,
        lo_orderkeys,
        lo_distinct_supp,
        lo_late_distinct_supp,
        int(num_suppliers),
    )


def run_query(
    tables: dict[str, cudf.DataFrame],
    nation_name: str = "SAUDI ARABIA",
    orderstatus: str = "F",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT s_name, count(*) AS numwait
        FROM supplier, lineitem l1, orders, nation
        WHERE s_suppkey = l1.l_suppkey
          AND o_orderkey = l1.l_orderkey
          AND o_orderstatus = 'F'
          AND l1.l_receiptdate > l1.l_commitdate
          AND EXISTS (
              SELECT *
              FROM lineitem l2
              WHERE l2.l_orderkey = l1.l_orderkey
                AND l2.l_suppkey <> l1.l_suppkey)
          AND NOT EXISTS (
              SELECT *
              FROM lineitem l3
              WHERE l3.l_orderkey = l1.l_orderkey
                AND l3.l_suppkey <> l1.l_suppkey
                AND l3.l_receiptdate > l3.l_commitdate)
          AND s_nationkey = n_nationkey
          AND n_name = 'SAUDI ARABIA'
        GROUP BY s_name
        ORDER BY numwait DESC, s_name
        LIMIT 100;

    Description:
        cuDF handles string filters, joins, duplicate elimination, and groupby operations
        that naturally belong to the dataframe layer. The bulk final tensor region is a
        hand-written CUDA kernel: for each compact late l1 candidate row it performs a
        sorted per-order lookup, applies the EXISTS / NOT EXISTS tests in registers, and
        increments the supplier counter directly. This replaces the reference
        torch.searchsorted + mask materialization + scatter_add sequence with one fused
        GPU pass and fewer temporaries.

    Params:
        tables (dict[str, cudf.DataFrame]): TPC-H input tables containing supplier,
            lineitem, orders, and nation.
        nation_name (str): nation filter for suppliers; defaults to "SAUDI ARABIA".
        orderstatus (str): order status filter; defaults to "F".

    Returns:
        cudf.DataFrame: columns ["s_name", "numwait"], sorted by numwait descending and
        s_name ascending, limited to 100 rows.
    """
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_nation = tables["nation"]

    nation_keys = df_nation[df_nation["n_name"] == nation_name]["n_nationkey"]
    supp_n = df_supplier[df_supplier["s_nationkey"].isin(nation_keys)][
        ["s_suppkey", "s_name"]
    ].sort_values("s_name").reset_index(drop=True)
    supp_n["supp_id"] = cudf.Series(range(len(supp_n)), dtype="int32")

    num_suppliers = int(len(supp_n))

    if num_suppliers == 0:
        return cudf.DataFrame(
            {
                "s_name": cudf.Series([], dtype=df_supplier["s_name"].dtype),
                "numwait": cudf.Series([], dtype="int64"),
            }
        )

    orders_f = df_orders[df_orders["o_orderstatus"] == orderstatus][["o_orderkey"]]

    if len(orders_f) == 0:
        return cudf.DataFrame(
            {
                "s_name": cudf.Series([], dtype=df_supplier["s_name"].dtype),
                "numwait": cudf.Series([], dtype="int64"),
            }
        )

    li_order_supp_f = df_lineitem[["l_orderkey", "l_suppkey"]].merge(
        orders_f,
        left_on="l_orderkey",
        right_on="o_orderkey",
    )

    distinct_supp = (
        li_order_supp_f[["l_orderkey", "l_suppkey"]]
        .drop_duplicates()
        .groupby("l_orderkey")
        .size()
        .reset_index()
    )
    distinct_supp.columns = ["l_orderkey", "distinct_supp"]

    late_mask = df_lineitem["l_receiptdate"] > df_lineitem["l_commitdate"]
    late_f = df_lineitem[late_mask][["l_orderkey", "l_suppkey"]].merge(
        orders_f,
        left_on="l_orderkey",
        right_on="o_orderkey",
    )

    late_distinct = (
        late_f[["l_orderkey", "l_suppkey"]]
        .drop_duplicates()
        .groupby("l_orderkey")
        .size()
        .reset_index()
    )
    late_distinct.columns = ["l_orderkey", "late_distinct_supp"]

    agg = distinct_supp.merge(late_distinct, on="l_orderkey", how="left")
    agg["late_distinct_supp"] = agg["late_distinct_supp"].fillna(0).astype("int32")
    agg["distinct_supp"] = agg["distinct_supp"].astype("int32")
    agg = agg.sort_values("l_orderkey").reset_index(drop=True)

    l1 = late_f[["l_orderkey", "l_suppkey"]].merge(
        supp_n[["s_suppkey", "supp_id"]],
        left_on="l_suppkey",
        right_on="s_suppkey",
    )

    l1_orderkey_t = _series_to_torch_i64(l1["l_orderkey"])
    supp_ids_t = _series_to_torch_i32(l1["supp_id"])

    lo_orderkeys_t = _series_to_torch_i64(agg["l_orderkey"])
    lo_distinct_supp_t = _series_to_torch_i32(agg["distinct_supp"])
    lo_late_distinct_supp_t = _series_to_torch_i32(agg["late_distinct_supp"])

    counts_t = _query_core(
        l1_orderkey_t,
        supp_ids_t,
        lo_orderkeys_t,
        lo_distinct_supp_t,
        lo_late_distinct_supp_t,
        num_suppliers,
    )

    result = cudf.DataFrame()
    result["s_name"] = supp_n["s_name"].reset_index(drop=True)
    result["numwait"] = cudf.Series(counts_t)
    result = result[result["numwait"] > 0]
    result = result.sort_values(
        ["numwait", "s_name"],
        ascending=[False, True],
    ).head(100).reset_index(drop=True)
    return result
