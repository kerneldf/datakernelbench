import os
import tempfile
from typing import Any

import cupy as cp
import cudf
import torch
from torch.utils import dlpack as torch_dlpack
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cstdint>

#define BLOCK_SIZE 256

__global__ void q21_count_kernel(
    const int64_t* __restrict__ l1_orderkey,
    const int32_t* __restrict__ supp_ids,
    const int64_t* __restrict__ lo_orderkeys,
    const int32_t* __restrict__ lo_distinct_supp,
    const int32_t* __restrict__ lo_late_distinct_supp,
    int64_t n_l1,
    int64_t n_orders,
    int64_t num_suppliers,
    int64_t* __restrict__ counts
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_l1) {
        return;
    }

    int32_t sid = supp_ids[idx];
    if (sid < 0 || static_cast<int64_t>(sid) >= num_suppliers) {
        return;
    }

    int64_t ok = l1_orderkey[idx];

    int64_t left = 0;
    int64_t right = n_orders;
    while (left < right) {
        int64_t mid = left + ((right - left) >> 1);
        int64_t v = lo_orderkeys[mid];
        if (v < ok) {
            left = mid + 1;
        } else {
            right = mid;
        }
    }

    if (left < n_orders && lo_orderkeys[left] == ok) {
        int32_t distinct_supp = lo_distinct_supp[left];
        int32_t late_distinct_supp = lo_late_distinct_supp[left];

        // l1 rows are prefiltered to late receipt.  Q21 needs another supplier on
        // the order and no other late supplier; with l1 late, late_distinct<=1
        // means the current supplier is the only late supplier.
        if (distinct_supp >= 2 && late_distinct_supp <= 1) {
            atomicAdd(reinterpret_cast<unsigned long long int*>(counts + sid), 1ULL);
        }
    }
}

torch::Tensor q21_count_launcher(
    torch::Tensor l1_orderkey,
    torch::Tensor supp_ids,
    torch::Tensor lo_orderkeys,
    torch::Tensor lo_distinct_supp,
    torch::Tensor lo_late_distinct_supp,
    int64_t num_suppliers
) {
    if (!l1_orderkey.is_cuda()) l1_orderkey = l1_orderkey.to(torch::kCUDA);
    if (!supp_ids.is_cuda()) supp_ids = supp_ids.to(torch::kCUDA);
    if (!lo_orderkeys.is_cuda()) lo_orderkeys = lo_orderkeys.to(torch::kCUDA);
    if (!lo_distinct_supp.is_cuda()) lo_distinct_supp = lo_distinct_supp.to(torch::kCUDA);
    if (!lo_late_distinct_supp.is_cuda()) lo_late_distinct_supp = lo_late_distinct_supp.to(torch::kCUDA);

    l1_orderkey = l1_orderkey.contiguous();
    supp_ids = supp_ids.contiguous();
    lo_orderkeys = lo_orderkeys.contiguous();
    lo_distinct_supp = lo_distinct_supp.contiguous();
    lo_late_distinct_supp = lo_late_distinct_supp.contiguous();

    TORCH_CHECK(l1_orderkey.scalar_type() == torch::kInt64, "l1_orderkey must be int64");
    TORCH_CHECK(supp_ids.scalar_type() == torch::kInt32, "supp_ids must be int32");
    TORCH_CHECK(lo_orderkeys.scalar_type() == torch::kInt64, "lo_orderkeys must be int64");
    TORCH_CHECK(lo_distinct_supp.scalar_type() == torch::kInt32, "lo_distinct_supp must be int32");
    TORCH_CHECK(lo_late_distinct_supp.scalar_type() == torch::kInt32, "lo_late_distinct_supp must be int32");
    TORCH_CHECK(num_suppliers >= 0, "num_suppliers must be non-negative");
    TORCH_CHECK(l1_orderkey.numel() == supp_ids.numel(), "l1_orderkey and supp_ids length mismatch");
    TORCH_CHECK(lo_orderkeys.numel() == lo_distinct_supp.numel(), "aggregate length mismatch");
    TORCH_CHECK(lo_orderkeys.numel() == lo_late_distinct_supp.numel(), "aggregate length mismatch");

    TORCH_CHECK(supp_ids.device() == l1_orderkey.device(), "supp_ids device mismatch");
    TORCH_CHECK(lo_orderkeys.device() == l1_orderkey.device(), "lo_orderkeys device mismatch");
    TORCH_CHECK(lo_distinct_supp.device() == l1_orderkey.device(), "lo_distinct_supp device mismatch");
    TORCH_CHECK(lo_late_distinct_supp.device() == l1_orderkey.device(), "lo_late_distinct_supp device mismatch");

    auto counts = torch::zeros({num_suppliers}, l1_orderkey.options().dtype(torch::kInt64));

    int64_t n_l1 = l1_orderkey.numel();
    int64_t n_orders = lo_orderkeys.numel();
    if (n_l1 == 0 || n_orders == 0 || num_suppliers == 0) {
        return counts;
    }

    int blocks = static_cast<int>((n_l1 + BLOCK_SIZE - 1) / BLOCK_SIZE);
    auto stream = at::cuda::getCurrentCUDAStream();

    q21_count_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
        l1_orderkey.data_ptr<int64_t>(),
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

    return counts;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q21_count_launcher", &q21_count_launcher, "TPC-H Q21 candidate counting kernel (CUDA)");
}
'''


def _load_cuda() -> Any:
    """Compile the Q21 CUDA extension from the embedded .cu source on disk."""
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


_EXT = _load_cuda()


def _series_to_torch(series: Any, dtype: torch.dtype) -> torch.Tensor:
    """Move a cuDF/CuPy-backed column view into a CUDA torch tensor with the requested dtype."""
    return torch.as_tensor(series.to_cupy(), dtype=dtype)


def _torch_to_cudf_series(tensor: torch.Tensor, name: str) -> cudf.Series:
    """Expose a CUDA torch tensor to cuDF through DLPack without a host copy."""
    tensor = tensor.contiguous()
    try:
        arr = cp.from_dlpack(tensor)
    except TypeError:
        arr = cp.fromDlpack(torch_dlpack.to_dlpack(tensor))
    return cudf.Series(arr, name=name)


def _query_core(
    l1_orderkey: torch.Tensor,
    supp_ids: torch.Tensor,
    lo_orderkeys: torch.Tensor,
    lo_distinct_supp: torch.Tensor,
    lo_late_distinct_supp: torch.Tensor,
    num_suppliers: int,
) -> torch.Tensor:
    """
    Run the Q21 row-to-supplier count on the GPU in one CUDA kernel.

    cuDF prepares compact candidate l1 rows and sorted per-order aggregates.  This
    kernel then performs the per-row order lookup, applies the EXISTS/NOT EXISTS
    predicates in registers, and atomically accumulates supplier counts.  It avoids
    the reference PyTorch searchsorted mask materialization and scatter temporaries.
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
              SELECT * FROM lineitem l2
              WHERE l2.l_orderkey = l1.l_orderkey
                AND l2.l_suppkey <> l1.l_suppkey)
          AND NOT EXISTS (
              SELECT * FROM lineitem l3
              WHERE l3.l_orderkey = l1.l_orderkey
                AND l3.l_suppkey <> l1.l_suppkey
                AND l3.l_receiptdate > l3.l_commitdate)
          AND s_nationkey = n_nationkey
          AND n_name = 'SAUDI ARABIA'
        GROUP BY s_name
        ORDER BY numwait DESC, s_name
        LIMIT 100;

    Description:
        cuDF handles string filters, joins, de-duplication, and the sorted
        per-order distinct-supplier aggregates.  The bulk candidate evaluation is
        fused into a hand-written CUDA kernel: each late l1 row performs a binary
        search into the sorted order aggregate and directly increments the matching
        supplier count.  This replaces the reference PyTorch searchsorted + masks +
        scatter_add hot path with one coalesced CUDA pass and fewer temporary
        tensors.  Date comparisons are performed as int32 epoch-day comparisons.

    Params:
        tables: Mapping containing cuDF DataFrames for supplier, lineitem, orders,
            and nation.
        nation_name: Nation name filter, default "SAUDI ARABIA".
        orderstatus: Order status filter, default "F".
    """
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_nation = tables["nation"]

    nation_f = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supp_n = df_supplier.merge(nation_f, left_on="s_nationkey", right_on="n_nationkey")
    supp_n = supp_n[["s_suppkey", "s_name"]].sort_values("s_name").reset_index(drop=True)
    num_suppliers = len(supp_n)
    supp_n["supp_id"] = cudf.Series(range(num_suppliers), dtype="int32")

    if num_suppliers == 0:
        result_empty = cudf.DataFrame()
        result_empty["s_name"] = supp_n["s_name"].reset_index(drop=True)
        result_empty["numwait"] = cudf.Series([], dtype="int64")
        return result_empty

    orders_f = df_orders[df_orders["o_orderstatus"] == orderstatus][["o_orderkey"]]

    receipt_days = (df_lineitem["l_receiptdate"].astype("int64") // 86400).astype("int32")
    commit_days = (df_lineitem["l_commitdate"].astype("int64") // 86400).astype("int32")

    li_base = cudf.DataFrame()
    li_base["l_orderkey"] = df_lineitem["l_orderkey"]
    li_base["l_suppkey"] = df_lineitem["l_suppkey"]
    li_base["late"] = receipt_days > commit_days

    li_all = li_base.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")

    distinct_supp = (
        li_all[["l_orderkey", "l_suppkey"]]
        .drop_duplicates()
        .groupby("l_orderkey")
        .size()
        .reset_index()
    )
    distinct_supp.columns = ["l_orderkey", "distinct_supp"]

    late_rows = li_all[li_all["late"]][["l_orderkey", "l_suppkey"]].drop_duplicates()
    late_distinct = late_rows.groupby("l_orderkey").size().reset_index()
    late_distinct.columns = ["l_orderkey", "late_distinct_supp"]

    agg = distinct_supp.merge(late_distinct, on="l_orderkey", how="left")
    agg["late_distinct_supp"] = agg["late_distinct_supp"].fillna(0).astype("int32")
    agg["distinct_supp"] = agg["distinct_supp"].astype("int32")
    agg = agg.sort_values("l_orderkey").reset_index(drop=True)

    l1_late = li_base[li_base["late"]][["l_orderkey", "l_suppkey"]]
    l1 = l1_late.merge(supp_n[["s_suppkey", "supp_id"]], left_on="l_suppkey", right_on="s_suppkey")
    l1 = l1.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")

    l1_orderkey_t = _series_to_torch(l1["l_orderkey"], torch.int64)
    supp_ids_t = _series_to_torch(l1["supp_id"], torch.int32)

    lo_orderkeys_t = _series_to_torch(agg["l_orderkey"], torch.int64)
    lo_distinct_supp_t = _series_to_torch(agg["distinct_supp"], torch.int32)
    lo_late_distinct_supp_t = _series_to_torch(agg["late_distinct_supp"], torch.int32)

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
    result["numwait"] = _torch_to_cudf_series(counts_t, "numwait")
    result = result[result["numwait"] > 0]
    result = result.sort_values(["numwait", "s_name"], ascending=[False, True]).head(100).reset_index(drop=True)
    return result
