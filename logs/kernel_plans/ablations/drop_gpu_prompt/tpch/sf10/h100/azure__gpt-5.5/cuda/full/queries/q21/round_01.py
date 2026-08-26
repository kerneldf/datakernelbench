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
#include <stdint.h>

#define BLOCK_SIZE 256

__device__ __forceinline__ int64_t lower_bound_i64(
    const int64_t* __restrict__ arr,
    int64_t n,
    int64_t key
) {
    int64_t lo = 0;
    int64_t hi = n;
    while (lo < hi) {
        int64_t mid = lo + ((hi - lo) >> 1);
        int64_t v = arr[mid];
        if (v < key) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

__global__ void q21_count_kernel(
    const int64_t* __restrict__ l1_orderkey,
    const int64_t* __restrict__ l1_receipt_s,
    const int64_t* __restrict__ l1_commit_s,
    const int32_t* __restrict__ supp_ids,
    int64_t n_l1,
    const int64_t* __restrict__ lo_orderkeys,
    const int32_t* __restrict__ lo_distinct_supp,
    const int32_t* __restrict__ lo_late_distinct_supp,
    int64_t n_orders,
    int64_t num_suppliers,
    int64_t* __restrict__ counts
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    bool keep = false;
    int32_t sid = -1;

    if (idx < n_l1) {
        sid = supp_ids[idx];

        if (sid >= 0 && static_cast<int64_t>(sid) < num_suppliers) {
            int64_t receipt = l1_receipt_s[idx];
            int64_t commit = l1_commit_s[idx];

            if (receipt > commit) {
                int64_t ok = l1_orderkey[idx];
                int64_t pos = lower_bound_i64(lo_orderkeys, n_orders, ok);

                if (pos < n_orders && lo_orderkeys[pos] == ok) {
                    int32_t distinct_supp = lo_distinct_supp[pos];
                    int32_t late_distinct_supp = lo_late_distinct_supp[pos];

                    keep = (distinct_supp >= 2) && (late_distinct_supp <= 1);
                }
            }
        }
    }

    /*
      Warp-aggregate atomics by supplier id. Q21 has thousands of groups, so a
      naive one-atomic-per-qualifying-row scatter can serialize hot suppliers.
      __match_any_sync coalesces equal supplier ids within a warp and emits one
      global atomic per distinct supplier per warp.
    */
    unsigned active = __activemask();
    unsigned keep_mask = __ballot_sync(active, keep);
    int32_t key = keep ? sid : -1;
    unsigned peers = __match_any_sync(active, key) & keep_mask;

    if (keep) {
        int lane = threadIdx.x & 31;
        int leader = __ffs(peers) - 1;
        if (lane == leader) {
            unsigned long long inc = static_cast<unsigned long long>(__popc(peers));
            atomicAdd(
                reinterpret_cast<unsigned long long*>(&counts[static_cast<int64_t>(sid)]),
                inc
            );
        }
    }
}

torch::Tensor q21_count_launcher(
    torch::Tensor l1_orderkey,
    torch::Tensor l1_receipt_s,
    torch::Tensor l1_commit_s,
    torch::Tensor supp_ids,
    torch::Tensor lo_orderkeys,
    torch::Tensor lo_distinct_supp,
    torch::Tensor lo_late_distinct_supp,
    int64_t num_suppliers
) {
    TORCH_CHECK(num_suppliers >= 0, "num_suppliers must be non-negative");

    if (!l1_orderkey.is_cuda()) l1_orderkey = l1_orderkey.cuda();
    if (!l1_receipt_s.is_cuda()) l1_receipt_s = l1_receipt_s.cuda();
    if (!l1_commit_s.is_cuda()) l1_commit_s = l1_commit_s.cuda();
    if (!supp_ids.is_cuda()) supp_ids = supp_ids.cuda();
    if (!lo_orderkeys.is_cuda()) lo_orderkeys = lo_orderkeys.cuda();
    if (!lo_distinct_supp.is_cuda()) lo_distinct_supp = lo_distinct_supp.cuda();
    if (!lo_late_distinct_supp.is_cuda()) lo_late_distinct_supp = lo_late_distinct_supp.cuda();

    TORCH_CHECK(l1_orderkey.scalar_type() == torch::kInt64, "l1_orderkey must be int64");
    TORCH_CHECK(l1_receipt_s.scalar_type() == torch::kInt64, "l1_receipt_s must be int64 seconds");
    TORCH_CHECK(l1_commit_s.scalar_type() == torch::kInt64, "l1_commit_s must be int64 seconds");
    TORCH_CHECK(supp_ids.scalar_type() == torch::kInt32, "supp_ids must be int32");
    TORCH_CHECK(lo_orderkeys.scalar_type() == torch::kInt64, "lo_orderkeys must be int64");
    TORCH_CHECK(lo_distinct_supp.scalar_type() == torch::kInt32, "lo_distinct_supp must be int32");
    TORCH_CHECK(lo_late_distinct_supp.scalar_type() == torch::kInt32, "lo_late_distinct_supp must be int32");

    l1_orderkey = l1_orderkey.contiguous();
    l1_receipt_s = l1_receipt_s.contiguous();
    l1_commit_s = l1_commit_s.contiguous();
    supp_ids = supp_ids.contiguous();
    lo_orderkeys = lo_orderkeys.contiguous();
    lo_distinct_supp = lo_distinct_supp.contiguous();
    lo_late_distinct_supp = lo_late_distinct_supp.contiguous();

    int64_t n_l1 = l1_orderkey.numel();
    int64_t n_orders = lo_orderkeys.numel();

    TORCH_CHECK(l1_receipt_s.numel() == n_l1, "l1_receipt_s length mismatch");
    TORCH_CHECK(l1_commit_s.numel() == n_l1, "l1_commit_s length mismatch");
    TORCH_CHECK(supp_ids.numel() == n_l1, "supp_ids length mismatch");
    TORCH_CHECK(lo_distinct_supp.numel() == n_orders, "lo_distinct_supp length mismatch");
    TORCH_CHECK(lo_late_distinct_supp.numel() == n_orders, "lo_late_distinct_supp length mismatch");

    auto counts = torch::zeros({num_suppliers}, l1_orderkey.options().dtype(torch::kInt64));

    if (n_l1 == 0 || n_orders == 0 || num_suppliers == 0) {
        return counts;
    }

    int blocks = static_cast<int>((n_l1 + BLOCK_SIZE - 1) / BLOCK_SIZE);

    q21_count_kernel<<<blocks, BLOCK_SIZE, 0, at::cuda::getCurrentCUDAStream()>>>(
        l1_orderkey.data_ptr<int64_t>(),
        l1_receipt_s.data_ptr<int64_t>(),
        l1_commit_s.data_ptr<int64_t>(),
        supp_ids.data_ptr<int32_t>(),
        n_l1,
        lo_orderkeys.data_ptr<int64_t>(),
        lo_distinct_supp.data_ptr<int32_t>(),
        lo_late_distinct_supp.data_ptr<int32_t>(),
        n_orders,
        num_suppliers,
        counts.data_ptr<int64_t>()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return counts;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q21_count_launcher", &q21_count_launcher, "TPC-H Q21 final supplier wait counts (CUDA)");
}
'''


def _load_cuda() -> Any:
    """Compile the Q21 CUDA extension from the embedded .cu source at import time."""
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


def _to_torch_i64(series: cudf.Series) -> torch.Tensor:
    """Return a CUDA int64 torch view/copy of a cuDF column for the CUDA hot path."""
    return torch.as_tensor(series.to_cupy(), dtype=torch.int64)


def _to_torch_i32(series: cudf.Series) -> torch.Tensor:
    """Return a CUDA int32 torch view/copy of a cuDF column for the CUDA hot path."""
    return torch.as_tensor(series.to_cupy(), dtype=torch.int32)


def _query_core(
    l1_orderkey: torch.Tensor,
    l1_receipt_s: torch.Tensor,
    l1_commit_s: torch.Tensor,
    supp_ids: torch.Tensor,
    lo_orderkeys: torch.Tensor,
    lo_distinct_supp: torch.Tensor,
    lo_late_distinct_supp: torch.Tensor,
    num_suppliers: int,
) -> torch.Tensor:
    """
    GPU CUDA core for TPC-H Q21's final filter/project/group-count stage.

    Runs in one handwritten CUDA launch over the compact l1 candidate rows produced by cuDF.
    The kernel compares receipt/commit dates, binary-searches sorted per-order aggregates,
    applies EXISTS / NOT EXISTS predicates in registers, and counts by supplier id with
    warp-aggregated global atomics. This replaces the reference PyTorch searchsorted + mask
    materialization + scatter_add sequence, reducing temporary tensors and Python/Torch kernel
    launches on this memory-bound final scan.
    """
    if supp_ids.dtype != torch.int32:
        supp_ids = supp_ids.to(torch.int32)
    if lo_distinct_supp.dtype != torch.int32:
        lo_distinct_supp = lo_distinct_supp.to(torch.int32)
    if lo_late_distinct_supp.dtype != torch.int32:
        lo_late_distinct_supp = lo_late_distinct_supp.to(torch.int32)

    return _EXT.q21_count_launcher(
        l1_orderkey,
        l1_receipt_s,
        l1_commit_s,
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
      cuDF performs string filters, joins, sorting, and the large distinct-supplier
      per-order aggregations, which are well-covered by libcudf hash/sort primitives.
      The final l1 predicate evaluation and supplier count aggregation runs in a fused
      handwritten CUDA kernel: one pass over compact candidate rows, date comparison and
      per-order aggregate lookup in registers, no PyTorch mask/index temporaries, and
      warp-aggregated atomics for supplier counts. This is faster than the reference
      eager Torch core for the hot final scan while preserving the same Q21 semantics.

    Params:
      tables (dict[str, cudf.DataFrame]): TPC-H tables keyed by table name.
      nation_name (str): Nation filter for suppliers; defaults to 'SAUDI ARABIA'.
      orderstatus (str): Orders status filter; defaults to 'F'.

    Returns:
      cudf.DataFrame: Columns ['s_name', 'numwait'] sorted by numwait descending then
      s_name ascending, limited to 100 rows.
    """
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_nation = tables["nation"]

    nation_f = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]

    supp_n = df_supplier[["s_suppkey", "s_name", "s_nationkey"]].merge(
        nation_f,
        left_on="s_nationkey",
        right_on="n_nationkey",
        how="inner",
    )
    supp_n = supp_n[["s_suppkey", "s_name"]].sort_values("s_name").reset_index(drop=True)
    supp_n["supp_id"] = cudf.Series(range(len(supp_n)), dtype="int32")

    num_suppliers = int(len(supp_n))
    if num_suppliers == 0:
        return cudf.DataFrame(
            {
                "s_name": supp_n["s_name"],
                "numwait": cudf.Series([], dtype="int64"),
            }
        )

    orders_f = df_orders[df_orders["o_orderstatus"] == orderstatus][["o_orderkey"]]

    li_cols = ["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]

    li_all = df_lineitem[li_cols].merge(
        orders_f,
        left_on="l_orderkey",
        right_on="o_orderkey",
        how="inner",
    )

    distinct_supp = (
        li_all.groupby("l_orderkey")
        .agg({"l_suppkey": "nunique"})
        .reset_index()
        .rename(columns={"l_suppkey": "distinct_supp"})
    )

    late_mask = li_all["l_receiptdate"] > li_all["l_commitdate"]
    late_distinct = (
        li_all[late_mask]
        .groupby("l_orderkey")
        .agg({"l_suppkey": "nunique"})
        .reset_index()
        .rename(columns={"l_suppkey": "late_distinct_supp"})
    )

    agg = distinct_supp.merge(late_distinct, on="l_orderkey", how="left")
    agg["late_distinct_supp"] = agg["late_distinct_supp"].fillna(0).astype("int32")
    agg["distinct_supp"] = agg["distinct_supp"].astype("int32")
    agg = agg.sort_values("l_orderkey").reset_index(drop=True)

    l1 = df_lineitem[li_cols].merge(
        supp_n[["s_suppkey", "supp_id"]],
        left_on="l_suppkey",
        right_on="s_suppkey",
        how="inner",
    )
    l1 = l1.merge(
        orders_f,
        left_on="l_orderkey",
        right_on="o_orderkey",
        how="inner",
    )

    l1_orderkey_t = _to_torch_i64(l1["l_orderkey"])
    l1_receipt_s_t = _to_torch_i64(l1["l_receiptdate"].astype("int64"))
    l1_commit_s_t = _to_torch_i64(l1["l_commitdate"].astype("int64"))
    supp_ids_t = _to_torch_i32(l1["supp_id"])

    lo_orderkeys_t = _to_torch_i64(agg["l_orderkey"])
    lo_distinct_supp_t = _to_torch_i32(agg["distinct_supp"])
    lo_late_distinct_supp_t = _to_torch_i32(agg["late_distinct_supp"])

    counts_t = _query_core(
        l1_orderkey_t,
        l1_receipt_s_t,
        l1_commit_s_t,
        supp_ids_t,
        lo_orderkeys_t,
        lo_distinct_supp_t,
        lo_late_distinct_supp_t,
        num_suppliers,
    )

    result = cudf.DataFrame(
        {
            "s_name": supp_n["s_name"].reset_index(drop=True),
            "numwait": cudf.Series(counts_t),
        }
    )
    result = result[result["numwait"] > 0]
    result = (
        result.sort_values(["numwait", "s_name"], ascending=[False, True])
        .head(100)
        .reset_index(drop=True)
    )
    return result
