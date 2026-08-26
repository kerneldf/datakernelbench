import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 256

// Kernel: for each l1 row, look up per-orderkey aggregates (distinct_supp,
// late_distinct_supp) via binary search on sorted lo_orderkeys, then apply
// EXISTS / NOT EXISTS predicates plus l1_late & supp_id>=0, and atomically
// increment per-supplier counts.
__global__ void q21_count_kernel(
    const int64_t* __restrict__ l1_orderkey,
    const bool*    __restrict__ l1_late,
    const int32_t* __restrict__ supp_ids,
    const int64_t* __restrict__ lo_orderkeys,
    const int32_t* __restrict__ lo_distinct_supp,
    const int32_t* __restrict__ lo_late_distinct_supp,
    int64_t n_rows,
    int64_t n_orderkeys,
    int32_t num_suppliers,
    int64_t* __restrict__ counts_out
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_rows) return;

    bool late = l1_late[idx];
    int32_t sid = supp_ids[idx];
    if (!late || sid < 0) return;

    int64_t key = l1_orderkey[idx];
    // Binary search for key in lo_orderkeys (assumed present)
    int64_t lo = 0, hi = n_orderkeys;
    while (lo < hi) {
        int64_t mid = (lo + hi) >> 1;
        int64_t v = lo_orderkeys[mid];
        if (v < key) lo = mid + 1;
        else hi = mid;
    }
    if (lo >= n_orderkeys) return;
    if (lo_orderkeys[lo] != key) return;

    int32_t dsupp = lo_distinct_supp[lo];
    int32_t ldsupp = lo_late_distinct_supp[lo];

    bool exists_other = dsupp >= 2;
    bool not_exists_other_late = ldsupp <= 1;
    if (exists_other && not_exists_other_late) {
        atomicAdd((unsigned long long*)&counts_out[sid], (unsigned long long)1);
    }
}

torch::Tensor q21_count_launcher(
    torch::Tensor l1_orderkey,
    torch::Tensor l1_late,
    torch::Tensor supp_ids,
    torch::Tensor lo_orderkeys,
    torch::Tensor lo_distinct_supp,
    torch::Tensor lo_late_distinct_supp,
    int64_t num_suppliers
) {
    TORCH_CHECK(l1_orderkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(l1_late.scalar_type() == torch::kBool);
    TORCH_CHECK(supp_ids.scalar_type() == torch::kInt32);
    TORCH_CHECK(lo_orderkeys.scalar_type() == torch::kInt64);
    TORCH_CHECK(lo_distinct_supp.scalar_type() == torch::kInt32);
    TORCH_CHECK(lo_late_distinct_supp.scalar_type() == torch::kInt32);

    l1_orderkey = l1_orderkey.contiguous();
    l1_late = l1_late.contiguous();
    supp_ids = supp_ids.contiguous();
    lo_orderkeys = lo_orderkeys.contiguous();
    lo_distinct_supp = lo_distinct_supp.contiguous();
    lo_late_distinct_supp = lo_late_distinct_supp.contiguous();

    int64_t n_rows = l1_orderkey.numel();
    int64_t n_ok = lo_orderkeys.numel();

    auto opts = torch::TensorOptions().dtype(torch::kInt64).device(l1_orderkey.device());
    auto counts = torch::zeros({num_suppliers}, opts);

    if (n_rows == 0 || n_ok == 0) return counts;

    int blocks = (int)((n_rows + BLOCK_SIZE - 1) / BLOCK_SIZE);
    q21_count_kernel<<<blocks, BLOCK_SIZE>>>(
        l1_orderkey.data_ptr<int64_t>(),
        l1_late.data_ptr<bool>(),
        supp_ids.data_ptr<int32_t>(),
        lo_orderkeys.data_ptr<int64_t>(),
        lo_distinct_supp.data_ptr<int32_t>(),
        lo_late_distinct_supp.data_ptr<int32_t>(),
        n_rows, n_ok, (int32_t)num_suppliers,
        counts.data_ptr<int64_t>()
    );
    return counts;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q21_count_launcher", &q21_count_launcher, "TPC-H Q21 fused lookup+count (CUDA)");
}
'''


def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q21_cuda_")
    cu_path = os.path.join(tmpdir, "_q21_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q21_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90", "--use_fast_math"],
        with_cuda=True,
        build_directory=build_dir,
    )


_EXT = _load_cuda()


def run_query(
    tables: dict[str, cudf.DataFrame],
    nation_name: str = "SAUDI ARABIA",
    orderstatus: str = "F",
) -> cudf.DataFrame:
    """
    SQL: TPC-H Q21 - Suppliers Who Kept Orders Waiting.
    Description:
      cuDF performs joins and per-orderkey aggregations (distinct suppliers,
      distinct late suppliers). The hot path - looking up per-orderkey stats
      for each l1 row, applying EXISTS / NOT EXISTS predicates, and tallying
      per-supplier counts - is fused into a single CUDA kernel that does a
      branchless binary search on sorted orderkeys followed by an atomicAdd
      into a small per-supplier counts vector. This replaces the eager
      searchsorted + boolean indexing + scatter_add chain with one pass over
      the l1 rows.
    Params:
      nation_name (str): nation name filter (default 'SAUDI ARABIA').
      orderstatus (str): order status filter (default 'F').
    """
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_nation = tables["nation"]

    # Filter nation -> supplier
    nation_f = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supp_n = df_supplier.merge(nation_f, left_on="s_nationkey", right_on="n_nationkey")
    supp_n = supp_n[["s_suppkey", "s_name"]].sort_values("s_name").reset_index(drop=True)
    supp_n["supp_id"] = cudf.Series(range(len(supp_n)), dtype="int32")
    num_suppliers = len(supp_n)

    # Filter orders by status
    orders_f = df_orders[df_orders["o_orderstatus"] == orderstatus][["o_orderkey"]]

    # Restrict lineitem to those orders & compute 'late' once
    li_all = df_lineitem[["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]].merge(
        orders_f, left_on="l_orderkey", right_on="o_orderkey"
    )
    li_all["late"] = (li_all["l_receiptdate"] > li_all["l_commitdate"]).astype("int8")

    # distinct (orderkey, suppkey) -> per-orderkey distinct supplier counts
    distinct_supp = (
        li_all[["l_orderkey", "l_suppkey"]]
        .drop_duplicates()
        .groupby("l_orderkey")
        .size()
        .reset_index()
    )
    distinct_supp.columns = ["l_orderkey", "distinct_supp"]

    # distinct late suppliers per orderkey
    late_rows = li_all[li_all["late"] == 1][["l_orderkey", "l_suppkey"]].drop_duplicates()
    late_distinct = late_rows.groupby("l_orderkey").size().reset_index()
    late_distinct.columns = ["l_orderkey", "late_distinct_supp"]

    agg = distinct_supp.merge(late_distinct, on="l_orderkey", how="left")
    agg["late_distinct_supp"] = agg["late_distinct_supp"].fillna(0).astype("int32")
    agg["distinct_supp"] = agg["distinct_supp"].astype("int32")
    agg = agg.sort_values("l_orderkey").reset_index(drop=True)

    # Build l1 rows: lineitem ⨝ supplier(nation) ⨝ orders(status='F')
    l1 = df_lineitem[["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]].merge(
        supp_n, left_on="l_suppkey", right_on="s_suppkey"
    )
    l1 = l1.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")
    l1["late"] = (l1["l_receiptdate"] > l1["l_commitdate"]).astype("bool")

    # Tensorize (zero-copy from cuDF)
    l1_orderkey_t = torch.as_tensor(l1["l_orderkey"].to_cupy(), dtype=torch.int64)
    l1_late_t = torch.as_tensor(l1["late"].to_cupy(), dtype=torch.bool)
    supp_ids_t = torch.as_tensor(l1["supp_id"].to_cupy(), dtype=torch.int32)

    lo_orderkeys_t = torch.as_tensor(agg["l_orderkey"].to_cupy(), dtype=torch.int64)
    lo_distinct_supp_t = torch.as_tensor(agg["distinct_supp"].to_cupy(), dtype=torch.int32)
    lo_late_distinct_supp_t = torch.as_tensor(agg["late_distinct_supp"].to_cupy(), dtype=torch.int32)

    if num_suppliers == 0 or l1_orderkey_t.numel() == 0:
        return cudf.DataFrame({
            "s_name": cudf.Series([], dtype="object"),
            "numwait": cudf.Series([], dtype="int64"),
        })

    counts_t = _EXT.q21_count_launcher(
        l1_orderkey_t,
        l1_late_t,
        supp_ids_t,
        lo_orderkeys_t,
        lo_distinct_supp_t,
        lo_late_distinct_supp_t,
        int(num_suppliers),
    )

    # Build result frame: only suppliers with numwait > 0
    counts_series = cudf.Series(counts_t)
    result = cudf.DataFrame({
        "s_name": supp_n["s_name"].reset_index(drop=True),
        "numwait": counts_series,
    })
    result = result[result["numwait"] > 0]
    result = result.sort_values(["numwait", "s_name"], ascending=[False, True]).head(100).reset_index(drop=True)
    return result
