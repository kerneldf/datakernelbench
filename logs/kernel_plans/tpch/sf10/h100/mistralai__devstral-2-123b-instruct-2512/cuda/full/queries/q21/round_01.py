import os
import tempfile
import torch
import cudf
import linecache
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <vector>

#define BLOCK_SIZE 1024

__global__ void q21_kernel(
    const int64_t* __restrict__ l1_orderkey,
    const int64_t* __restrict__ l1_suppkey,
    const bool* __restrict__ l1_late,
    const int64_t* __restrict__ supp_ids,
    const int64_t* __restrict__ lo_orderkeys,
    const int64_t* __restrict__ lo_distinct_supp,
    const int64_t* __restrict__ lo_late_distinct_supp,
    int64_t* __restrict__ counts,
    int64_t n_l1,
    int64_t n_agg
) {
    const int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_l1) return;

    const int64_t okey = l1_orderkey[idx];
    const int64_t sk = l1_suppkey[idx];
    const bool late = l1_late[idx];
    const int64_t supp_id = supp_ids[idx];

    if (supp_id < 0) {
        return;
    }

    int64_t pos = -1;
    int64_t lo = 0, hi = n_agg - 1;
    while (lo <= hi) {
        int64_t mid = (lo + hi) >> 1;
        if (lo_orderkeys[mid] <= okey) {
            pos = mid;
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }

    if (pos < 0 || lo_orderkeys[pos] != okey) return;

    const int64_t distinct_supp = lo_distinct_supp[pos];
    const int64_t late_distinct = lo_late_distinct_supp[pos];

    bool exists_other = (distinct_supp >= 2);
    bool not_exists_other_late = (late_distinct <= 1);

    if (late && exists_other && not_exists_other_late) {
        atomicAdd(&counts[supp_id], 1);
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "q21.launch",
        [](torch::Tensor l1_orderkey,
           torch::Tensor l1_suppkey,
           torch::Tensor l1_late,
           torch::Tensor supp_ids,
           torch::Tensor lo_orderkeys,
           torch::Tensor lo_distinct_supp,
           torch::Tensor lo_late_distinct_supp,
           torch::Tensor counts) {
            TORCH_CHECK(!l1_orderkey.is_cuda(), "l1_orderkey not on CUDA");
            TORCH_CHECK(!l1_suppkey.is_cuda(), "l1_suppkey not on CUDA");
            TORCH_CHECK(!l1_late.is_cuda(), "l1_late not on CUDA");
            TORCH_CHECK(!supp_ids.is_cuda(), "supp_ids not on CUDA");
            TORCH_CHECK(!lo_orderkeys.is_cuda(), "lo_orderkeys not on CUDA");
            TORCH_CHECK(!lo_distinct_supp.is_cuda(), "lo_distinct_supp not on CUDA");
            TORCH_CHECK(!lo_late_distinct_supp.is_cuda(), "lo_late_distinct_supp not on CUDA");
            TORCH_CHECK(!counts.is_cuda(), "counts not on CUDA");

            c10::cuda::CUDAGuard guard(l1_orderkey.device());

            auto l1_ok = l1_orderkey.contiguous();
            auto l1_sk = l1_suppkey.contiguous();
            auto l1_lt = l1_late.contiguous();
            auto l1_si = supp_ids.contiguous();

            auto lo_ok = lo_orderkeys.contiguous();
            auto lo_ds = lo_distinct_supp.contiguous();
            auto lo_lds = lo_late_distinct_supp.contiguous();

            auto cnt_ptr = counts.data_ptr<int64_t>();
            auto cnt_torch = torch::zeros_like(counts);
            auto cnt_ptr_reset = cnt_torch.data_ptr<int64_t>();
            cudaMemset(cnt_ptr_reset, 0, counts.numel() * sizeof(int64_t));

            const int64_t n_l1 = l1_orderkey.size(0);
            const int64_t n_lo = lo_orderkeys.size(0);
            const int blocks = (n_l1 + BLOCK_SIZE - 1) / BLOCK_SIZE;

            q21_kernel<<<blocks, BLOCK_SIZE>>>(
                l1_ok.data_ptr<int64_t>(),
                l1_sk.data_ptr<int64_t>(),
                l1_lt.data_ptr<bool>(),
                l1_si.data_ptr<int64_t>(),
                lo_ok.data_ptr<int64_t>(),
                lo_ds.data_ptr<int64_t>(),
                lo_lds.data_ptr<int64_t>(),
                cnt_ptr_reset,
                n_l1, n_lo
            );
            return cnt_torch;
        },
        "q21 CG launch");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="cg_q21_cuda_")
    cu_path = os.path.join(tmpdir, "_cg_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    ext = load(
        name="cg_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90", "-dtocu"],
        with_cuda=True,
        build_directory=build_dir,
    )
    linecache.checkcache(cu_path)
    return ext

_EXT = _load_cuda()

def run_query(
    tables: dict[str, cudf.DataFrame],
    nation_name: str = "SAUDI ARABIA",
    orderstatus: str = "F",
) -> cudf.DataFrame:
    """
    SQL: TPC-H Q21 - Suppliers Who Kept Orders Waiting.
    Description: For each supplier in the given nation, count orders of status 'F' where the
                 supplier's lineitem was late, another supplier also shipped the order, and no
                 other supplier was late on that order.
                 Uses a fused CUDA kernel to evaluate per-order predicates and perform scatter-add
                 in global memory with block binary search. Memory-bound, optimized for bandwidth:
                 one kernel pass over l1 rows + binary search on aggregated stats.

    Params:
      nation_name (str): nation name filter.
      orderstatus (str): order status filter.
    """
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_nation = tables["nation"]

    nation_f = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supp_n = df_supplier.merge(nation_f, left_on="s_nationkey", right_on="n_nationkey")
    supp_n = supp_n[["s_suppkey", "s_name"]].sort_values("s_name").reset_index(drop=True)
    supp_n["supp_id"] = cudf.Series(range(len(supp_n)), dtype="int32")
    num_suppliers = len(supp_n)

    orders_f = df_orders[df_orders["o_orderstatus"] == orderstatus][["o_orderkey"]]

    li_all = df_lineitem[["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]].merge(
        orders_f, left_on="l_orderkey", right_on="o_orderkey"
    )
    li_all["late"] = (li_all["l_receiptdate"] > li_all["l_commitdate"]).astype("int8")

    distinct_supp = (
        li_all[["l_orderkey", "l_suppkey"]]
        .drop_duplicates()
        .groupby("l_orderkey")
        .size()
        .reset_index()
    )
    distinct_supp.columns = ["l_orderkey", "distinct_supp"]

    late_rows = li_all[li_all["late"] == 1][["l_orderkey", "l_suppkey"]].drop_duplicates()
    late_distinct = late_rows.groupby("l_orderkey").size().reset_index()
    late_distinct.columns = ["l_orderkey", "late_distinct_supp"]

    agg = distinct_supp.merge(late_distinct, on="l_orderkey", how="left")
    agg["late_distinct_supp"] = agg["late_distinct_supp"].fillna(0).astype("int32")
    agg["distinct_supp"] = agg["distinct_supp"].astype("int32")
    agg = agg.sort_values("l_orderkey").reset_index(drop=True)

    l1 = df_lineitem[["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]].merge(
        supp_n, left_on="l_suppkey", right_on="s_suppkey"
    )
    l1 = l1.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")
    l1["late"] = (l1["l_receiptdate"] > l1["l_commitdate"]).astype("bool")

    l1_orderkey_t = torch.as_tensor(l1["l_orderkey"].to_cupy(), dtype=torch.int64, device="cuda")
    l1_suppkey_t = torch.as_tensor(l1["l_suppkey"].to_cupy(), dtype=torch.int64, device="cuda")
    l1_late_t = torch.as_tensor(l1["late"].to_cupy(), dtype=torch.bool, device="cuda")
    supp_ids_t = torch.as_tensor(l1["supp_id"].to_cupy(), dtype=torch.int64, device="cuda")

    lo_orderkeys_t = torch.as_tensor(agg["l_orderkey"].to_cupy(), dtype=torch.int64, device="cuda")
    lo_distinct_supp_t = torch.as_tensor(agg["distinct_supp"].to_cupy(), dtype=torch.int64, device="cuda")
    lo_late_distinct_supp_t = torch.as_tensor(agg["late_distinct_supp"].to_cupy(), dtype=torch.int64, device="cuda")

    counts_t = torch.zeros(num_suppliers, dtype=torch.int64, device="cuda")

    counts_t = _EXT.launch(
        l1_orderkey_t, l1_suppkey_t, l1_late_t, supp_ids_t,
        lo_orderkeys_t, lo_distinct_supp_t, lo_late_distinct_supp_t,
        counts_t,
    )

    result = cudf.DataFrame({
        "s_name": supp_n["s_name"].iloc[cudf.Series(range(num_suppliers))].reset_index(drop=True),
        "numwait": cudf.Series(counts_t.tolist()),
    })
    result = result[result["numwait"] > 0]
    result = result.sort_values(["numwait", "s_name"], ascending=[False, True]).head(100).reset_index(drop=True)
    return result
