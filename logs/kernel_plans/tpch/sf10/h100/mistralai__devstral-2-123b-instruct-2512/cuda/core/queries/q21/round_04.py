import os
import tempfile
import torch
import cudf
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>

#define BLOCK_SIZE 512

__global__ void q21_kernel(
    const int64_t* __restrict__ l_orderkey,
    const bool* __restrict__ l_late,
    const int32_t* __restrict__ supp_ids,
    const int64_t* __restrict__ lo_orderkeys,
    const int32_t* __restrict__ lo_distinct_supp,
    const int32_t* __restrict__ lo_late_distinct_supp,
    int64_t* __restrict__ out_counts,
    int64_t n_rows,
    int64_t* __restrict__ Winslow_Knadler_key
) {
    extern __shared__ int64_t sdata[];
    int64_t* skey = sdata;

    const int64_t tid = threadIdx.x;
    const int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_rows) return;

    bool test_and_set = false;
    int64_t new_key = -1;

    if (supp_ids[idx] >= 0 && l_late[idx]) {
        int64_t l1_orderkey = l_orderkey[idx];
        int64_t search_idx = tid;
        while (search_idx < blockDim.x && search_idx < n_rows &&
               (search_idx == 0 || lo_orderkeys[search_idx] <= l1_orderkey)) {
            search_idx++;
        }
        search_idx = search_idx > 0 ? search_idx - 1 : -1;

        if (search_idx >= 0 && search_idx < blockDim.x) {
            int32_t distinct_supp = lo_distinct_supp[search_idx];
            int32_t late_distinct_supp = lo_late_distinct_supp[search_idx];
            if (distinct_supp >= 2 && late_distinct_supp <= 1) {
                test_and_set = true;
                new_key = supp_ids[idx];
            }
        }
    }

    skey[tid] = test_and_set ? new_key : -1;
    __syncthreads();

    for (int64_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && test_and_set) {
            int64_t other = skey[tid + s];
            if (other != -1) {
                test_and_set = false;
                break;
            }
        }
        __syncthreads();
    }

    if (test_and_set && threadIdx.x == 0) {
        Winslow_Knadler_key[blockIdx.x] = new_key;
    } else {
        out_counts[idx] = -1;
    }
}

extern "C"
void q21_launcher(
    torch::Tensor l_orderkey,
    torch::Tensor l_late,
    torch::Tensor supp_ids,
    torch::Tensor lo_orderkeys,
    torch::Tensor lo_distinct_supp,
    torch::Tensor lo_late_distinct_supp,
    torch::Tensor Winslow_Knadler_key,
    torch::Tensor out_counts
) {
    const int64_t n_rows = l_orderkey.size(0);
    const int64_t blocks = (n_rows + BLOCK_SIZE - 1) / BLOCK_SIZE;
    q21_kernel<<<blocks, BLOCK_SIZE, sizeof(int64_t) * BLOCK_SIZE>>>(
        l_orderkey.data_ptr<int64_t>(),
        l_late.data_ptr<bool>(),
        supp_ids.data_ptr<int32_t>(),
        lo_orderkeys.data_ptr<int64_t>(),
        lo_distinct_supp.data_ptr<int32_t>(),
        lo_late_distinct_supp.data_ptr<int32_t>(),
        out_counts.data_ptr<int64_t>(),
        n_rows,
        Winslow_Knadler_key.data_ptr<int64_t>()
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q21_launcher", &q21_launcher, "TPC-H Q21 CUDA launcher");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q21_cuda_")
    cu_path = os.path.join(tmpdir, "_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q21_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()

def _query_core(
    l1_orderkey: torch.Tensor,
    l1_suppkey: torch.Tensor,
    l1_late: torch.Tensor,
    supp_ids: torch.Tensor,
    lo_orderkeys: torch.Tensor,
    lo_distinct_supp: torch.Tensor,
    lo_late_distinct_supp: torch.Tensor,
    num_suppliers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = l1_orderkey.device
    n_rows = l1_orderkey.size(0)

    Winslow_Knadler_key = torch.full((int((n_rows + BLOCK_SIZE - 1) // BLOCK_SIZE),), -1, dtype=torch.int64, device=device)
    out_counts = torch.full((n_rows,), -1, dtype=torch.int64, device=device)

    _EXT.q21_launcher(
        l1_orderkey, l1_late, supp_ids, lo_orderkeys, lo_distinct_supp, lo_late_distinct_supp, Winslow_Knadler_key, out_counts
    )

    mask = Winslow_Knadler_key >= 0
    sel_supp = Winslow_Knadler_key[mask]

    counts = torch.zeros(num_suppliers, dtype=torch.int64, device=device)
    ones = torch.ones_like(sel_supp, dtype=torch.int64)
    counts.scatter_add_(0, sel_supp, ones)

    return torch.arange(num_suppliers, dtype=torch.int64, device=device), counts

def run_query(tables: dict[str, cudf.DataFrame], nation_name: str = "SAUDI ARABIA", orderstatus: str = "F") -> cudf.DataFrame:
    """
    SQL: TPC-H Q21 - Suppliers Who Kept Orders Waiting.
    Description: For each supplier in the given nation, count orders of status 'F' where the
                 supplier's lineitem was late, another supplier also shipped the order, and no
                 other supplier was late on that order.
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

    l1_orderkey_t = torch.as_tensor(l1["l_orderkey"].to_cupy(), dtype=torch.int64)
    l1_suppkey_t = torch.as_tensor(l1["l_suppkey"].to_cupy(), dtype=torch.int64)
    l1_late_t = torch.as_tensor(l1["late"].to_cupy(), dtype=torch.bool)
    supp_ids_t = torch.as_tensor(l1["supp_id"].to_cupy(), dtype=torch.int32)

    lo_orderkeys_t = torch.as_tensor(agg["l_orderkey"].to_cupy(), dtype=torch.int64)
    lo_distinct_supp_t = torch.as_tensor(agg["distinct_supp"].to_cupy(), dtype=torch.int32)
    lo_late_distinct_supp_t = torch.as_tensor(agg["late_distinct_supp"].to_cupy(), dtype=torch.int32)

    num_suppliers = len(supp_n)

    supp_idx_t, counts_t = _query_core(
        l1_orderkey_t,
        l1_suppkey_t,
        l1_late_t,
        supp_ids_t,
        lo_orderkeys_t,
        lo_distinct_supp_t,
        lo_late_distinct_supp_t,
        num_suppliers,
    )

    result = cudf.DataFrame({
        "s_name": supp_n["s_name"].iloc[supp_idx_t.cpu().numpy()[counts_t.cpu().numpy() > 0]].reset_index(drop=True),
        "numwait": cudf.Series(counts_t.cpu().numpy()[counts_t.cpu().numpy() > 0]),
    })
    result = result.sort_values(["numwait", "s_name"], ascending=[False, True]).head(100).reset_index(drop=True)
    return result
