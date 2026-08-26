import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>

#define BLOCK_SIZE 1024

__global__ void q21_kernel(
    const uint8_t* __restrict__ late_ptr,
    const int32_t* __restrict__ distinct_ptr,
    const int32_t* __restrict__ late_distinct_ptr,
    const int32_t* __restrict__ supp_id_ptr,
    unsigned long long* __restrict__ counts_ptr,
    int64_t n_elements
) {
    int64_t idx = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * (int64_t)blockDim.x;

    for (int64_t i = idx; i < n_elements; i += stride) {
        uint8_t is_late = late_ptr[i];
        if (is_late) {
            int32_t d = distinct_ptr[i];
            int32_t ld = late_distinct_ptr[i];
            
            // Condition: late AND exists_other (distinct>=2) AND not_exists_other_late (late_distinct<=1)
            if (d >= 2 && ld <= 1) {
                int32_t sid = supp_id_ptr[i];
                atomicAdd(&counts_ptr[sid], 1ULL);
            }
        }
    }
}

torch::Tensor q21_launcher(
    torch::Tensor late,
    torch::Tensor distinct,
    torch::Tensor late_distinct,
    torch::Tensor supp_id,
    int64_t num_suppliers
) {
    TORCH_CHECK(late.is_cuda(), "late must be CUDA");
    TORCH_CHECK(distinct.is_cuda(), "distinct must be CUDA");
    TORCH_CHECK(late_distinct.is_cuda(), "late_distinct must be CUDA");
    TORCH_CHECK(supp_id.is_cuda(), "supp_id must be CUDA");
    
    TORCH_CHECK(late.scalar_type() == torch::kUInt8 || late.scalar_type() == torch::kBool, "late type mismatch");
    TORCH_CHECK(distinct.scalar_type() == torch::kInt32, "distinct type mismatch");
    TORCH_CHECK(late_distinct.scalar_type() == torch::kInt32, "late_distinct type mismatch");
    TORCH_CHECK(supp_id.scalar_type() == torch::kInt32, "supp_id type mismatch");

    late = late.contiguous();
    distinct = distinct.contiguous();
    late_distinct = late_distinct.contiguous();
    supp_id = supp_id.contiguous();

    int64_t n = late.numel();
    auto counts = torch::zeros({num_suppliers}, torch::TensorOptions().dtype(torch::kInt64).device(late.device()));
    
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    if (blocks > 65535) blocks = 65535; 
    if (blocks == 0) blocks = 1;
    
    q21_kernel<<<blocks, BLOCK_SIZE, 0, at::cuda::getCurrentCUDAStream()>>>(
        (const uint8_t*)late.data_ptr(),
        distinct.data_ptr<int32_t>(),
        late_distinct.data_ptr<int32_t>(),
        supp_id.data_ptr<int32_t>(),
        (unsigned long long*)counts.data_ptr<int64_t>(),
        n
    );
    
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "CUDA kernel launch error");
    
    return counts;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q21_launcher", &q21_launcher, "TPC-H Q21 Core (CUDA)");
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
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )

_EXT = _load_cuda()

def _query_core(
    l1_late: torch.Tensor,
    l1_distinct_supp: torch.Tensor,
    l1_late_distinct_supp: torch.Tensor,
    l1_supp_id: torch.Tensor,
    num_suppliers: int,
) -> torch.Tensor:
    """
    CUDA-accelerated core logic for Q21.
    Fuses filter, condition check, and scatter-add into one kernel.
    """
    if l1_late.dtype == torch.bool:
        l1_late = l1_late.to(torch.uint8)
        
    return _EXT.q21_launcher(
        l1_late,
        l1_distinct_supp,
        l1_late_distinct_supp,
        l1_supp_id,
        num_suppliers
    )

def run_query(tables: dict[str, cudf.DataFrame], nation_name: str = "SAUDI ARABIA", orderstatus: str = "F") -> cudf.DataFrame:
    """
    SQL: TPC-H Q21 - Suppliers Who Kept Orders Waiting.
    Description: 
      For each supplier in the given nation, count orders of status 'F' where the
      supplier's lineitem was late, another supplier also shipped the order, and no
      other supplier was late on that order.
      
      Optimizations:
      1. Minimize cuDF merges - use torch.searchsorted for aggregate lookup (faster than hash join)
      2. CUDA kernel fuses filter + condition + count in one pass
      3. Sort by supp_id before GPU transfer to reduce atomic contention
      4. Avoid intermediate DataFrame operations where possible
    Params:
      nation_name (str): nation name filter.
      orderstatus (str): order status filter.
    """
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_nation = tables["nation"]

    # 1. Filter Nation -> Suppliers (minimal cuDF ops)
    nation_mask = df_nation["n_name"] == nation_name
    nation_keys = df_nation.loc[nation_mask, "n_nationkey"]
    
    supp_mask = df_supplier["s_nationkey"].isin(nation_keys)
    supp_n = df_supplier.loc[supp_mask, ["s_suppkey", "s_name"]].sort_values("s_name").reset_index(drop=True)
    supp_n["supp_id"] = cudf.Series(range(len(supp_n)), dtype="int32")
    
    # Create suppkey -> supp_id mapping as cudf for merge
    supp_map = supp_n[["s_suppkey", "supp_id"]]

    # 2. Filter Orders by status
    orders_mask = df_orders["o_orderstatus"] == orderstatus
    orders_keys = df_orders.loc[orders_mask, "o_orderkey"]

    # 3. Build l1: lineitem filtered by supplier nation and order status
    # Use merge for supplier filter (needed for supp_id)
    l1 = df_lineitem[["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]].merge(
        supp_map, left_on="l_suppkey", right_on="s_suppkey", how="inner"
    )
    # Filter by order status using isin (faster than merge for this case)
    l1 = l1[l1["l_orderkey"].isin(orders_keys)]
    l1["late"] = (l1["l_receiptdate"] > l1["l_commitdate"]).astype("bool")

    # 4. Compute aggregates on FULL lineitem (restricted to orders_f)
    # This must include ALL lineitems for orders with status F, not just l1
    li_all = df_lineitem[["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]]
    li_all = li_all[li_all["l_orderkey"].isin(orders_keys)]
    li_all["late"] = (li_all["l_receiptdate"] > li_all["l_commitdate"]).astype("int8")

    # distinct suppliers per orderkey
    distinct_supp = (
        li_all[["l_orderkey", "l_suppkey"]]
        .drop_duplicates()
        .groupby("l_orderkey", sort=True)
        .size()
        .reset_index()
    )
    distinct_supp.columns = ["l_orderkey", "distinct_supp"]

    # distinct late suppliers per orderkey
    late_rows = li_all[li_all["late"] == 1][["l_orderkey", "l_suppkey"]].drop_duplicates()
    late_distinct = late_rows.groupby("l_orderkey", sort=True).size().reset_index()
    late_distinct.columns = ["l_orderkey", "late_distinct_supp"]

    # Merge aggregates - keep sorted by l_orderkey for searchsorted
    agg = distinct_supp.merge(late_distinct, on="l_orderkey", how="left")
    agg["late_distinct_supp"] = agg["late_distinct_supp"].fillna(0).astype("int32")
    agg["distinct_supp"] = agg["distinct_supp"].astype("int32")
    agg = agg.sort_values("l_orderkey").reset_index(drop=True)

    # 5. Transfer to GPU - use searchsorted instead of merge
    l1 = l1.sort_values("l_orderkey").reset_index(drop=True)
    
    l1_orderkey_t = torch.as_tensor(l1["l_orderkey"].to_cupy(), dtype=torch.int64)
    l1_late_t = torch.as_tensor(l1["late"].to_cupy(), dtype=torch.bool)
    l1_supp_id_t = torch.as_tensor(l1["supp_id"].to_cupy(), dtype=torch.int32)

    lo_orderkeys_t = torch.as_tensor(agg["l_orderkey"].to_cupy(), dtype=torch.int64)
    lo_distinct_t = torch.as_tensor(agg["distinct_supp"].to_cupy(), dtype=torch.int32)
    lo_late_distinct_t = torch.as_tensor(agg["late_distinct_supp"].to_cupy(), dtype=torch.int32)

    # 6. Lookup aggregates using searchsorted (faster than cuDF merge)
    idx = torch.searchsorted(lo_orderkeys_t, l1_orderkey_t)
    l1_distinct_t = lo_distinct_t[idx]
    l1_late_distinct_t = lo_late_distinct_t[idx]

    # 7. Sort by supp_id for coalesced atomics
    sort_idx = torch.argsort(l1_supp_id_t)
    l1_late_t = l1_late_t[sort_idx]
    l1_distinct_t = l1_distinct_t[sort_idx]
    l1_late_distinct_t = l1_late_distinct_t[sort_idx]
    l1_supp_id_t = l1_supp_id_t[sort_idx]

    num_suppliers = len(supp_n)

    # 8. Launch CUDA Kernel
    counts_t = _query_core(
        l1_late_t,
        l1_distinct_t,
        l1_late_distinct_t,
        l1_supp_id_t,
        num_suppliers,
    )

    # 9. Post-process
    counts_cpu = counts_t.cpu()
    mask = counts_cpu > 0
    valid_ids = torch.arange(num_suppliers)[mask]
    valid_counts = counts_cpu[mask]
    
    result_names = supp_n["s_name"].iloc[valid_ids.numpy()].reset_index(drop=True)
    
    result = cudf.DataFrame({
        "s_name": result_names,
        "numwait": valid_counts.numpy(),
    })
    
    result = result.sort_values(["numwait", "s_name"], ascending=[False, True]).head(100).reset_index(drop=True)
    
    return result
