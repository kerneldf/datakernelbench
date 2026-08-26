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
        // Load values (coalesced access due to sorting by supp_id in host)
        uint8_t is_late = late_ptr[i];
        if (is_late) {
            int32_t d = distinct_ptr[i];
            int32_t ld = late_distinct_ptr[i];
            
            // Condition: 
            // 1. l1 is late (checked above)
            // 2. exists_other: distinct_supp >= 2
            // 3. not_exists_other_late: late_distinct_supp <= 1 
            //    (since l1 is late, total late=1 means only l1 is late)
            if (d >= 2 && ld <= 1) {
                int32_t sid = supp_id_ptr[i];
                // Atomic increment - use unsigned long long for atomicAdd compatibility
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
    // Use int64 tensor but cast to unsigned long long* for atomicAdd
    auto counts = torch::zeros({num_suppliers}, torch::TensorOptions().dtype(torch::kInt64).device(late.device()));
    
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    // Cap blocks to avoid launch overhead on small data, grid-stride loop handles the rest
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
    
    # Target H100 (sm_90)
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
    Expects inputs to be contiguous CUDA tensors.
    """
    # Ensure bool is treated as uint8 for kernel compatibility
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
      1. cuDF performs joins and aggregations (hash-based, efficient).
      2. cuDF sorts candidate rows by supplier ID to coalesce atomic updates in CUDA.
      3. CUDA kernel fuses condition check and counting (filter + scatter-add) in one pass.
      4. Avoids intermediate torch tensor materialization for masks/lookups (replaces searchsorted).
    Params:
      nation_name (str): nation name filter.
      orderstatus (str): order status filter.
    """
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_nation = tables["nation"]

    # 1. Filter Nation -> Suppliers
    # Keep s_suppkey, s_name. Create dense supp_id.
    nation_f = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supp_n = df_supplier.merge(nation_f, left_on="s_nationkey", right_on="n_nationkey")
    supp_n = supp_n[["s_suppkey", "s_name"]].sort_values("s_name").reset_index(drop=True)
    supp_n["supp_id"] = cudf.Series(range(len(supp_n)), dtype="int32")
    
    # Map for later join
    supp_map = supp_n[["s_suppkey", "supp_id"]]

    # 2. Filter Orders
    orders_f = df_orders[df_orders["o_orderstatus"] == orderstatus][["o_orderkey"]]

    # 3. Compute Aggregates on Full Lineitem (restricted to orders_f)
    # Join lineitem with orders_f to restrict to status 'F'
    li_all = df_lineitem[["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]].merge(
        orders_f, left_on="l_orderkey", right_on="o_orderkey"
    )
    # late flag
    li_all["late"] = (li_all["l_receiptdate"] > li_all["l_commitdate"]).astype("int8")

    # distinct suppliers per orderkey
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

    # Merge aggregates
    agg = distinct_supp.merge(late_distinct, on="l_orderkey", how="left")
    agg["late_distinct_supp"] = agg["late_distinct_supp"].fillna(0).astype("int32")
    agg["distinct_supp"] = agg["distinct_supp"].astype("int32")
    # agg is keyed by l_orderkey

    # 4. Build l1 rows (Candidate Lineitems)
    # Join lineitem + suppliers (nation) + orders (status)
    l1 = df_lineitem[["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]].merge(
        supp_map, left_on="l_suppkey", right_on="s_suppkey"
    )
    l1 = l1.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")
    l1["late"] = (l1["l_receiptdate"] > l1["l_commitdate"]).astype("bool")

    # 5. Merge l1 with Aggregates (Lookup)
    # This replaces torch.searchsorted. cuDF hash join is efficient.
    l1 = l1.merge(agg, on="l_orderkey", how="inner")
    
    # 6. Optimization: Sort by supp_id before GPU transfer
    # This ensures warps process same supplier IDs, reducing atomic contention on counts[]
    l1 = l1.sort_values("supp_id").reset_index(drop=True)

    # 7. Transfer to GPU Tensors
    l1_late_t = torch.as_tensor(l1["late"].to_cupy(), dtype=torch.bool)
    l1_distinct_t = torch.as_tensor(l1["distinct_supp"].to_cupy(), dtype=torch.int32)
    l1_late_distinct_t = torch.as_tensor(l1["late_distinct_supp"].to_cupy(), dtype=torch.int32)
    l1_supp_id_t = torch.as_tensor(l1["supp_id"].to_cupy(), dtype=torch.int32)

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
    # Filter suppliers with count > 0
    counts_cpu = counts_t.cpu()
    mask = counts_cpu > 0
    valid_ids = torch.arange(num_suppliers)[mask]
    valid_counts = counts_cpu[mask]
    
    # Map back to s_name using valid_ids
    # supp_n is indexed by supp_id (0..N-1)
    result_names = supp_n["s_name"].iloc[valid_ids.numpy()].reset_index(drop=True)
    
    result = cudf.DataFrame({
        "s_name": result_names,
        "numwait": valid_counts.numpy(),
    })
    
    # Sort and Limit
    result = result.sort_values(["numwait", "s_name"], ascending=[False, True]).head(100).reset_index(drop=True)
    
    return result
