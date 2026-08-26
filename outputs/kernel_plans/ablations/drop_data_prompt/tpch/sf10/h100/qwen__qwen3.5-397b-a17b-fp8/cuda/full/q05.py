import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 1024
#define MAX_NATIONS 64
#define NUM_BLOCKS 256

__global__ void q5_aggregate_kernel(
    const int64_t* __restrict__ nation_ids,
    const double* __restrict__ extendedprice,
    const double* __restrict__ discount,
    double* __restrict__ out_revenue,
    int64_t n_elements,
    int64_t num_nations
) {
    __shared__ double block_sums[MAX_NATIONS];
    
    // Initialize shared memory
    for (int i = threadIdx.x; i < num_nations; i += blockDim.x) {
        block_sums[i] = 0.0;
    }
    __syncthreads();
    
    // Per-thread register accumulators
    double thread_sums[MAX_NATIONS];
    #pragma unroll
    for (int i = 0; i < MAX_NATIONS; i++) {
        thread_sums[i] = 0.0;
    }
    
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = blockDim.x * NUM_BLOCKS;
    
    // Each thread processes multiple elements, accumulate in registers
    for (int64_t i = idx; i < n_elements; i += stride) {
        int64_t nid = nation_ids[i];
        if (nid >= 0 && nid < num_nations) {
            double rev = extendedprice[i] * (1.0 - discount[i]);
            thread_sums[nid] += rev;
        }
    }
    
    // Add thread sums to shared memory
    for (int i = 0; i < num_nations; i++) {
        atomicAdd(&block_sums[i], thread_sums[i]);
    }
    __syncthreads();
    
    // Block reduction: thread 0 writes to global output
    if (threadIdx.x == 0) {
        for (int64_t i = 0; i < num_nations; i++) {
            atomicAdd(&out_revenue[i], block_sums[i]);
        }
    }
}

std::vector<at::Tensor> q5_launcher(
    at::Tensor nation_ids,
    at::Tensor extendedprice,
    at::Tensor discount,
    int64_t num_nations
) {
    TORCH_CHECK(nation_ids.scalar_type() == at::kLong, "nation_ids must be int64");
    TORCH_CHECK(extendedprice.scalar_type() == at::kDouble, "extendedprice must be float64");
    TORCH_CHECK(discount.scalar_type() == at::kDouble, "discount must be float64");
    TORCH_CHECK(num_nations <= MAX_NATIONS, "num_nations exceeds MAX_NATIONS");
    TORCH_CHECK(num_nations > 0, "num_nations must be positive");
    
    if (!nation_ids.is_cuda()) nation_ids = nation_ids.cuda();
    if (!extendedprice.is_cuda()) extendedprice = extendedprice.cuda();
    if (!discount.is_cuda()) discount = discount.cuda();
    
    nation_ids = nation_ids.contiguous();
    extendedprice = extendedprice.contiguous();
    discount = discount.contiguous();
    
    int64_t n = nation_ids.numel();
    TORCH_CHECK(extendedprice.numel() == n, "extendedprice length mismatch");
    TORCH_CHECK(discount.numel() == n, "discount length mismatch");
    
    auto out = at::zeros({num_nations}, extendedprice.options());
    
    q5_aggregate_kernel<<<NUM_BLOCKS, BLOCK_SIZE>>>(
        nation_ids.data_ptr<int64_t>(),
        extendedprice.data_ptr<double>(),
        discount.data_ptr<double>(),
        out.data_ptr<double>(),
        n,
        num_nations
    );
    
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "CUDA kernel launch error: ", cudaGetErrorString(err));
    
    return {out};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q5_launcher", &q5_launcher, "TPC-H Q5 grouped aggregation (CUDA)");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q5_cuda_")
    cu_path = os.path.join(tmpdir, "_q5_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q5_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()

def _query_core(
    nation_id: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    num_nations: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    CUDA-accelerated grouped aggregation for TPC-H Q5.
    
    GPU Path: Fused kernel computes revenue = extendedprice * (1 - discount)
              and aggregates by nation_id in a single pass with register-level
              accumulation and shared memory block reduction.
    
    Why faster: Single kernel pass fuses projection + aggregation, reducing
                HBM traffic. Register accumulation minimizes global atomics
                from O(rows) to O(blocks * nations).
    
    Args:
        nation_id: int64 tensor of nation indices [n_rows]
        l_extendedprice: float64 tensor [n_rows]
        l_discount: float64 tensor [n_rows]
        num_nations: number of distinct nations in the region
    
    Returns:
        Tuple of (sorted_nation_ids, sorted_revenues) in descending revenue order
    """
    # Call CUDA kernel for fused project + grouped sum
    out = _EXT.q5_launcher(
        nation_id.contiguous(),
        l_extendedprice.contiguous(),
        l_discount.contiguous(),
        num_nations
    )[0]
    
    # Sort by revenue descending
    order = torch.argsort(out, descending=True)
    nation_ids = torch.arange(num_nations, dtype=torch.int64, device=out.device)
    
    return nation_ids[order], out[order]

def run_query(
    tables: dict[str, cudf.DataFrame],
    region_name: str = "ASIA",
    orderdate_lo: str = "1994-01-01",
    orderdate_hi: str = "1995-01-01",
) -> cudf.DataFrame:
    """
    SQL: SELECT n_name, sum(l_extendedprice * (1 - l_discount)) AS revenue
         FROM customer, orders, lineitem, supplier, nation, region
         WHERE c_custkey = o_custkey AND l_orderkey = o_orderkey
           AND l_suppkey = s_suppkey AND c_nationkey = s_nationkey
           AND s_nationkey = n_nationkey AND n_regionkey = r_regionkey
           AND r_name = 'ASIA'
           AND o_orderdate >= DATE '1994-01-01'
           AND o_orderdate <  DATE '1995-01-01'
         GROUP BY n_name ORDER BY revenue DESC;
    
    Description: TPC-H Q5 — Local supplier volume for a region over one year.
                 cuDF handles multi-table joins and string/date filtering.
                 CUDA kernel performs fused projection + grouped aggregation
                 with register-level accumulation to minimize global atomics.
    
    Params:
      region_name (str): region to filter on (default: "ASIA").
      orderdate_lo (str): inclusive lower bound on order date (default: "1994-01-01").
      orderdate_hi (str): exclusive upper bound on order date (default: "1995-01-01").
    
    Returns:
      cudf.DataFrame with columns: n_name, revenue (sorted by revenue DESC)
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]
    df_region = tables["region"]

    lo_days = int(pd.to_datetime(orderdate_lo).timestamp() // 86400)
    hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)

    # Filter region
    region_f = df_region[df_region["r_name"] == region_name]
    # Nation within region
    nation_f = df_nation.merge(region_f[["r_regionkey"]], left_on="n_regionkey", right_on="r_regionkey")

    # Orders filtered by date
    orders_f = df_orders.copy()
    orders_f["o_orderdate_days"] = (orders_f["o_orderdate"].astype("int64") // 86400).astype("int32")
    orders_f = orders_f[
        (orders_f["o_orderdate_days"] >= lo_days)
        & (orders_f["o_orderdate_days"] < hi_days)
    ]

    # Join customer with orders on custkey
    co = df_customer[["c_custkey", "c_nationkey"]].merge(
        orders_f[["o_orderkey", "o_custkey"]], left_on="c_custkey", right_on="o_custkey"
    )

    # Join with lineitem on orderkey
    col = co.merge(
        df_lineitem[["l_orderkey", "l_suppkey", "l_extendedprice", "l_discount"]],
        left_on="o_orderkey", right_on="l_orderkey",
    )

    # Join with supplier on suppkey AND c_nationkey = s_nationkey
    cols = col.merge(
        df_supplier[["s_suppkey", "s_nationkey"]],
        left_on="l_suppkey", right_on="s_suppkey",
    )
    cols = cols[cols["c_nationkey"] == cols["s_nationkey"]]

    # Join with filtered nation on s_nationkey = n_nationkey
    final_df = cols.merge(
        nation_f[["n_nationkey", "n_name"]],
        left_on="s_nationkey", right_on="n_nationkey",
    )

    # Build nation_id mapping from distinct nations in filter
    nations_unique = nation_f[["n_nationkey", "n_name"]].drop_duplicates().sort_values("n_nationkey").reset_index(drop=True)
    nations_unique["nation_id"] = cudf.Series(range(len(nations_unique)), dtype="int64")

    final_df = final_df.merge(nations_unique[["n_nationkey", "nation_id"]], on="n_nationkey")

    num_nations = int(len(nations_unique))

    nation_ids_t, revenue_t = _query_core(
        torch.as_tensor(final_df["nation_id"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(final_df["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(final_df["l_discount"].to_cupy(), dtype=torch.float64),
        num_nations,
    )

    # Map back nation_id to n_name
    result_ids = cudf.Series(nation_ids_t, dtype="int64")
    result_rev = cudf.Series(revenue_t, dtype="float64")
    result = cudf.DataFrame({"nation_id": result_ids, "revenue": result_rev})
    result = result.merge(nations_unique[["nation_id", "n_name"]], on="nation_id")
    result = result.sort_values("revenue", ascending=False).reset_index(drop=True)

    return cudf.DataFrame({
        "n_name": result["n_name"],
        "revenue": result["revenue"],
    })
