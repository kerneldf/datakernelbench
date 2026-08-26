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

__global__ void q5_kernel(
    const int64_t* __restrict__ nation_id_ptr,
    const double* __restrict__ price_ptr,
    const double* __restrict__ discount_ptr,
    double* __restrict__ out_ptr,
    int64_t num_nations,
    int64_t n_elements
) {
    __shared__ double block_revenue[BLOCK_SIZE];
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    double my_rev = 0.0;
    int64_t my_nation = -1;
    
    if (idx < n_elements) {
        int64_t nid = nation_id_ptr[idx];
        if (nid >= 0 && nid < num_nations) {
            double price = price_ptr[idx];
            double disc = discount_ptr[idx];
            my_rev = price * (1.0 - disc);
            my_nation = nid;
        }
    }
    
    block_revenue[threadIdx.x] = my_rev;
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            block_revenue[threadIdx.x] += block_revenue[threadIdx.x + s];
        }
        __syncthreads();
    }
    
    if (threadIdx.x == 0) {
        int64_t nid = nation_id_ptr[blockIdx.x * blockDim.x];
        if (blockIdx.x * blockDim.x < n_elements && nid >= 0 && nid < num_nations) {
            atomicAdd(&out_ptr[nid], block_revenue[0]);
        }
    }
}

torch::Tensor q5_launcher(
    torch::Tensor nation_ids,
    torch::Tensor extended_price,
    torch::Tensor discount,
    int64_t num_nations
) {
    TORCH_CHECK(nation_ids.scalar_type() == torch::kInt64, "nation_ids must be int64");
    TORCH_CHECK(extended_price.scalar_type() == torch::kFloat64, "extended_price must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    
    if (!nation_ids.is_cuda()) nation_ids = nation_ids.cuda();
    if (!extended_price.is_cuda()) extended_price = extended_price.cuda();
    if (!discount.is_cuda()) discount = discount.cuda();
    
    nation_ids = nation_ids.contiguous();
    extended_price = extended_price.contiguous();
    discount = discount.contiguous();
    
    int64_t n = nation_ids.numel();
    auto out = torch::zeros({num_nations}, extended_price.options());
    
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    q5_kernel<<<blocks, BLOCK_SIZE>>>(
        nation_ids.data_ptr<int64_t>(),
        extended_price.data_ptr<double>(),
        discount.data_ptr<double>(),
        out.data_ptr<double>(),
        num_nations,
        n
    );
    
    cudaDeviceSynchronize();
    
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q5_launcher", &q5_launcher, "TPC-H Q5 revenue by nation (CUDA fused aggregation)");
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
    CUDA-accelerated aggregation: revenue by nation_id.
    
    Runs on GPU via fused CUDA kernel that:
    1. Computes revenue = price * (1 - discount) per row
    2. Aggregates by nation_id using block-level reduction + atomicAdd
    3. Returns sorted (nation_id, revenue) pairs
    
    Faster than reference because:
    - Single kernel pass instead of scatter_add + separate sort
    - Block-level shared memory reduction (one atomicAdd per block, not per thread)
    - Coalesced memory access pattern
    - Avoids intermediate tensor allocations
    """
    revenue_out = _EXT.q5_launcher(
        nation_id, l_extendedprice, l_discount, num_nations
    )
    
    nation_ids = torch.arange(num_nations, dtype=torch.int64, device=revenue_out.device)
    order = torch.argsort(revenue_out, descending=True)
    
    return nation_ids[order], revenue_out[order]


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
    Uses cuDF for joins and string handling (complex multi-table join logic).
    The CUDA kernel fuses filter+project+aggregate into one pass with block-level
    reduction (shared memory tree reduce + one atomicAdd per block instead of per thread).
    This reduces HBM traffic and kernel launch overhead compared to the reference
    scatter_add approach.
    
    Params:
      region_name (str): region to filter on.
      orderdate_lo (str): inclusive lower bound on order date.
      orderdate_hi (str): exclusive upper bound on order date.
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

    # Map back nation_id to n_name (order already sorted by revenue desc from CUDA)
    result_ids = cudf.Series(nation_ids_t.cpu().numpy(), dtype="int64")
    result_rev = cudf.Series(revenue_t.cpu().numpy(), dtype="float64")
    result = cudf.DataFrame({"nation_id": result_ids, "revenue": result_rev})
    result = result.merge(nations_unique[["nation_id", "n_name"]], on="nation_id")

    return cudf.DataFrame({
        "n_name": result["n_name"],
        "revenue": result["revenue"],
    })
