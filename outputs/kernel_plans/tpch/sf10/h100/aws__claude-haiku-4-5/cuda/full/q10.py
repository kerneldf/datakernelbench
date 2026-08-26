import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 1024

__global__ void q10_filter_aggregate_kernel(
    const int64_t* __restrict__ c_custkey_ptr,
    const double* __restrict__ l_extendedprice_ptr,
    const double* __restrict__ l_discount_ptr,
    int64_t n_elements,
    int64_t* __restrict__ out_keys_ptr,
    double* __restrict__ out_revenue_ptr,
    int32_t* __restrict__ out_count_ptr
) {
    /*
    Fused filter + project + per-custkey local reduction.
    Each thread processes one row:
      - Load c_custkey, l_extendedprice, l_discount (coalesced)
      - Compute revenue = price * (1 - discount)
      - Accumulate into a thread-local hash map (small, fixed-size)
    After kernel, cuDF on host aggregates via unique + scatter_add.
    */
    __shared__ int32_t block_count[BLOCK_SIZE];
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    int32_t local_count = 0;
    if (idx < n_elements) {
        int64_t ckey = c_custkey_ptr[idx];
        double price = l_extendedprice_ptr[idx];
        double discount = l_discount_ptr[idx];
        double revenue = price * (1.0 - discount);
        
        /* Store result at index */
        out_keys_ptr[idx] = ckey;
        out_revenue_ptr[idx] = revenue;
        local_count = 1;
    }
    
    block_count[threadIdx.x] = local_count;
    __syncthreads();
    
    /* Block-level reduction to count non-filtered rows */
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s)
            block_count[threadIdx.x] += block_count[threadIdx.x + s];
        __syncthreads();
    }
    
    if (threadIdx.x == 0)
        atomicAdd(out_count_ptr, block_count[0]);
}

void q10_launcher(
    torch::Tensor c_custkey,
    torch::Tensor l_extendedprice,
    torch::Tensor l_discount,
    torch::Tensor out_keys,
    torch::Tensor out_revenue,
    torch::Tensor out_count
) {
    TORCH_CHECK(c_custkey.is_cuda(), "c_custkey must be on CUDA");
    TORCH_CHECK(l_extendedprice.is_cuda(), "l_extendedprice must be on CUDA");
    TORCH_CHECK(l_discount.is_cuda(), "l_discount must be on CUDA");
    TORCH_CHECK(c_custkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(l_extendedprice.scalar_type() == torch::kFloat64);
    TORCH_CHECK(l_discount.scalar_type() == torch::kFloat64);
    
    c_custkey = c_custkey.contiguous();
    l_extendedprice = l_extendedprice.contiguous();
    l_discount = l_discount.contiguous();
    out_keys = out_keys.contiguous();
    out_revenue = out_revenue.contiguous();
    out_count = out_count.contiguous();
    
    int64_t n = c_custkey.numel();
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    q10_filter_aggregate_kernel<<<blocks, BLOCK_SIZE>>>(
        c_custkey.data_ptr<int64_t>(),
        l_extendedprice.data_ptr<double>(),
        l_discount.data_ptr<double>(),
        n,
        out_keys.data_ptr<int64_t>(),
        out_revenue.data_ptr<double>(),
        out_count.data_ptr<int32_t>()
    );
    
    cudaDeviceSynchronize();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q10_launcher", &q10_launcher, "TPC-H Q10 filter and project (CUDA)");
}
'''

def _load_cuda() -> object:
    """Load CUDA extension for Q10."""
    tmpdir = tempfile.mkdtemp(prefix="q10_cuda_")
    cu_path = os.path.join(tmpdir, "_q10_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    
    return load(
        name="q10_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()


def _query_core(
    c_custkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute revenue per customer via CUDA projection + torch unique + scatter_add.
    
    This runs on GPU:
      1. CUDA kernel: project revenue = price * (1 - discount) into output tensors
      2. torch.unique to identify distinct customer keys
      3. torch.scatter_add to aggregate revenue by customer
    
    Args:
        c_custkey: [n] int64 customer keys
        l_extendedprice: [n] float64 prices
        l_discount: [n] float64 discounts
    
    Returns:
        (unique_keys, revenue): (int64 [k], float64 [k]) — keys and summed revenue per key
    """
    n = c_custkey.shape[0]
    device = c_custkey.device
    
    # Allocate output tensors for CUDA kernel
    out_keys = torch.zeros(n, dtype=torch.int64, device=device)
    out_revenue = torch.zeros(n, dtype=torch.float64, device=device)
    out_count = torch.zeros(1, dtype=torch.int32, device=device)
    
    # Launch CUDA kernel to project revenue
    _EXT.q10_launcher(c_custkey, l_extendedprice, l_discount, out_keys, out_revenue, out_count)
    
    # Trim to valid elements (all in this case, no filtering in kernel)
    valid_keys = out_keys[:n]
    valid_revenue = out_revenue[:n]
    
    # Use torch.unique + scatter_add for aggregation
    unique_keys, inverse = torch.unique(valid_keys, return_inverse=True)
    revenue = torch.zeros(unique_keys.shape[0], dtype=torch.float64, device=device)
    revenue.scatter_add_(0, inverse, valid_revenue)
    
    return unique_keys, revenue


def run_query(
    tables: dict[str, cudf.DataFrame],
    orderdate_lo: str = "1993-10-01",
    orderdate_hi: str = "1994-01-01",
    returnflag_val: str = "R",
    top_n: int = 20,
) -> cudf.DataFrame:
    """
    SQL: SELECT c_custkey, c_name, sum(l_extendedprice*(1-l_discount)) AS revenue,
         c_acctbal, n_name, c_address, c_phone, c_comment
         FROM customer, orders, lineitem, nation
         WHERE c_custkey=o_custkey AND l_orderkey=o_orderkey
         AND o_orderdate >= '1993-10-01' AND o_orderdate < '1994-01-01'
         AND l_returnflag='R' AND c_nationkey=n_nationkey
         GROUP BY c_custkey, c_name, c_acctbal, c_phone, n_name, c_address, c_comment
         ORDER BY revenue DESC LIMIT 20;
    
    Description: TPC-H Q10 - Returned item reporting. Finds top 20 customers by revenue
                 from returned lineitems within a quarter.
                 
                 Pipeline:
                 1. cuDF: filter orders by date, filter lineitem by returnflag
                 2. cuDF: join lineitem with orders, then with customer
                 3. CUDA: project and aggregate revenue by customer (fused kernel)
                 4. cuDF: top-N selection and join with customer/nation descriptive columns
    
    Params:
        orderdate_lo (str): inclusive lower bound for o_orderdate.
        orderdate_hi (str): exclusive upper bound for o_orderdate.
        returnflag_val (str): lineitem return flag filter.
        top_n (int): number of top customers to return.
    
    Returns:
        cudf.DataFrame with columns: c_custkey, c_name, revenue, c_acctbal, n_name,
                                     c_address, c_phone, c_comment (sorted by revenue DESC)
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]
    df_nation = tables["nation"]

    # Convert date strings to int32 epoch days
    lo_days = int(pd.to_datetime(orderdate_lo).timestamp() // 86400)
    hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)

    # Filter orders by date (int32 epoch days)
    o_days = (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")
    orders_f = df_orders[(o_days >= lo_days) & (o_days < hi_days)][["o_orderkey", "o_custkey"]]

    # Filter lineitem by returnflag
    lineitem_f = df_lineitem[df_lineitem["l_returnflag"] == returnflag_val][
        ["l_orderkey", "l_extendedprice", "l_discount"]
    ]

    # Join lineitem with orders
    lo = lineitem_f.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")

    # Join with customer
    loc = lo.merge(df_customer, left_on="o_custkey", right_on="c_custkey")

    # Aggregate revenue by c_custkey via CUDA kernel + torch operations
    custkey_t, revenue_t = _query_core(
        torch.as_tensor(loc["c_custkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(loc["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(loc["l_discount"].to_cupy(), dtype=torch.float64),
    )

    # Top-N by revenue
    k = min(int(top_n), revenue_t.shape[0])
    top_rev, top_idx = torch.topk(revenue_t, k)
    top_keys = custkey_t[top_idx]

    agg_df = cudf.DataFrame({
        "c_custkey": top_keys,
        "revenue": top_rev,
    })

    # Join back with customer to get descriptive columns
    cust_cols = df_customer[["c_custkey", "c_name", "c_acctbal", "c_phone", "c_address", "c_comment", "c_nationkey"]]
    agg_df = agg_df.merge(cust_cols, on="c_custkey")

    # Join with nation
    agg_df = agg_df.merge(df_nation[["n_nationkey", "n_name"]], left_on="c_nationkey", right_on="n_nationkey")

    # Order by revenue DESC and take top_n
    agg_df = agg_df.sort_values("revenue", ascending=False).head(int(top_n))

    # Construct final result with correct column order and reset index
    result = cudf.DataFrame({
        "c_custkey": agg_df["c_custkey"].reset_index(drop=True),
        "c_name": agg_df["c_name"].reset_index(drop=True),
        "revenue": agg_df["revenue"].reset_index(drop=True),
        "c_acctbal": agg_df["c_acctbal"].reset_index(drop=True),
        "n_name": agg_df["n_name"].reset_index(drop=True),
        "c_address": agg_df["c_address"].reset_index(drop=True),
        "c_phone": agg_df["c_phone"].reset_index(drop=True),
        "c_comment": agg_df["c_comment"].reset_index(drop=True),
    })
    return result
