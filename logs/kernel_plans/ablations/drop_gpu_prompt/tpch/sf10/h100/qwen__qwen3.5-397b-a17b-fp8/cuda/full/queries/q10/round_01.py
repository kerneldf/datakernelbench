import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include <thrust/reduce.h>
#include <thrust/transform.h>
#include <thrust/execution_policy.h>
#include <thrust/copy.h>
#include <algorithm>

std::vector<torch::Tensor> q10_aggregate(
    torch::Tensor keys,
    torch::Tensor prices,
    torch::Tensor discounts,
    int64_t top_n
) {
    TORCH_CHECK(keys.is_cuda(), "keys must be CUDA");
    TORCH_CHECK(prices.is_cuda(), "prices must be CUDA");
    TORCH_CHECK(discounts.is_cuda(), "discounts must be CUDA");
    TORCH_CHECK(keys.scalar_type() == torch::kInt64, "keys must be int64");
    TORCH_CHECK(prices.scalar_type() == torch::kFloat64, "prices must be float64");
    TORCH_CHECK(discounts.scalar_type() == torch::kFloat64, "discounts must be float64");

    keys = keys.contiguous();
    prices = prices.contiguous();
    discounts = discounts.contiguous();

    int64_t n = keys.numel();
    if (n == 0) {
        return {
            torch::empty({0}, keys.options()),
            torch::empty({0}, prices.options())
        };
    }

    auto stream = at::cuda::getCurrentCUDAStream();
    auto exec_policy = thrust::cuda::par.on(stream);

    auto* k_ptr = keys.data_ptr<int64_t>();
    auto* p_ptr = prices.data_ptr<double>();
    auto* d_ptr = discounts.data_ptr<double>();

    // Temp buffers
    thrust::device_vector<double> d_revenue(n);
    thrust::device_vector<int64_t> d_keys(n);
    thrust::device_vector<double> d_sums(n);

    // Copy keys
    thrust::copy(exec_policy, k_ptr, k_ptr + n, d_keys.begin());

    // Transform revenue = price * (1 - discount)
    thrust::transform(exec_policy, p_ptr, p_ptr + n, d_ptr, d_revenue.begin(),
        [] __device__ (double p, double d) { return p * (1.0 - d); }
    );

    // Sort by key (c_custkey)
    thrust::sort_by_key(exec_policy, d_keys.begin(), d_keys.end(), d_revenue.begin());

    // Reduce by key (sum revenue)
    auto new_end = thrust::reduce_by_key(
        exec_policy,
        d_keys.begin(), d_keys.end(),
        d_revenue.begin(),
        d_keys.begin(),
        d_sums.begin()
    );

    int64_t num_unique = new_end.first - d_keys.begin();

    if (num_unique == 0) {
        return {
            torch::empty({0}, keys.options()),
            torch::empty({0}, prices.options())
        };
    }

    // Sort by revenue descending to get top N
    // We sort the unique range
    auto keys_begin = d_keys.begin();
    auto sums_begin = d_sums.begin();

    thrust::sort_by_key(
        exec_policy,
        sums_begin, sums_begin + num_unique,
        keys_begin,
        thrust::greater<double>()
    );

    int64_t out_count = std::min(num_unique, top_n);

    auto out_keys = torch::empty({out_count}, keys.options());
    auto out_revenue = torch::empty({out_count}, prices.options());

    thrust::copy(exec_policy, keys_begin, keys_begin + out_count, out_keys.data_ptr<int64_t>());
    thrust::copy(exec_policy, sums_begin, sums_begin + out_count, out_revenue.data_ptr<double>());

    return {out_keys, out_revenue};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q10_aggregate", &q10_aggregate, "TPC-H Q10 Aggregation (CUDA)");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q10_cuda_")
    cu_path = os.path.join(tmpdir, "_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    
    # H100 is sm_90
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
    top_n: int = 20,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Calls the CUDA extension to perform fused revenue calculation, 
    group-by sum, and top-k selection.
    """
    out = _EXT.q10_aggregate(c_custkey, l_extendedprice, l_discount, top_n)
    return out[0], out[1]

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
    Description: TPC-H Q10 - Returned item reporting. 
                 Uses cuDF for joins and string handling.
                 Uses fused CUDA kernel (Thrust) for numeric aggregation and top-k selection
                 to minimize memory passes and maximize throughput on H100.
    Params:
        orderdate_lo (str): inclusive lower bound for o_orderdate.
        orderdate_hi (str): exclusive upper bound for o_orderdate.
        returnflag_val (str): lineitem return flag filter.
        top_n (int): number of top customers to return.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]
    df_nation = tables["nation"]

    lo_days = int(pd.to_datetime(orderdate_lo).timestamp() // 86400)
    hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)

    # Filter orders by date
    o_days = (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")
    orders_f = df_orders[(o_days >= lo_days) & (o_days < hi_days)][["o_orderkey", "o_custkey"]]

    # Filter lineitem by returnflag
    lineitem_f = df_lineitem[df_lineitem["l_returnflag"] == returnflag_val][
        ["l_orderkey", "l_extendedprice", "l_discount"]
    ]

    # Join lineitem with orders
    lo = lineitem_f.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")

    # Join with customer (get keys and numeric cols needed for agg + customer details)
    # We need c_custkey for agg, and c_nationkey for later join.
    # We can fetch all customer cols now or later. Fetching minimal now reduces memory bandwidth to CUDA.
    # But cuDF join is fast. Let's fetch minimal for CUDA path.
    loc = lo.merge(
        df_customer[["c_custkey", "c_nationkey"]], 
        left_on="o_custkey", 
        right_on="c_custkey"
    )

    # Prepare tensors for CUDA
    # Ensure contiguous and correct dtype
    custkey_t = torch.as_tensor(loc["c_custkey"].to_cupy(), dtype=torch.int64)
    price_t = torch.as_tensor(loc["l_extendedprice"].to_cupy(), dtype=torch.float64)
    discount_t = torch.as_tensor(loc["l_discount"].to_cupy(), dtype=torch.float64)

    # CUDA Aggregation + Top-K
    top_keys, top_rev = _query_core(custkey_t, price_t, discount_t, top_n)

    # Build result DataFrame from Top-K
    agg_df = cudf.DataFrame({
        "c_custkey": top_keys,
        "revenue": top_rev,
    })

    # Join back with customer to get descriptive cols (c_name, c_acctbal, etc.)
    # Since agg_df is small (20 rows), this join is negligible.
    cust_cols = df_customer[["c_custkey", "c_name", "c_acctbal", "c_phone", "c_address", "c_comment", "c_nationkey"]]
    agg_df = agg_df.merge(cust_cols, on="c_custkey")

    # Join with nation
    agg_df = agg_df.merge(df_nation[["n_nationkey", "n_name"]], left_on="c_nationkey", right_on="n_nationkey")

    # Order by revenue DESC (already sorted by CUDA, but ensure stability/correctness if needed)
    # CUDA sorted it, but cuDF merge might shuffle? No, merge preserves order of left frame in cudf usually?
    # Safer to sort explicitly to match reference semantics exactly.
    agg_df = agg_df.sort_values("revenue", ascending=False).head(int(top_n))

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
