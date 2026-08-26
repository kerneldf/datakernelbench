import os
import tempfile
import torch
from torch.utils.cpp_extension import load
import cudf
import pandas as pd

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include <thrust/reduce.h>
#include <thrust/functional.h>

std::tuple<torch::Tensor, torch::Tensor> query_core_cuda(
    torch::Tensor c_custkey,
    torch::Tensor l_extendedprice,
    torch::Tensor l_discount) {
    
    TORCH_CHECK(c_custkey.scalar_type() == torch::kInt64, "c_custkey must be int64");
    TORCH_CHECK(l_extendedprice.scalar_type() == torch::kFloat64, "l_extendedprice must be float64");
    TORCH_CHECK(l_discount.scalar_type() == torch::kFloat64, "l_discount must be float64");

    // Ensure tensors are on CUDA and contiguous
    if (!c_custkey.is_cuda()) c_custkey = c_custkey.cuda();
    if (!l_extendedprice.is_cuda()) l_extendedprice = l_extendedprice.cuda();
    if (!l_discount.is_cuda()) l_discount = l_discount.cuda();
    c_custkey = c_custkey.contiguous();
    l_extendedprice = l_extendedprice.contiguous();
    l_discount = l_discount.contiguous();

    // Compute revenue = price * (1 - discount)
    auto rev = l_extendedprice * (1.0 - l_discount); // returns a new tensor on same device

    // Get number of elements
    int64_t n = c_custkey.numel();

    // Wrap raw pointers as thrust device_ptr for sorting and reduction
    thrust::device_ptr<int64_t> keys_ptr(c_custkey.data_ptr<int64_t>());
    thrust::device_ptr<double> rev_ptr(rev.data_ptr<double>());

    // Sort keys and revenue by keys (keys sorted ascending)
    thrust::sort_by_key(keys_ptr, keys_ptr + n, rev_ptr);

    // Reduce by key: sum revenue for each unique customer key
    // Allocate temporary storage (max possible size = n)
    thrust::device_vector<int64_t> out_keys(n);
    thrust::device_vector<double> out_rev(n);
    auto new_end = thrust::reduce_by_key(
        keys_ptr, keys_ptr + n,
        rev_ptr,
        out_keys.begin(),
        out_rev.begin(),
        thrust::equal_to<int64_t>(),
        thrust::plus<double>()
    );

    int64_t unique_count = static_cast<int64_t>(new_end.first - out_keys.begin());

    // Create output tensors with exact size
    auto unique_keys_out = at::empty({unique_count}, c_custkey.options());
    auto revenue_out = at::empty({unique_count}, rev.options());

    // Copy from device vectors to output tensors
    thrust::copy(out_keys.begin(), out_keys.begin() + unique_count, unique_keys_out.data_ptr<int64_t>());
    thrust::copy(out_rev.begin(), out_rev.begin() + unique_count, revenue_out.data_ptr<double>());

    return std::make_tuple(unique_keys_out, revenue_out);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("query_core_cuda", &query_core_cuda,
          "Group revenue by customer key using CUDA (sort + reduce_by_key)");
}
'''

def _load_cuda():
    # Create a stable temporary directory for the CUDA source and build
    tmpdir = tempfile.mkdtemp(prefix="q10_cuda_")
    cu_path = os.path.join(tmpdir, "_q10_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    # Load the extension; compile with -arch=sm_90 for NVIDIA H100 (Hopper)
    return load(
        name="q10_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

# Compile once at import time
_EXT = _load_cuda()


def _query_core(
    c_custkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    CUDA‑accelerated group‑by for TPC‑H Q10.
    Takes 1‑D tensors:
        c_custkey   – int64   (customer key)
        l_extendedprice – float64
        l_discount      – float64
    Returns (unique_keys, revenue) where revenue = sum(extendedprice*(1‑discount))
    per customer key.  Keys are sorted ascending to match reference order.
    """
    # Ensure inputs are on the GPU and contiguous
    if not c_custkey.is_cuda:
        c_custkey = c_custkey.cuda()
    if not l_extendedprice.is_cuda:
        l_extendedprice = l_extendedprice.cuda()
    if not l_discount.is_cuda:
        l_discount = l_discount.cuda()

    c_custkey = c_custkey.contiguous()
    l_extendedprice = l_extendedprice.contiguous()
    l_discount = l_discount.contiguous()

    # Call the CUDA/Thrust implementation
    unique_keys, revenue = _EXT.query_core_cuda(c_custkey, l_extendedprice, l_discount)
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

    # Convert dates to int32 epoch days (cf. shared constraints)
    lo_days = int(pd.to_datetime(orderdate_lo).timestamp() // 86400)
    hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)

    # Filter orders by date range
    o_days = (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")
    orders_f = df_orders[(o_days >= lo_days) & (o_days < hi_days)][["o_orderkey", "o_custkey"]]

    # Filter lineitem by return flag
    lineitem_f = df_lineitem[df_lineitem["l_returnflag"] == returnflag_val][
        ["l_orderkey", "l_extendedprice", "l_discount"]
    ]

    # Join lineitem with filtered orders
    lo = lineitem_f.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")

    # Join with customer
    loc = lo.merge(df_customer, left_on="o_custkey", right_on="c_custkey")

    # Aggregate revenue by customer key using CUDA (the hot path)
    custkey_t, revenue_t = _query_core(
        torch.as_tensor(loc["c_custkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(loc["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(loc["l_discount"].to_cupy(), dtype=torch.float64),
    )

    # Select top N customers by revenue
    k = min(int(top_n), revenue_t.shape[0])
    top_rev, top_idx = torch.topk(revenue_t, k)
    top_keys = custkey_t[top_idx]

    # Build a small DataFrame with the top keys and revenue
    agg_df = cudf.DataFrame({
        "c_custkey": top_keys,
        "revenue": top_rev,
    })

    # Join back to customer to obtain descriptive columns
    cust_cols = df_customer[["c_custkey", "c_name", "c_acctbal", "c_phone", "c_address", "c_comment", "c_nationkey"]]
    agg_df = agg_df.merge(cust_cols, on="c_custkey")

    # Join with nation to get nation name
    agg_df = agg_df.merge(df_nation[["n_nationkey", "n_name"]], left_on="c_nationkey", right_on="n_nationkey")

    # Order by revenue descending and keep only top N
    agg_df = agg_df.sort_values("revenue", ascending=False).head(int(top_n))

    # Produce final result with required column order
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
