import os
import tempfile
import torch
import cudf
import cupy as cp
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define BLOCK_SIZE 512

__global__ void q10_revenue_kernel(
    const double* __restrict__ price_ptr,
    const double* __restrict__ discount_ptr,
    const int32_t* __restrict__ custidx_ptr,
    double* __restrict__ out_revenue,
    int64_t n_rows
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_rows) return;
    double rev = price_ptr[idx] * (1.0 - discount_ptr[idx]);
    int32_t cidx = custidx_ptr[idx];
    atomicAdd(&out_revenue[cidx], rev);
}

torch::Tensor q10_launcher(
    torch::Tensor price,
    torch::Tensor discount,
    torch::Tensor custidx,
    int64_t n_customers
) {
    TORCH_CHECK(price.scalar_type() == torch::kFloat64, "price must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(custidx.scalar_type() == torch::kInt32, "custidx must be int32");
    TORCH_CHECK(price.is_cuda(), "price must be on CUDA");
    TORCH_CHECK(discount.is_cuda(), "discount must be on CUDA");
    TORCH_CHECK(custidx.is_cuda(), "custidx must be on CUDA");

    price = price.contiguous();
    discount = discount.contiguous();
    custidx = custidx.contiguous();

    int64_t n_rows = price.numel();
    auto out = torch::zeros({n_customers},
        torch::TensorOptions().dtype(torch::kFloat64).device(price.device()));

    if (n_rows == 0) return out;

    int64_t blocks = (n_rows + BLOCK_SIZE - 1) / BLOCK_SIZE;
    q10_revenue_kernel<<<blocks, BLOCK_SIZE>>>(
        price.data_ptr<double>(),
        discount.data_ptr<double>(),
        custidx.data_ptr<int32_t>(),
        out.data_ptr<double>(),
        n_rows
    );
    cudaDeviceSynchronize();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q10_launcher", &q10_launcher,
          "TPC-H Q10: fused revenue aggregation per customer (CUDA)");
}
'''


def _load_cuda():
    """Compile the CUDA extension once at import time."""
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
    price_t: torch.Tensor,
    discount_t: torch.Tensor,
    custidx_t: torch.Tensor,
    n_customers: int,
) -> torch.Tensor:
    """
    Fused CUDA kernel: one pass over joined rows.
    Computes revenue = price*(1-discount) and atomicAdds into dense
    per-customer array indexed by remapped custidx in [0, n_customers).
    Returns float64 revenue tensor of shape [n_customers].
    Runs entirely on GPU; memory-bound, one HBM pass.
    """
    return _EXT.q10_launcher(price_t, discount_t, custidx_t, n_customers)


def run_query(
    tables: dict[str, cudf.DataFrame],
    orderdate_lo: str = "1993-10-01",
    orderdate_hi: str = "1994-01-01",
    returnflag_val: str = "R",
    top_n: int = 20,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT c_custkey, c_name,
               sum(l_extendedprice*(1-l_discount)) AS revenue,
               c_acctbal, n_name, c_address, c_phone, c_comment
        FROM customer, orders, lineitem, nation
        WHERE c_custkey=o_custkey AND l_orderkey=o_orderkey
          AND o_orderdate >= '1993-10-01' AND o_orderdate < '1994-01-01'
          AND l_returnflag='R'
          AND c_nationkey=n_nationkey
        GROUP BY c_custkey, c_name, c_acctbal, c_phone, n_name, c_address, c_comment
        ORDER BY revenue DESC
        LIMIT 20;

    Description:
        TPC-H Q10 — Returned item reporting.
        Pipeline:
          - cuDF: date filter on orders (int32 epoch-day), returnflag filter on lineitem,
            three-way join (lineitem x orders x customer), nation join.
          - CUDA hot path: one fused kernel over joined rows computes
            revenue = price*(1-discount) and accumulates per unique customer via
            atomicAdd on a dense remapped-index array. One HBM pass, no temporary
            revenue column written back to cuDF.
          - cuDF: topK selection, final column assembly.

    Params:
        tables         (dict): must contain 'customer', 'orders', 'lineitem', 'nation'.
        orderdate_lo   (str): inclusive lower bound for o_orderdate (YYYY-MM-DD).
        orderdate_hi   (str): exclusive upper bound for o_orderdate (YYYY-MM-DD).
        returnflag_val (str): lineitem return-flag filter value (default 'R').
        top_n          (int): number of top customers to return (default 20).
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]
    df_nation = tables["nation"]

    # Date bounds as int32 epoch-days
    lo_days = int(pd.to_datetime(orderdate_lo).timestamp() // 86400)
    hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)

    # cuDF: filter orders by date
    o_days = (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")
    mask_o = (o_days >= lo_days) & (o_days < hi_days)
    orders_f = df_orders[mask_o][["o_orderkey", "o_custkey"]]

    # cuDF: filter lineitem by returnflag
    lineitem_f = df_lineitem[df_lineitem["l_returnflag"] == returnflag_val][
        ["l_orderkey", "l_extendedprice", "l_discount"]
    ]

    # cuDF: join lineitem x orders
    lo = lineitem_f.merge(
        orders_f, left_on="l_orderkey", right_on="o_orderkey", how="inner"
    )[["o_custkey", "l_extendedprice", "l_discount"]]

    # cuDF: join with customer (only need c_custkey for aggregation key)
    loc = lo.merge(
        df_customer[["c_custkey"]],
        left_on="o_custkey", right_on="c_custkey",
        how="inner"
    )[["c_custkey", "l_extendedprice", "l_discount"]]

    n_rows = len(loc)
    if n_rows == 0:
        return cudf.DataFrame({
            "c_custkey": cudf.Series([], dtype="int64"),
            "c_name": cudf.Series([], dtype="object"),
            "revenue": cudf.Series([], dtype="float64"),
            "c_acctbal": cudf.Series([], dtype="float64"),
            "n_name": cudf.Series([], dtype="object"),
            "c_address": cudf.Series([], dtype="object"),
            "c_phone": cudf.Series([], dtype="object"),
            "c_comment": cudf.Series([], dtype="object"),
        })

    # Remap c_custkey to dense 0..N-1 for CUDA kernel
    # cudf.Series.factorize returns (codes_ndarray, uniques_index)
    # codes is a cupy ndarray, uniques is a cudf Index
    cust_codes_cp, cust_uniq_idx = loc["c_custkey"].factorize()
    # cust_codes_cp: cupy ndarray of int64 in [0, n_unique)
    # cust_uniq_idx: cudf Index of original c_custkey values

    n_customers = len(cust_uniq_idx)

    # Build tensors from cupy arrays (already on GPU)
    price_t = torch.as_tensor(loc["l_extendedprice"].to_cupy(), dtype=torch.float64)
    discount_t = torch.as_tensor(loc["l_discount"].to_cupy(), dtype=torch.float64)
    # cust_codes_cp is already a cupy ndarray
    custidx_t = torch.as_tensor(cust_codes_cp, dtype=torch.int32)

    # CUDA fused kernel: revenue aggregation
    revenue_t = _query_core(price_t, discount_t, custidx_t, n_customers)
    # revenue_t: float64 tensor [n_customers]

    # Top-N selection in torch
    k = min(int(top_n), n_customers)
    top_rev, top_idx = torch.topk(revenue_t, k)

    # Map top_idx back to original c_custkey values
    # cust_uniq_idx is a cudf Index; convert to cudf Series
    cust_uniq_series = cust_uniq_idx.to_series().reset_index(drop=True)

    # top_idx is a GPU tensor; bring to CPU for cudf iloc
    top_idx_cpu = top_idx.cpu().numpy()

    # Gather top custkeys and revenues
    top_custkeys = cust_uniq_series.iloc[top_idx_cpu].reset_index(drop=True)
    # Convert revenue back to cudf via cupy (stays on GPU)
    top_revenue_cp = cp.asarray(top_rev)
    top_revenue = cudf.Series(top_revenue_cp, dtype="float64")

    agg_df = cudf.DataFrame({
        "c_custkey": top_custkeys.reset_index(drop=True),
        "revenue": top_revenue.reset_index(drop=True),
    })

    # Join with customer for descriptive columns
    cust_cols = df_customer[[
        "c_custkey", "c_name", "c_acctbal", "c_phone", "c_address", "c_comment", "c_nationkey"
    ]]
    agg_df = agg_df.merge(cust_cols, on="c_custkey", how="left")

    # Join with nation
    agg_df = agg_df.merge(
        df_nation[["n_nationkey", "n_name"]],
        left_on="c_nationkey", right_on="n_nationkey",
        how="left"
    )

    # Final sort and column selection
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
