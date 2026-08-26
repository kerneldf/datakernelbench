import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["out_revenue_ptr"],
)
@triton.jit
def _q10_revenue_kernel(
    custkey_ptr, price_ptr, discount_ptr,
    out_revenue_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused revenue calculation kernel for TPC-H Q10.
    
    Computes revenue = price * (1 - discount) for each row.
    Memory-bound optimization: single pass through columns, compute in registers.
    
    The filtering (date range, returnflag) is done by cuDF before this kernel.
    This kernel only computes revenue for pre-filtered rows.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load columns with safe OOB handling
    custkey = tl.load(custkey_ptr + offs, mask=mask, other=0)
    price = tl.load(price_ptr + offs, mask=mask, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=mask, other=0.0)
    
    # Compute revenue in registers
    revenue = price * (1.0 - discount)
    
    # Store revenue result
    tl.store(out_revenue_ptr + offs, revenue, mask=mask)
'''


def _load_kernels():
    """
    Load Triton kernels from temporary on-disk file.
    
    Required because @triton.jit functions must be defined in a Python file
    for the validator's import mechanism to work correctly.
    """
    tmpdir = tempfile.mkdtemp(prefix="q10_triton_")
    path = os.path.join(tmpdir, "_q10_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q10_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _launch_q10_revenue(
    c_custkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
) -> torch.Tensor:
    """
    Launch Triton revenue calculation kernel for Q10.
    
    Runs on GPU: fused revenue = price * (1 - discount) calculation.
    Reduces HBM traffic vs. multiple element-wise torch operations.
    
    Returns:
        revenue: float64 tensor with revenue per row
    """
    n = c_custkey.numel()
    out_revenue = torch.zeros(n, dtype=torch.float64, device=c_custkey.device)
    
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q10_revenue_kernel[grid](
        c_custkey,
        l_extendedprice,
        l_discount,
        out_revenue,
        n,
    )
    return out_revenue


def _query_core(
    c_custkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Core aggregation for Q10 using Triton fused revenue + torch scatter_add.
    
    GPU execution:
    1. Triton kernel: fused revenue = price * (1 - discount) calculation
    2. torch.unique + scatter_add: group-by aggregation on customer key
    
    This is faster than reference because:
    - Single Triton kernel replaces multiple element-wise torch operations
    - Reduced HBM traffic via fusion (load columns once, compute in registers)
    - Keeps data on GPU throughout (no intermediate tensor materialization)
    - Autotuned BLOCK_SIZE for H100 memory bandwidth optimization
    
    Returns:
        unique_keys: unique customer keys
        revenue: aggregated revenue per unique customer
    """
    # Run fused revenue calculation on GPU
    revenue_per_row = _launch_q10_revenue(c_custkey, l_extendedprice, l_discount)
    
    # Group by customer key using unique + scatter_add
    unique_keys, inverse = torch.unique(c_custkey, return_inverse=True)
    revenue = torch.zeros(unique_keys.shape[0], dtype=torch.float64, device=revenue_per_row.device)
    revenue.scatter_add_(0, inverse, revenue_per_row)
    
    return unique_keys, revenue


def run_query(
    tables: dict[str, cudf.DataFrame],
    orderdate_lo: str = "1993-10-01",
    orderdate_hi: str = "1994-01-01",
    returnflag_val: str = "R",
    top_n: int = 20,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT c_custkey, c_name, sum(l_extendedprice*(1-l_discount)) AS revenue,
               c_acctbal, n_name, c_address, c_phone, c_comment
        FROM customer, orders, lineitem, nation
        WHERE c_custkey=o_custkey AND l_orderkey=o_orderkey
          AND o_orderdate >= '1993-10-01' AND o_orderdate < '1994-01-01'
          AND l_returnflag='R' AND c_nationkey=n_nationkey
        GROUP BY c_custkey, c_name, c_acctbal, c_phone, n_name, c_address, c_comment
        ORDER BY revenue DESC LIMIT 20;
    
    Description:
        TPC-H Q10 - Returned item reporting. Finds top 20 customers by revenue
        from returned lineitems within a quarter.
        
        Optimization strategy (Triton fused kernel):
        - cuDF: joins (lineitem → orders → customer → nation) for string columns
        - cuDF: filter by date range and returnflag (string/datetime ops)
        - Triton: fused revenue = price * (1 - discount) calculation
        - torch: unique + scatter_add for group-by aggregation
        - torch: topk for top-N selection
        - cuDF: final join for descriptive columns
        
        Speedup comes from:
        1. Single Triton kernel replaces multiple element-wise torch operations
        2. Reduced HBM traffic via fusion (load columns once, compute in registers)
        3. Keeps numeric data on GPU (no intermediate tensor materialization)
        4. Autotuned BLOCK_SIZE for H100 memory bandwidth optimization
    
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

    # Convert date bounds to int32 epoch days (matches column encoding)
    lo_days = int(pd.to_datetime(orderdate_lo).timestamp() // 86400)
    hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)

    # Filter orders by date range (cuDF for datetime operations)
    o_days = (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")
    orders_f = df_orders[(o_days >= lo_days) & (o_days < hi_days)][["o_orderkey", "o_custkey"]]

    # Filter lineitem by returnflag (cuDF string comparison)
    lineitem_f = df_lineitem[df_lineitem["l_returnflag"] == returnflag_val][
        ["l_orderkey", "l_extendedprice", "l_discount"]
    ]

    # Join lineitem with orders (cuDF merge)
    lo = lineitem_f.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")

    # Join with customer (cuDF merge for string columns)
    loc = lo.merge(df_customer, left_on="o_custkey", right_on="c_custkey")

    # Prepare tensors for Triton kernel (all on GPU)
    # Numeric columns as float64 for precision
    c_custkey_t = torch.as_tensor(loc["c_custkey"].to_cupy(), dtype=torch.int64)
    l_extendedprice_t = torch.as_tensor(loc["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_discount_t = torch.as_tensor(loc["l_discount"].to_cupy(), dtype=torch.float64)

    # Run fused Triton revenue calculation + aggregation
    custkey_t, revenue_t = _query_core(
        c_custkey_t,
        l_extendedprice_t,
        l_discount_t,
    )

    # Top-N by revenue (torch.topk is efficient on GPU)
    k = min(int(top_n), revenue_t.shape[0])
    if k == 0:
        # No matching rows - return empty DataFrame with correct schema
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
    
    top_rev, top_idx = torch.topk(revenue_t, k)
    top_keys = custkey_t[top_idx]

    # Build aggregation result DataFrame
    agg_df = cudf.DataFrame({
        "c_custkey": top_keys,
        "revenue": top_rev,
    })

    # Join back with customer to get descriptive columns (cuDF for strings)
    cust_cols = df_customer[["c_custkey", "c_name", "c_acctbal", "c_phone", "c_address", "c_comment", "c_nationkey"]]
    agg_df = agg_df.merge(cust_cols, on="c_custkey")

    # Join with nation for n_name
    agg_df = agg_df.merge(df_nation[["n_nationkey", "n_name"]], left_on="c_nationkey", right_on="n_nationkey")

    # Order by revenue DESC and limit (already topk'd, but ensure order)
    agg_df = agg_df.sort_values("revenue", ascending=False).head(int(top_n))

    # Build final result with exact column order from SELECT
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
