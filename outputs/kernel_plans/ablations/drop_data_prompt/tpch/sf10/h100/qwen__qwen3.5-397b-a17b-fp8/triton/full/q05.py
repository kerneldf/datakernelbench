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
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q5_kernel(
    nation_id_ptr, price_ptr, discount_ptr,
    out_ptr, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused kernel for TPC-H Q5 aggregation.
    
    Memory-bound optimization: Single pass through data computing revenue 
    (price * (1 - discount)) and scattering to nation buckets via atomic_add.
    
    Args:
        nation_id_ptr: int64 tensor of nation indices [0, num_nations)
        price_ptr: float64 tensor of l_extendedprice
        discount_ptr: float64 tensor of l_discount
        out_ptr: float64 output tensor of size num_nations (zeroed before launch)
        n_elements: number of rows to process
        BLOCK_SIZE: compile-time block size for tiling
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load all columns in one pass (coalesced access)
    nation_ids = tl.load(nation_id_ptr + offs, mask=mask, other=0)
    prices = tl.load(price_ptr + offs, mask=mask, other=0.0)
    discounts = tl.load(discount_ptr + offs, mask=mask, other=0.0)
    
    # Project: revenue = price * (1 - discount) in registers
    revenues = prices * (1.0 - discounts)
    
    # Scatter-add to nation buckets (atomic for correctness with concurrent blocks)
    tl.atomic_add(out_ptr + nation_ids, revenues, mask=mask)
'''


def _load_kernels():
    """
    Load Triton kernels from disk.
    
    Triton requires @triton.jit functions to be in actual .py files.
    This writes _KERNEL_SOURCE to a temp file and imports it dynamically.
    """
    tmpdir = tempfile.mkdtemp(prefix="q5_triton_")
    path = os.path.join(tmpdir, "_q5_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q5_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _launch_q5(
    nation_ids: torch.Tensor,
    prices: torch.Tensor,
    discounts: torch.Tensor,
    num_nations: int,
) -> torch.Tensor:
    """
    Launch the fused Q5 aggregation kernel.
    
    Args:
        nation_ids: int64 tensor mapping rows to nation buckets [0, num_nations)
        prices: float64 tensor of l_extendedprice
        discounts: float64 tensor of l_discount
        num_nations: number of distinct nations in the filtered region
    
    Returns:
        Tensor of shape (num_nations,) with revenue per nation
    """
    n = nation_ids.numel()
    out = torch.zeros(num_nations, dtype=torch.float64, device=nation_ids.device)
    
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q5_kernel[grid](
        nation_ids,
        prices,
        discounts,
        out,
        n,
    )
    return out


def _query_core(
    nation_id: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    num_nations: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Fused Triton kernel for revenue aggregation by nation.
    
    GPU: Single Triton kernel pass computes revenue = price * (1 - discount)
    and atomically scatters to nation buckets. This fuses the project + aggregate
    steps from the reference, reducing HBM traffic (memory-bound optimization).
    
    Args:
        nation_id: int64 tensor of nation indices [0, num_nations)
        l_extendedprice: float64 tensor of lineitem prices
        l_discount: float64 tensor of discounts
        num_nations: number of distinct nations in filtered region
    
    Returns:
        Tuple of (sorted_nation_ids, sorted_revenues) ordered by revenue DESC
    """
    # Fused kernel: project + scatter-add in one pass
    revenue = _launch_q5(nation_id, l_extendedprice, l_discount, num_nations)
    
    # Sort by revenue descending (small num_nations, torch sort is fast)
    nation_ids = torch.arange(num_nations, dtype=torch.int64, device=revenue.device)
    order = torch.argsort(revenue, descending=True)
    return nation_ids[order], revenue[order]


def run_query(
    tables: dict[str, cudf.DataFrame],
    region_name: str = "ASIA",
    orderdate_lo: str = "1994-01-01",
    orderdate_hi: str = "1995-01-01",
) -> cudf.DataFrame:
    """
    TPC-H Q5: Local supplier volume for a region over one year.
    
    SQL:
        SELECT n_name, sum(l_extendedprice * (1 - l_discount)) AS revenue
        FROM customer, orders, lineitem, supplier, nation, region
        WHERE c_custkey = o_custkey AND l_orderkey = o_orderkey
          AND l_suppkey = s_suppkey AND c_nationkey = s_nationkey
          AND s_nationkey = n_nationkey AND n_regionkey = r_regionkey
          AND r_name = 'ASIA'
          AND o_orderdate >= DATE '1994-01-01'
          AND o_orderdate <  DATE '1995-01-01'
        GROUP BY n_name ORDER BY revenue DESC;
    
    Description:
        cuDF: Performs all joins (customer-orders-lineitem-supplier-nation-region)
        and string filtering. This handles complex relationships and string columns.
        
        Triton GPU: Fused kernel computes revenue = price * (1 - discount) and
        atomically aggregates by nation_id in a single pass. This is memory-bound
        optimization: reduces HBM traffic by fusing project + aggregate, avoiding
        intermediate temporary tensors from the reference eager approach.
        
        Speedup comes from: (1) single kernel launch vs multiple torch ops,
        (2) no intermediate revenue tensor materialization, (3) autotuned block
        sizes for H100 memory bandwidth.
    
    Params:
        tables (dict[str, cudf.DataFrame]): Input tables (customer, orders, 
            lineitem, supplier, nation, region)
        region_name (str): Region to filter on (default: "ASIA")
        orderdate_lo (str): Inclusive lower bound on order date (default: "1994-01-01")
        orderdate_hi (str): Exclusive upper bound on order date (default: "1995-01-01")
    
    Returns:
        cudf.DataFrame with columns [n_name, revenue] sorted by revenue DESC
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]
    df_region = tables["region"]

    # Convert date bounds to int32 epoch days (matches reference)
    lo_days = int(pd.to_datetime(orderdate_lo).timestamp() // 86400)
    hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)

    # Filter region by name (cuDF string filter)
    region_f = df_region[df_region["r_name"] == region_name]
    
    # Nation within region (join on regionkey)
    nation_f = df_nation.merge(
        region_f[["r_regionkey"]], 
        left_on="n_regionkey", 
        right_on="r_regionkey"
    )

    # Orders filtered by date range (cuDF date filter)
    orders_f = df_orders.copy()
    orders_f["o_orderdate_days"] = (
        orders_f["o_orderdate"].astype("int64") // 86400
    ).astype("int32")
    orders_f = orders_f[
        (orders_f["o_orderdate_days"] >= lo_days)
        & (orders_f["o_orderdate_days"] < hi_days)
    ]

    # Join customer with orders on custkey
    co = df_customer[["c_custkey", "c_nationkey"]].merge(
        orders_f[["o_orderkey", "o_custkey"]], 
        left_on="c_custkey", 
        right_on="o_custkey"
    )

    # Join with lineitem on orderkey
    col = co.merge(
        df_lineitem[["l_orderkey", "l_suppkey", "l_extendedprice", "l_discount"]],
        left_on="o_orderkey", 
        right_on="l_orderkey",
    )

    # Join with supplier on suppkey AND c_nationkey = s_nationkey
    cols = col.merge(
        df_supplier[["s_suppkey", "s_nationkey"]],
        left_on="l_suppkey", 
        right_on="s_suppkey",
    )
    cols = cols[cols["c_nationkey"] == cols["s_nationkey"]]

    # Join with filtered nation on s_nationkey = n_nationkey
    final_df = cols.merge(
        nation_f[["n_nationkey", "n_name"]],
        left_on="s_nationkey", 
        right_on="n_nationkey",
    )

    # Build nation_id mapping from distinct nations in filter
    nations_unique = (
        nation_f[["n_nationkey", "n_name"]]
        .drop_duplicates()
        .sort_values("n_nationkey")
        .reset_index(drop=True)
    )
    nations_unique["nation_id"] = cudf.Series(
        range(len(nations_unique)), 
        dtype="int64",
        index=nations_unique.index
    )

    final_df = final_df.merge(
        nations_unique[["n_nationkey", "nation_id"]], 
        on="n_nationkey"
    )

    num_nations = int(len(nations_unique))

    # Transfer to GPU tensors for Triton kernel (fp64 for aggregates)
    nation_ids_t = torch.as_tensor(
        final_df["nation_id"].to_cupy(), 
        dtype=torch.int64
    )
    price_t = torch.as_tensor(
        final_df["l_extendedprice"].to_cupy(), 
        dtype=torch.float64
    )
    discount_t = torch.as_tensor(
        final_df["l_discount"].to_cupy(), 
        dtype=torch.float64
    )

    # Fused Triton kernel: project + aggregate in one pass
    nation_ids_sorted, revenue_sorted = _query_core(
        nation_ids_t,
        price_t,
        discount_t,
        num_nations,
    )

    # Map back nation_id to n_name and build result DataFrame
    result_ids = cudf.Series(nation_ids_sorted.cpu().numpy(), dtype="int64")
    result_rev = cudf.Series(revenue_sorted.cpu().numpy(), dtype="float64")
    result = cudf.DataFrame({"nation_id": result_ids, "revenue": result_rev})
    result = result.merge(
        nations_unique[["nation_id", "n_name"]], 
        on="nation_id"
    )
    result = result.sort_values("revenue", ascending=False).reset_index(drop=True)

    return cudf.DataFrame({
        "n_name": result["n_name"],
        "revenue": result["revenue"],
    })
