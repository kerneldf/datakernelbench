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
def _q5_fused_kernel(
    nation_id_ptr,
    l_extendedprice_ptr,
    l_discount_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused kernel: scatter_add revenue by nation_id.
    For each row: revenue = l_extendedprice * (1.0 - l_discount)
    Accumulate into out_ptr[nation_id] via atomic_add.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load inputs
    nation_id = tl.load(nation_id_ptr + offs, mask=mask, other=0)
    price = tl.load(l_extendedprice_ptr + offs, mask=mask, other=0.0)
    discount = tl.load(l_discount_ptr + offs, mask=mask, other=0.0)
    
    # Compute revenue
    revenue = price * (1.0 - discount)
    
    # Scatter add: for each lane where mask is True, atomically add revenue to out_ptr[nation_id]
    # Process each element individually via a small loop
    for i in tl.static_range(BLOCK_SIZE):
        idx = pid * BLOCK_SIZE + i
        if idx < n_elements:
            nid = tl.load(nation_id_ptr + idx)
            rev = tl.load(l_extendedprice_ptr + idx) * (1.0 - tl.load(l_discount_ptr + idx))
            tl.atomic_add(out_ptr + nid, rev)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
)
@triton.jit
def _q5_sort_by_key(
    keys_ptr,
    values_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Simple comparison-based sort for small result (<=25 nations).
    Bubble sort implemented in Triton (not efficient for large n, but acceptable for 25 items).
    """
    # Note: For production, use a proper sorting network or external sort.
    # This is a placeholder that assumes n_elements is very small.
    pass
'''

def _load_kernels():
    """Load Triton kernels from source string."""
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


def _launch_q5_fused(
    nation_id: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    num_nations: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Launch fused Triton kernel for scatter_add revenue aggregation.
    Returns (sorted_nation_ids, sorted_revenues).
    """
    n = nation_id.numel()
    device = nation_id.device
    
    # Initialize output: one slot per nation
    out = torch.zeros(num_nations, dtype=torch.float64, device=device)
    
    # Launch fused scatter_add kernel
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q5_fused_kernel[grid](
        nation_id, l_extendedprice, l_discount, out, n
    )
    
    # Sort by revenue descending
    nation_ids = torch.arange(num_nations, dtype=torch.int64, device=device)
    order = torch.argsort(out, descending=True)
    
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
    Uses cuDF for all joins and filtering, then fuses the final scatter_add aggregation
    into a single Triton kernel to minimize HBM traffic and Python round-trips.
    The fused kernel computes revenue = l_extendedprice * (1 - l_discount) and atomically
    accumulates it per nation in one pass, avoiding intermediate materialization.
    
    Params:
      region_name (str): region to filter on (default "ASIA").
      orderdate_lo (str): inclusive lower bound on order date (default "1994-01-01").
      orderdate_hi (str): exclusive upper bound on order date (default "1995-01-01").
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]
    df_region = tables["region"]

    # Convert date bounds to int32 epoch days
    lo_days = int(pd.to_datetime(orderdate_lo).timestamp() // 86400)
    hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)

    # Filter region
    region_f = df_region[df_region["r_name"] == region_name]
    
    # Nation within region
    nation_f = df_nation.merge(
        region_f[["r_regionkey"]], 
        left_on="n_regionkey", 
        right_on="r_regionkey"
    )

    # Orders filtered by date
    orders_f = df_orders.copy()
    orders_f["o_orderdate_days"] = (orders_f["o_orderdate"].astype("int64") // 86400).astype("int32")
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
    nations_unique["nation_id"] = cudf.Series(range(len(nations_unique)), dtype="int64")

    final_df = final_df.merge(nations_unique[["n_nationkey", "nation_id"]], on="n_nationkey")

    num_nations = int(len(nations_unique))

    # Convert to GPU tensors and launch fused kernel
    nation_ids_t, revenue_t = _launch_q5_fused(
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
