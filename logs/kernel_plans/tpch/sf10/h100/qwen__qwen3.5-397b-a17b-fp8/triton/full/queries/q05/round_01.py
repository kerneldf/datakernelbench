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
    nation_id_ptr,
    price_ptr,
    discount_ptr,
    out_ptr,
    n_elements,
    num_nations,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused kernel for TPC-H Q5 revenue aggregation.
    
    Memory-bound tactic: Single pass loads nation_id, price, discount,
    computes revenue = price * (1 - discount), and atomically accumulates
    into per-nation buckets. Avoids multiple HBM passes and intermediate tensors.
    
    For H100: BLOCK_SIZE 1024-8192, 4-8 warps, 2-4 stages tuned via autotune.
    """
    pid = tl.program_id(0)
    base_offs = pid * BLOCK_SIZE
    
    for i in tl.static_range(BLOCK_SIZE):
        offs = base_offs + i
        if offs < n_elements:
            nation_id = tl.load(nation_id_ptr + offs)
            price = tl.load(price_ptr + offs)
            discount = tl.load(discount_ptr + offs)
            revenue = price * (1.0 - discount)
            tl.atomic_add(out_ptr + nation_id, revenue)
'''


def _load_kernels():
    """
    Load Triton kernels from a temporary on-disk file.
    
    Required because @triton.jit kernels must be defined in a real Python file
    for the Triton compiler to work correctly with importlib-based loading.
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
    Launch the fused Q5 Triton kernel.
    
    GPU: Single kernel launch processes all rows, computing revenue and
    accumulating into per-nation buckets via atomic_add.
    
    Args:
        nation_ids: int64 tensor of nation indices [n_rows]
        prices: float64 tensor of l_extendedprice [n_rows]
        discounts: float64 tensor of l_discount [n_rows]
        num_nations: number of distinct nations (size of output)
    
    Returns:
        revenue_per_nation: float64 tensor [num_nations]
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
        num_nations,
    )
    return out


def _query_core(
    nation_id: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    num_nations: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Fused GPU aggregation for TPC-H Q5.
    
    GPU (Triton): Single fused kernel computes revenue = price * (1 - discount)
    and atomically accumulates into per-nation buckets. This avoids:
    - Multiple kernel launches (filter → project → aggregate)
    - Intermediate temporary tensors for revenue
    - Extra HBM traffic from separate passes
    
    CPU (PyTorch): Sort results by revenue descending.
    
    Args:
        nation_id: int64 tensor mapping each row to a nation bucket [0, num_nations)
        l_extendedprice: float64 tensor of extended prices
        l_discount: float64 tensor of discounts
        num_nations: number of distinct nations in the filtered dataset
    
    Returns:
        nation_ids_sorted: int64 tensor of nation IDs sorted by revenue desc
        revenue_sorted: float64 tensor of revenues sorted desc
    """
    revenue_per_nation = _launch_q5(nation_id, l_extendedprice, l_discount, num_nations)
    nation_ids = torch.arange(num_nations, dtype=torch.int64, device=revenue_per_nation.device)
    order = torch.argsort(revenue_per_nation, descending=True)
    return nation_ids[order], revenue_per_nation[order]


def run_query(
    tables: dict[str, cudf.DataFrame],
    region_name: str = "ASIA",
    orderdate_lo: str = "1994-01-01",
    orderdate_hi: str = "1995-01-01",
) -> cudf.DataFrame:
    """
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
        TPC-H Q5 — Local supplier volume for a region over one year.
        
        cuDF (CPU/GPU): Performs multi-table joins, date filtering, and string handling.
        These operations involve complex predicates and string columns not suited for
        simple fused kernels.
        
        Triton (GPU): Fused kernel for the hot path — loads nation_id, price, discount
        in a single pass, computes revenue, and atomically accumulates into per-nation
        buckets. This reduces HBM traffic compared to separate filter/project/aggregate
        passes and avoids intermediate temporary tensors.
        
        PyTorch (GPU): Final sorting of results by revenue.
    
    Params:
        tables (dict[str, cudf.DataFrame]): Input tables (customer, orders, lineitem,
            supplier, nation, region).
        region_name (str): Region to filter on (default: "ASIA").
        orderdate_lo (str): Inclusive lower bound on order date (default: "1994-01-01").
        orderdate_hi (str): Exclusive upper bound on order date (default: "1995-01-01").
    
    Returns:
        cudf.DataFrame with columns: n_name (object), revenue (float64),
        sorted by revenue descending.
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
    nation_f = df_nation.merge(
        region_f[["r_regionkey"]], left_on="n_regionkey", right_on="r_regionkey"
    )

    # Orders filtered by date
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
        right_on="o_custkey",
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
        range(len(nations_unique)), dtype="int64"
    )

    final_df = final_df.merge(
        nations_unique[["n_nationkey", "nation_id"]], on="n_nationkey"
    )

    num_nations = int(len(nations_unique))

    # Convert to tensors for Triton kernel (GPU)
    nation_ids_t = torch.as_tensor(
        final_df["nation_id"].to_cupy(), dtype=torch.int64
    )
    l_extendedprice_t = torch.as_tensor(
        final_df["l_extendedprice"].to_cupy(), dtype=torch.float64
    )
    l_discount_t = torch.as_tensor(
        final_df["l_discount"].to_cupy(), dtype=torch.float64
    )

    # Run fused Triton kernel for revenue aggregation by nation (GPU)
    nation_ids_sorted, revenue_sorted = _query_core(
        nation_ids_t, l_extendedprice_t, l_discount_t, num_nations
    )

    # Map back nation_id to n_name (cuDF for string handling)
    result_ids = cudf.Series(nation_ids_sorted.cpu().numpy(), dtype="int64")
    result_rev = cudf.Series(revenue_sorted.cpu().numpy(), dtype="float64")
    result = cudf.DataFrame({"nation_id": result_ids, "revenue": result_rev})
    result = result.merge(
        nations_unique[["nation_id", "n_name"]], on="nation_id"
    )
    result = result.sort_values("revenue", ascending=False).reset_index(drop=True)

    return cudf.DataFrame(
        {
            "n_name": result["n_name"],
            "revenue": result["revenue"],
        }
    )
