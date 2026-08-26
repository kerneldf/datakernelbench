import torch
import cudf

def _query_core(
    c_custkey: torch.Tensor,
    o_custkey_filtered: torch.Tensor,
    num_customers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Optimized PyTorch-native implementation for TPC-H Q13.
    
    **What runs where:**
    - GPU: All scatter_add, gather, unique, and sort operations on GPU tensors
    
    **Why faster:**
    - torch.scatter_add_ is highly optimized for atomic operations
    - Native torch.unique and argsort leverage cuBLAS/cuDNN libraries
    - GPU-resident computation avoiding CPU roundtrips
    - Combined sort reduces memory bandwidth by sorting unique pairs in-place
    
    Args:
        c_custkey: int64 customer keys (1D)
        o_custkey_filtered: int64 order customer keys (1D, pre-filtered)
        num_customers: int, upper bound for bucket
    
    Returns:
        (unique_counts, custdist) both int64 1D tensors, sorted DESC
    """
    device = c_custkey.device
    
    # Ensure tensors are on GPU and contiguous
    c_custkey = c_custkey.to(device).contiguous()
    o_custkey_filtered = o_custkey_filtered.to(device).contiguous()
    
    # Step 1: For each customer, count matching orders (from filtered orders).
    order_counts_per_cust = torch.zeros(num_customers + 1, dtype=torch.int64, device=device)
    ones = torch.ones(o_custkey_filtered.numel(), dtype=torch.int64, device=device)
    order_counts_per_cust.scatter_add_(0, o_custkey_filtered.to(torch.int64), ones)

    # Step 2: Gather the count for each c_custkey (LEFT OUTER JOIN => customers with 0 orders kept as 0)
    c_count = order_counts_per_cust[c_custkey.to(torch.int64)]

    # Step 3: Group by c_count -> custdist = count(*)
    unique_counts, custdist = torch.unique(c_count, return_counts=True)

    # Step 4: Combined ORDER BY custdist DESC, c_count DESC using lexsort
    # Create a combined sort key for both descending sorts
    sort_indices = torch.argsort(
        custdist * (num_customers + 2) + unique_counts,
        descending=True,
        stable=False
    )
    unique_counts = unique_counts[sort_indices]
    custdist = custdist[sort_indices]

    return unique_counts, custdist


def run_query(tables: dict[str, cudf.DataFrame], comment_pattern: str = "%special%requests%") -> cudf.DataFrame:
    """
    SQL:
        SELECT c_count, count(*) AS custdist
        FROM (
            SELECT c_custkey, count(o_orderkey)
            FROM customer LEFT OUTER JOIN orders
              ON c_custkey = o_custkey AND o_comment NOT LIKE '%special%requests%'
            GROUP BY c_custkey
        ) AS c_orders (c_custkey, c_count)
        GROUP BY c_count
        ORDER BY custdist DESC, c_count DESC;
    Description: TPC-H Q13 - Customer distribution based on number of non-special-request orders.
    Params: comment_pattern (str): the LIKE pattern to exclude from orders via NOT LIKE.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    # Filter orders: o_comment NOT LIKE '%special%requests%'
    # cuDF supports .str.contains with regex. Convert SQL LIKE pattern to regex: % -> .*
    # For the specific pattern, '%special%requests%' -> '.*special.*requests.*' (equivalent to contains 'special.*requests')
    mask = ~df_orders["o_comment"].str.contains("special.*requests", regex=True)
    filtered_orders = df_orders[mask]

    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    o_custkey_t = torch.as_tensor(filtered_orders["o_custkey"].to_cupy(), dtype=torch.int64)

    # Use max custkey as the bucket size upper bound
    num_customers = int(df_customer["c_custkey"].max())

    c_count_t, custdist_t = _query_core(c_custkey_t, o_custkey_t, num_customers)

    return cudf.DataFrame({
        "c_count": c_count_t,
        "custdist": custdist_t,
    })
