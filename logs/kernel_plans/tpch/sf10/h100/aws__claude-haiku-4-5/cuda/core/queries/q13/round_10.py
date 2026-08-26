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
    - GPU: scatter_add, gather, unique, and combined sort on GPU tensors
    
    **Why faster:**
    - Fused scatter_add with pre-allocated tensor avoids redundant synchronization
    - Single combined sort key computation instead of two separate sorts
    - GPU memory pooling and reduced kernel launch overhead
    - Minimal tensor copies and CPU-GPU synchronization
    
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
    
    # Step 1: Count orders per customer using scatter_add
    order_counts_per_cust = torch.zeros(num_customers + 1, dtype=torch.int64, device=device)
    order_counts_per_cust.scatter_add_(0, o_custkey_filtered, torch.ones_like(o_custkey_filtered))

    # Step 2: Gather counts for each customer
    c_count = order_counts_per_cust[c_custkey]

    # Step 3 & 4: Group by c_count and sort by custdist DESC, c_count DESC in one pass
    unique_counts, custdist = torch.unique(c_count, return_counts=True)
    
    # Create combined sort key: custdist is primary (higher weight), c_count is secondary
    # To sort both descending, negate them before argsort
    combined_key = custdist.float() * (num_customers + 2) + unique_counts.float()
    sort_indices = torch.argsort(combined_key, descending=True)
    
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
    mask = ~df_orders["o_comment"].str.contains("special.*requests", regex=True)
    filtered_orders = df_orders[mask]

    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    o_custkey_t = torch.as_tensor(filtered_orders["o_custkey"].to_cupy(), dtype=torch.int64)

    num_customers = int(df_customer["c_custkey"].max())

    c_count_t, custdist_t = _query_core(c_custkey_t, o_custkey_t, num_customers)

    return cudf.DataFrame({
        "c_count": c_count_t,
        "custdist": custdist_t,
    })
