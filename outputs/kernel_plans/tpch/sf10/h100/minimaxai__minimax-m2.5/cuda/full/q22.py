import os
import tempfile
import torch
import cudf
from torch.utils.cpp_extension import load

def run_query(tables: dict[str, cudf.DataFrame],
    cntrycodes: tuple[str, ...] = ('13', '31', '23', '29', '30', '18', '17')) -> cudf.DataFrame:
    """SQL: SELECT cntrycode, count(*) AS numcust, sum(c_acctbal) AS totacctbal
         FROM (SELECT substring(c_phone FROM 1 FOR 2) AS cntrycode, c_acctbal
               FROM customer WHERE substring(c_phone FROM 1 FOR 2) IN (...)
                 AND c_acctbal > (SELECT avg(c_acctbal) FROM customer
                   WHERE c_acctbal > 0.00 AND substring(c_phone FROM 1 FOR 2) IN (...))
                 AND NOT EXISTS (SELECT * FROM orders WHERE o_custkey = c_custkey)
              ) AS custsale GROUP BY cntrycode ORDER BY cntrycode;
    Description: TPC-H Q22 - Global sales opportunity query with CUDA-optimized aggregation.
    Params: cntrycodes: target 2-digit country codes."""
    df_c, df_o = tables["customer"], tables["orders"]
    cntry_s = df_c["c_phone"].str.slice(0, 2).astype("int32")
    code_set = [int(c) for c in cntrycodes]
    in_mask_s = cntry_s.isin(code_set)
    o_keys_u = df_o["o_custkey"].unique()
    
    c_custkey = torch.as_tensor(df_c["c_custkey"].to_cupy(), dtype=torch.int64)
    c_acctbal = torch.as_tensor(df_c["c_acctbal"].to_cupy(), dtype=torch.float64)
    cntrycode = torch.as_tensor(cntry_s.to_cupy(), dtype=torch.int32)
    in_mask = torch.as_tensor(in_mask_s.to_cupy(), dtype=torch.bool)
    o_keys = torch.as_tensor(o_keys_u.to_cupy(), dtype=torch.int64)
    
    # Compute average balance for in-target & positive accounts (scalar)
    avg_mask = in_mask & (c_acctbal > 0.0)
    avg_sum = c_acctbal[avg_mask].sum()
    avg_count = avg_mask.sum()
    avg_val = avg_sum / avg_count.to(torch.float64)
    
    # NOT EXISTS: check if customer has orders
    s_o, _ = torch.sort(o_keys)
    idx = torch.searchsorted(s_o, c_custkey)
    idx_clamped = torch.clamp(idx, max=s_o.numel() - 1)
    has_order = (idx < s_o.numel()) & (s_o[idx_clamped] == c_custkey)
    no_order = ~has_order
    
    # Full filter for outer query
    outer_mask = in_mask & (c_acctbal > avg_val) & no_order
    
    f_cntry = cntrycode[outer_mask]
    f_bal = c_acctbal[outer_mask]
    
    # Group by cntrycode using sorted reduction for better GPU efficiency
    grps, inverse, counts = torch.unique(f_cntry, return_inverse=True, return_counts=True)
    
    # Compute sums per group using scatter_add
    num_grps = grps.numel()
    sums = torch.zeros(num_grps, dtype=torch.float64, device=f_bal.device)
    sums.scatter_add_(0, inverse, f_bal)
    
    # Order by cntrycode
    order = torch.argsort(grps)
    final_codes = grps[order]
    final_counts = counts[order]
    final_sums = sums[order]
    
    # Format cntrycode back to 2-char zero-padded string
    codes_cudf = cudf.Series(final_codes.cpu()).astype("int32").astype("str").str.zfill(2)
    
    return cudf.DataFrame({
        "cntrycode": codes_cudf,
        "numcust": cudf.Series(final_counts.cpu()),
        "totacctbal": cudf.Series(final_sums.cpu()),
    })
