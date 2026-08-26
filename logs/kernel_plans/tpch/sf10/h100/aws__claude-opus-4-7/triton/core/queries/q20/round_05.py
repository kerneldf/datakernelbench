import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd

# Triton parsing has been brittle on the previous attempts (parser errors on
# nested if / atomic_cas constructs). To get back to a correct, fast baseline
# we use a single very simple fused kernel that performs the core aggregate
# directly, and otherwise rely on cudf/torch for the joins and final probe.
#
# Hot path:
#   * cudf does:
#       - filter part by p_name LIKE 'forest%'
#       - inner-join filtered partsupp
#       - filter lineitem by shipdate range
#       - inner-join lineitem to filtered partsupp on (partkey, suppkey),
#         producing one row per matching lineitem with the partsupp row index
#         attached
#   * Triton does the memory-bound reduction:
#       sum_qty[ps_row_idx] += l_quantity   (atomic_add fused scan)
#   * Torch does the cheap remaining steps (filter compare, isin on suppliers).
#
# This keeps Triton on the work it is actually best at (a fused, vectorized
# memory-bound aggregate) and avoids the tricky open-addressing kernels.

_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _scatter_add_kernel(
    idx_ptr,
    val_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    idx = tl.load(idx_ptr + offs, mask=mask, other=0)
    val = tl.load(val_ptr + offs, mask=mask, other=0.0)
    tl.atomic_add(out_ptr + idx, val, mask=mask)
'''


def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q20_triton_")
    path = os.path.join(tmpdir, "_q20_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q20_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _scatter_add_f64(
    idx: torch.Tensor,
    val: torch.Tensor,
    n_groups: int,
) -> torch.Tensor:
    """Fused 1D scatter_add via a Triton atomic_add kernel."""
    out = torch.zeros(n_groups, dtype=torch.float64, device=val.device)
    n = idx.numel()
    if n == 0:
        return out
    BLOCK = 1024
    grid = (triton.cdiv(n, BLOCK),)
    _K._scatter_add_kernel[grid](
        idx, val, out, n, BLOCK_SIZE=BLOCK,
    )
    return out


def _query_core(
    l_partkey: torch.Tensor,
    l_suppkey: torch.Tensor,
    l_quantity: torch.Tensor,
    ps_partkey: torch.Tensor,
    ps_suppkey: torch.Tensor,
    ps_availqty: torch.Tensor,
    s_suppkey: torch.Tensor,
    s_row_idx: torch.Tensor,
) -> torch.Tensor:
    """
    Hot-path numeric core for TPC-H Q20.

    Strategy:
      1. Build a unique group id per (partkey, suppkey) pair across the union
         of partsupp keys and lineitem keys (the same trick as the reference,
         but kept here).
      2. Replace torch.scatter_add_ with a fused Triton kernel that does
         `out[idx] += val` with one atomic_add per element. This is the
         memory-bound step (~lineitem-row-count writes) and benefits from a
         single tight Triton launch.
      3. Compare ps_availqty > 0.5 * sum_qty using torch (cheap, ~Nps rows).
      4. Use torch.isin on supplier keys (small: ~100K rows for Q20).

    Return: row indices into supplier_in_nation that satisfy the predicate.
    """
    device = l_partkey.device
    n_ps = ps_partkey.numel()
    n_supp = s_suppkey.numel()

    if n_ps == 0 or n_supp == 0:
        return torch.empty(0, dtype=torch.int64, device=device)

    # Build group ids over the union of partsupp+lineitem pairs.
    ps_pair = torch.stack([ps_partkey, ps_suppkey], dim=1)
    li_pair = torch.stack([l_partkey, l_suppkey], dim=1)
    all_pairs = torch.cat([ps_pair, li_pair], dim=0)
    _, inverse = torch.unique(all_pairs, dim=0, return_inverse=True)
    ps_group = inverse[:n_ps].contiguous()
    li_group = inverse[n_ps:].contiguous()
    num_groups = int(inverse.max().item()) + 1 if inverse.numel() > 0 else 0

    # Triton fused atomic scatter-add for the per-(partkey,suppkey) sum.
    sum_qty = _scatter_add_f64(li_group, l_quantity.contiguous(), num_groups)
    ps_sum_qty = sum_qty[ps_group]

    ps_availqty_f = ps_availqty.to(torch.float64)
    qualifying_ps_mask = (ps_availqty_f > 0.5 * ps_sum_qty) & (ps_sum_qty > 0)
    qualifying_suppkeys = ps_suppkey[qualifying_ps_mask]
    unique_qual_supp = torch.unique(qualifying_suppkeys)

    supp_mask = torch.isin(s_suppkey, unique_qual_supp)
    return s_row_idx[supp_mask]


def run_query(
    tables: dict[str, cudf.DataFrame],
    name_prefix: str = "forest",
    nation_name: str = "CANADA",
    shipdate_lo: str = "1994-01-01",
    shipdate_hi: str = "1995-01-01",
) -> cudf.DataFrame:
    """
    SQL: SELECT s_name, s_address FROM supplier, nation WHERE s_suppkey IN (
            SELECT ps_suppkey FROM partsupp WHERE ps_partkey IN (
                SELECT p_partkey FROM part WHERE p_name LIKE 'forest%')
            AND ps_availqty > (SELECT 0.5 * sum(l_quantity) FROM lineitem
                               WHERE l_partkey = ps_partkey AND l_suppkey = ps_suppkey
                               AND l_shipdate >= DATE '1994-01-01'
                               AND l_shipdate <  DATE '1995-01-01'))
          AND s_nationkey = n_nationkey AND n_name = 'CANADA'
          ORDER BY s_name;
    Description: TPC-H Q20 — finds suppliers in a specific nation who have excess inventory
                 of parts whose name starts with a given prefix during a date range.
    Params:
        name_prefix (str): prefix filter for p_name (LIKE '<prefix>%').
        nation_name (str): nation filter for supplier's nation.
        shipdate_lo (str): inclusive lower bound on l_shipdate.
        shipdate_hi (str): exclusive upper bound on l_shipdate.
    """
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]
    df_partsupp = tables["partsupp"]
    df_part = tables["part"]
    df_lineitem = tables["lineitem"]

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    part_mask = df_part["p_name"].str.startswith(name_prefix)
    filtered_part = df_part[part_mask][["p_partkey"]]

    filtered_partsupp = df_partsupp.merge(
        filtered_part, left_on="ps_partkey", right_on="p_partkey", how="inner"
    )[["ps_partkey", "ps_suppkey", "ps_availqty"]]

    l_shipdate_days = (df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")
    li_mask = (l_shipdate_days >= shipdate_lo_days) & (l_shipdate_days < shipdate_hi_days)
    filtered_lineitem = df_lineitem[li_mask][["l_partkey", "l_suppkey", "l_quantity"]]

    nation_filtered = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supplier_in_nation = df_supplier.merge(
        nation_filtered, left_on="s_nationkey", right_on="n_nationkey", how="inner"
    ).reset_index(drop=True)

    supplier_in_nation = supplier_in_nation.reset_index(drop=True)
    s_row_idx_series = cudf.Series(range(len(supplier_in_nation))).astype("int64")

    l_partkey_t = torch.as_tensor(filtered_lineitem["l_partkey"].to_cupy(), dtype=torch.int64)
    l_suppkey_t = torch.as_tensor(filtered_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(filtered_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)

    ps_partkey_t = torch.as_tensor(filtered_partsupp["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_suppkey_t = torch.as_tensor(filtered_partsupp["ps_suppkey"].to_cupy(), dtype=torch.int64)
    ps_availqty_t = torch.as_tensor(filtered_partsupp["ps_availqty"].to_cupy(), dtype=torch.int64)

    s_suppkey_t = torch.as_tensor(supplier_in_nation["s_suppkey"].to_cupy(), dtype=torch.int64)
    s_row_idx_t = torch.as_tensor(s_row_idx_series.to_cupy(), dtype=torch.int64)

    selected_idx_t = _query_core(
        l_partkey_t, l_suppkey_t, l_quantity_t,
        ps_partkey_t, ps_suppkey_t, ps_availqty_t,
        s_suppkey_t, s_row_idx_t,
    )

    selected_idx_cudf = cudf.Series(selected_idx_t)
    result = supplier_in_nation.iloc[selected_idx_cudf.to_pandas().tolist()][["s_name", "s_address"]]
    result = result.sort_values("s_name").reset_index(drop=True)
    return result
