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
)
@triton.jit
def _q20_compute_use_triplets(
    li_partkey_ptr, li_suppkey_ptr, li_quantity_ptr, li_shipdate_ptr,
    park_range_min, park_range_max, ts_lo_days, ts_hi_days, n_elements,
    out_ptr, out_count_ptr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    partkey = tl.load(li_partkey_ptr + offs, mask=mask, other=0)
    suppkey = tl.load(li_suppkey_ptr + offs, mask=mask, other=0)
    l_qty = tl.load(li_quantity_ptr + offs, mask=mask, other=0.0)
    shipdate = tl.load(li_shipdate_ptr + offs, mask=mask, other=0)

    # Predicates: partkey in PS range, date range, non-zero qty
    inside_range = (partkey >= park_range_min) & (partkey <= park_range_max)
    in_date = (shipdate >= ts_lo_days) & (shipdate < ts_hi_days)
    keep = mask & inside_range & in_date & (l_qty > 0)

    # Compute offset into compacted output
    compact_off = tl.sum(keep, axis=0)

    # Use block pointers for output storage
    out_block_ptr = tl.make_block_ptr(out_ptr, shape=(n_elements*3,), strides=(1,), offsets=(compact_off*3,), block_shape=(1,), order=(0,))

    # Store compacted data using the keep mask
    tl.store(out_block_ptr[0], partkey, mask=keep)
    tl.store(out_block_ptr[0] + 1, suppkey, mask=keep)
    tl.store(out_block_ptr[0] + 2, l_qty, mask=keep)

    # Update total count atomically per block
    tl.atomic_add(out_count_ptr, tl.sum(keep, axis=0))
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q20_triton_")
    path = os.path.join(tmpdir, "_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q20_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()

def run_query(
    tables: dict[str, cudf.DataFrame],
    name_prefix: str = "forest",
    nation_name: str = "CANADA",
    shipdate_lo: str = "1994-01-01",
    shipdate_hi: str = "1995-01-01",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT s_name, s_address
        FROM supplier, nation
        WHERE s_suppkey IN (
          SELECT ps_suppkey
          FROM partsupp
          WHERE ps_partkey IN (
            SELECT p_partkey
            FROM part
            WHERE p_name LIKE 'forest%'
          )
          AND ps_availqty > (
            SELECT 0.5 * sum(l_quantity)
            FROM lineitem
            WHERE l_partkey = ps_partkey AND l_suppkey = ps_suppkey
            AND l_shipdate >= DATE '1994-01-01'
            AND l_shipdate <  DATE '1995-01-01'
          )
        )
        AND s_nationkey = n_nationkey AND n_name = 'CANADA'
        ORDER BY s_name;

    Description:
        Finds suppliers in CANADA that have excess inventory (ps_availqty > 0.5 * sum of l_quantity in period)
        for parts whose names start with a given prefix.
        Uses Triton fused scan/filter/compact to reduce HBM round-trips vs eager reference.

    Params:
        tables: dict of cuDF frames.
        name_prefix (str): prefix for p_name LIKE.
        nation_name (str): nation filter for suppliers.
        shipdate_lo/hi (str): inclusive/exclusive date range for l_shipdate.
    """
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]
    df_partsupp = tables["partsupp"]
    df_part = tables["part"]
    df_lineitem = tables["lineitem"]

    # 1) Filter parts by name prefix
    part_mask = df_part["p_name"].str.startswith(name_prefix)
    filtered_part = df_part[part_mask][["p_partkey"]]

    # 2) Filter partsupp to relevant parts
    filtered_partsupp = df_partsupp.merge(
        filtered_part, left_on="ps_partkey", right_on="p_partkey", how="inner",
    )[["ps_partkey", "ps_suppkey", "ps_availqty"]]

    # 3) Date bounds as int32 days
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)
    l_shipdate_days = (df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")

    # 4) PS partkey range bounds
    partkey_min = int(filtered_partsupp["ps_partkey"].min())
    partkey_max = int(filtered_partsupp["ps_partkey"].max())

    # Prepare GPU tensors
    l_partkey = torch.as_tensor(df_lineitem["l_partkey"].to_cupy(), dtype=torch.int64)
    l_suppkey = torch.as_tensor(df_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64)
    l_quantity = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    l_shipdate = torch.as_tensor(l_shipdate_days.to_cupy(), dtype=torch.int32)
    n_li = l_partkey.size(0)

    # GPU fused scan/compact
    out_compact = torch.zeros(3 * n_li, dtype=torch.float64, device=l_quantity.device)
    out_count = torch.zeros(1, dtype=torch.int64, device=l_quantity.device)

    grid = lambda meta: (triton.cdiv(n_li, meta["BLOCK_SIZE"]),)
    _K._q20_compute_use_triplets[grid](
        l_partkey, l_suppkey, l_quantity, l_shipdate,
        partkey_min, partkey_max, shipdate_lo_days, shipdate_hi_days, n_li,
        out_compact, out_count,
    )

    n_triplets = out_count.item()
    use_triplets = out_compact[:n_triplets*3].view(torch.float64).reshape(-1, 3)

    # Sparse sum aggregation against filtered partsupp
    ps_partkey = torch.as_tensor(filtered_partsupp["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_suppkey = torch.as_tensor(filtered_partsupp["ps_suppkey"].to_cupy(), dtype=torch.int64)
    ps_availqty = torch.as_tensor(filtered_partsupp["ps_availqty"].to_cupy(), dtype=torch.float64)

    sum_by_ps = torch.zeros_like(ps_availqty, dtype=torch.float64, device=ps_availqty.device)
    key_tup = torch.stack([use_triplets[:,0].to(torch.long), use_triplets[:,1].to(torch.long)], dim=1)
    ps_key = torch.stack([ps_partkey, ps_suppkey], dim=1)
    _, idx, _ = torch.unique(ps_key, dim=0, return_inverse=True, return_counts=False)
    sum_by_ps.index_add_(0, idx, use_triplets[:,2])

    # Query condition
    qualify_mask = (ps_availqty > 0.5 * sum_by_ps) & (sum_by_ps > 0)
    qualifying_suppkeys = ps_suppkey[qualify_mask]

    # Join supplier
    s_suppkey = torch.as_tensor(df_supplier["s_suppkey"].to_cupy(), dtype=torch.int64)
    supp_mask = torch.isin(s_suppkey, qualifying_suppkeys)

    # Final result
    result = df_supplier[supp_mask][["s_name", "s_address"]].sort_values("s_name").reset_index(drop=True)
    return result
