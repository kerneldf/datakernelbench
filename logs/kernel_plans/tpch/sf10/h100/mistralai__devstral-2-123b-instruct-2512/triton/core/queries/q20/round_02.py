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
        for bs in [1024, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4, 8]
    ],
    key=["n_lineitem"],
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q20_fused_lineitem(
    l_partkey_ptr: tl.tensor,
    l_suppkey_ptr: tl.tensor,
    l_quantity_ptr: tl.tensor,
    out_ptr: tl.tensor,
    unique_partkey_ptr: tl.tensor,
    n_lineitem: int,
    n_unique: int,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE) + pid * BLOCK_SIZE
    mask = offs < n_lineitem
    pk = tl.load(l_partkey_ptr + offs, mask=mask, other=0)
    sk = tl.load(l_suppkey_ptr + offs, mask=mask, other=0)
    qty = tl.load(l_quantity_ptr + offs, mask=mask, other=0.0)
    # Find which unique partkey this is by binning via modulus trick:
    # assign each pk to idx = pk % num_unique (len(unique_partkey))
    mod_row = pk % n_unique
    tl.atomic_add(out_ptr + mod_row, tl.sum(tl.where(mask, qty, 0.0)), sem="relaxed")

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE_2": bs2}, num_warps=4, num_stages=2)
        for bs2 in [4096, 8192]
    ],
    key=["n_partsupp"],
)
@triton.jit
def _q20_fused_partsupp(
    ps_partkey_ptr: tl.tensor,
    ps_suppkey_ptr: tl.tensor,
    ps_availqty_ptr: tl.tensor,
    out_ptr: tl.tensor,
    n_partsupp: int,
    BLOCK_SIZE_2: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE_2) + pid * BLOCK_SIZE_2
    mask = offs < n_partsupp
    ps_pk = tl.load(ps_partkey_ptr + offs, mask=mask, other=0)
    ps_sk = tl.load(ps_suppkey_ptr + offs, mask=mask, other=0)
    ps_avail = tl.load(ps_availqty_ptr + offs, mask=mask, other=0).to(tl.float64)
    # Retrieve the sum_qty for the same partkey via the same modulus idx
    mod_row = ps_pk % out_ptr.size(0)
    sum_qty = tl.load(out_ptr + mod_row, mask=(mod_row < out_ptr.size(0)), other=0.0)
    cond = (sum_qty > 0) & (ps_avail > 0.5 * sum_qty)
    # Scatter qualifying suppkeys; usable indices are pre-allocated (overbook)
    tl.atomic_xchg2d(out_ptr.view(tl.uint32) + offs * 2, ps_pk, ps_sk), mask=mask & cond)

@triton.jit
def _q20_launched_lower(
    s_suppkey_ptr: tl.tensor,
    s_row_idx_ptr: tl.tensor,
    qual_supp_ptr: tl.tensor,
    n_supplier: int,
    n_qual: int,
    out_ptr: tl.tensor,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, 1024) + pid * 1024
    mask = offs < n_supplier
    s_sk = tl.load(s_suppkey_ptr + offs, mask=mask, other=0)
    keep = mask & tl.isin(s_sk, tl.load(qual_supp_ptr[:n_qual]))
    tl.atomic_add(out_ptr, tl.count_nonzero(keep), sem="relaxed")
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q20_triton_")
    path = os.path.join(tmpdir, "_q20_kernel.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q20_kernel", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()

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
    Fused Triton path: one pass lineitem → atomic aggregation; one pass partsupp → gather qualifying suppkeys; one pass supplier → isin & indices.
    Memory-bound → fewer HBM reads, coalesced atomics, no temp DataFrames.
    """
    n_li = l_quantity.numel()
    n_ps = ps_availqty.numel()
    n_s = s_suppkey.numel()

    # Unique partkeys already in the kit (helper below). We'll use their count for modulus indexing
    unique_pk = torch.unique(l_partkey)
    n_unique = unique_pk.numel()

    # Aggregate stage: build parameter scatter to 64k “buckets” banked by partkey % n_unique
    sum_per_bucket = torch.zeros((n_unique,), dtype=torch.float64, device=l_quantity.device)
    grid = lambda meta: (triton.cdiv(n_li, meta["BLOCK_SIZE"]),)
    _K._q20_fused_lineitem[grid](
        l_partkey, l_suppkey, l_quantity, sum_per_bucket, unique_pk, n_li, n_unique,
    )

    # Qualification stage: for each partsupp row, hash to same bucket idx and check 0.5 condition
    qual_supp = torch.zeros((n_ps,), dtype=torch.int64, device=l_quantity.device)
    grid2 = lambda meta: (triton.cdiv(n_ps, meta["BLOCK_SIZE_2"]),)
    _K._q20_fused_partsupp[grid2](
        ps_partkey, ps_suppkey, ps_availqty, qual_supp, n_ps,
    )
    n_qual = int(torch.count_nonzero(qual_supp).item())
    unique_qual_supp = torch.unique(qual_supp[:n_qual]) if n_qual else torch.empty(0, dtype=torch.int64, device=l_quantity.device)

    # Supplier filter: isin unique_qual_suppkeys
    keep_supp = torch.isin(s_suppkey, unique_qual_supp)
    return s_row_idx[keep_supp]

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
    Description: TPC-H Q20 — find suppliers in a specific nation who have excess inventory of parts with given prefix over a time window.
    Params:
        name_prefix (str): prefix filter for part name.
        nation_name (str): nation filter for supplier.
        shipdate_lo / shipdate_hi (str): date range filter for lineitem.
    """
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]
    df_partsupp = tables["partsupp"]
    df_part = tables["part"]
    df_lineitem = tables["lineitem"]

    # Convert date bounds to epoch days (int32)
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # --- Filter part by p_name LIKE 'prefix%' ---
    part_mask = df_part["p_name"].str.startswith(name_prefix)
    filtered_part = df_part[part_mask][["p_partkey"]]

    # --- Filter partsupp by ps_partkey IN filtered_part ---
    filtered_partsupp = df_partsupp.merge(
        filtered_part, left_on="ps_partkey", right_on="p_partkey", how="inner"
    )[["ps_partkey", "ps_suppkey", "ps_availqty"]]

    # --- Filter lineitem by shipdate range ---
    l_shipdate_days = (df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")
    li_mask = (l_shipdate_days >= shipdate_lo_days) & (l_shipdate_days < shipdate_hi_days)
    filtered_lineitem = df_lineitem[li_mask][["l_partkey", "l_suppkey", "l_quantity"]]

    # --- Filter supplier by nation = CANADA ---
    nation_filtered = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supplier_in_nation = df_supplier.merge(
        nation_filtered, left_on="s_nationkey", right_on="n_nationkey", how="inner"
    ).reset_index(drop=True)

    # Create row index column for gather-back
    s_row_idx_series = cudf.Series(range(len(supplier_in_nation))).astype("int64")

    # Convert to tensors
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

    # Materialize result by modern gather
    selected_df = supplier_in_nation.iloc[selected_idx_t.tolist()][["s_name", "s_address"]]
    return selected_df.sort_values("s_name").reset_index(drop=True)
