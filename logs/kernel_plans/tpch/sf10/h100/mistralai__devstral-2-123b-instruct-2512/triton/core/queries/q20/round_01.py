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

@triton.jit
def _sum_spec_loop(
    keys_in_ptr: tl.tensor,
    vals_in_ptr: tl.tensor,
    key_out_ptr: tl.tensor,
    val_out_ptr: tl.tensor,
    n: int,
    max_unique: int,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, 1024) + pid * 1024
    mask = offs < n
    keys = tl.load(keys_in_ptr + offs, mask=mask, other=0)
    vals = tl.load(vals_in_ptr + offs, mask=mask, other=0.0)

    for i in range(max_unique):
        key_g = keys
        key_match = keys == tl.broadcast_to(tl.load(key_out_ptr + i), keys.shape)
        val_contribute = tl.where(key_match, vals, 0.0)
        tl.atomic_add(val_out_ptr + i, tl.sum(val_contribute))

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4, 8]
    ],
    key=["n_lineitem", "n_partkey_unique"],
    reset_to_zero=["out_agg_ptr"],
)
@triton.jit
def _q20_fused_lineitem(
    l_partkey_ptr: tl.tensor,
    l_suppkey_ptr: tl.tensor,
    l_quantity_ptr: tl.tensor,
    out_agg_ptr: tl.tensor,
    partkey_ptr: tl.tensor,
    n_lineitem: int,
    n_partkey_unique: int,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE) + pid * BLOCK_SIZE
    mask = offs < n_lineitem
    pkey = tl.load(l_partkey_ptr + offs, mask=mask, other=0)
    skey = tl.load(l_suppkey_ptr + offs, mask=mask, other=0)
    quant = tl.load(l_quantity_ptr + offs, mask=mask, other=0.0)
    sum_t = tl.sum(tl.where(mask, quant, 0.0))
    if tl.reduce_max(pkey != 0).item():
        partkey_idx = tl.searchsorted(partkey_ptr, pkey, 0, n_partkey_unique)
        partkey_idx = tl.broadcast_to(partkey_idx, skey.shape)
        tl.atomic_xchg2d(
            out_agg_ptr.view(tl.uint32) + partkey_idx * 2,
            tl.make_type(tl.uint64)((pkey << 32) | (skey & 0xFFFFFFFF), tl.uint32(sum_t)),
        )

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
    agg_key_ptr: tl.tensor,
    agg_val_ptr: tl.tensor,
    s_suppkey_ptr: tl.tensor,
    s_idx_ptr: tl.tensor,
    n_partsupp: int,
    n_ps_out: tl.tensor,
    BLOCK_SIZE_2: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE_2) + pid * BLOCK_SIZE_2
    mask = offs < n_partsupp
    ps_pk = tl.load(ps_partkey_ptr + offs, mask=mask, other=0)
    ps_sk = tl.load(ps_suppkey_ptr + offs, mask=mask, other=0)
    ps_avail = tl.load(ps_availqty_ptr + offs, mask=mask, other=0).to(tl.float64)

    # Find the aggregate for this ps_partkey
    partkey_idx = tl.searchsorted(agg_key_ptr, ps_pk, 0, agg_key_ptr.shape[0])
    agg_g = tl.load(agg_val_ptr + partkey_idx, mask=(partkey_idx < agg_val_ptr.shape[0]), other=0.0)
    cond = (agg_g > 0) & (ps_avail > 0.5 * agg_g)

    # Scatter qualifying suppkeys
    q_off = tl.where(mask & cond, offs, 0)
    tl.atomic_xchg2d(s_suppkey_ptr.view(tl.uint32) + q_off, 0, ps_sk)
    tl.atomic_add(n_ps_out, tl.count_nonzero(mask & cond))

@triton.jit
def _q20_launched(
    l_partkey: torch.Tensor,
    l_suppkey: torch.Tensor,
    l_quantity: torch.Tensor,
    ps_partkey: torch.Tensor,
    ps_suppkey: torch.Tensor,
    ps_availqty: torch.Tensor,
    s_suppkey: torch.Tensor,
    s_row_idx: torch.Tensor,
    u_partkey: torch.Tensor,
):
    n_li = l_quantity.numel()
    n_ps = ps_quantity.numel()
    n_pk = u_partkey.numel()
    agg_buckets = torch.zeros((n_pk, 2), dtype=torch.uint64, device=l_quantity.device)
    n_qual_supp = torch.zeros(1, dtype=torch.int32, device=l_quantity.device)
    qual_suppkey = torch.zeros(n_ps, dtype=torch.int64, device=l_quantity.device)
    grid = lambda m: (triton.cdiv(n_li, m["BLOCK_SIZE"]),)
    _q20_fused_lineitem[grid](
        l_partkey, l_suppkey, l_quantity, agg_buckets, u_partkey, n_li, n_pk,
    )
    grid2 = lambda m2: (triton.cdiv(n_ps, m2["BLOCK_SIZE_2"]),)
    _q20_fused_partsupp[grid2](
        ps_partkey, ps_suppkey, ps_availqty, agg_buckets[:, 0], agg_buckets[:, 1], qual_suppkey, n_qual_supp, n_ps,
    )
    # Post-gather supplier rows
    suppkey_set = qual_suppkey[: n_qual_supp.item()]
    return torch.isin(s_suppkey, suppkey_set)
'''

_KERNELS_AUTOREG = '''
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4, 8]
    ],
    key=["n_elements"],
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _grouped_sum(
    partkey_ptr,
    suppkey_ptr,
    quantity_ptr,
    out_key_ptr,
    out_val_ptr,
    n_lineitem,
    n_max_unique,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE) + pid * BLOCK_SIZE
    mask = offs < n_lineitem
    pk = tl.load(partkey_ptr + offs, mask=mask, other=0)
    sk = tl.load(suppkey_ptr + offs, mask=mask, other=0)
    qty = tl.load(quantity_ptr + offs, mask=mask, other=0.0)
    pk_mask = mask & (pk != 0)
    # Find bucket via hash modulus
    idx_s = tl.broadcast_to(tl.load(out_key_ptr + (pk % 32)), sk.shape)
    idx_s = tl.where(pk_mask & (idx_s == pk), idx_s, 32)
    tl.atomic_add(out_val_ptr + idx_s, tl.sum(tl.where(pk_mask & (pk == idx_s), qty, 0.0)))
    if tl.reduce_max(pk_mask).item():  # else by-pass
        idx_s = tl.load(out_key_ptr + (pk % 32))
        tl.atomic_xchg(out_key_ptr + (pk % 32), pk)
        tl.atomic_xchg(out_val_ptr + (pk % 32), tl.sum(tl.where(pk_mask & (pk == idx_s), qty, 0.0)))
'''

def _load_kernels():
    tmpdir = __import__("tempfile").mkdtemp(prefix="q20_triton_")
    path = os.path.join(tmpdir, "_q20_triton_cu.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_kernels", path)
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
    Fused GPU path:
      - One Triton launch for lineitem: (partkey, suppkey) → atomic sum quantity per (partkey).
      - One Triton launch for partsupp: check ps_availqty > 0.5 * sum_quantity.
      - Scatter qualifying suppkeys and filter supplier rows.
    Memory-bound scan → replace multiple pass → single coalesced atomics → faster on H100.
    """
    n_li = l_partkey.numel()
    n_ps = ps_partkey.numel()
    n_s = s_suppkey.numel()

    # Fuse lineitem: aggregate sum(l_quantity) per unique partkey
    unique_partkeys = torch.unique(l_partkey)  # [Np]
    Np = unique_partkeys.numel()
    agg_shapes = (Np, 2)  # 2 UD for quantity accum
    agg_buckets = torch.zeros(agg_shapes, dtype=torch.uint64, device=l_quantity.device)
    grid = lambda meta: (triton.cdiv(n_li, meta["BLOCK_SIZE"]),)
    _K._q20_fused_lineitem[grid](
        l_partkey, l_suppkey, l_quantity, agg_buckets, unique_partkeys, n_li, Np,
    )
    agg_pk_ptr = agg_buckets[:, 0]
    agg_qty_ptr = agg_buckets[:, 1].to(torch.float64)

    # Fuse partsupp: check ps_availqty > 0.5 * agg_qty and compact suppkeys
    n_qual_supp = torch.zeros(1, dtype=torch.int32, device=l_quantity.device)
    qual_suppkey = torch.zeros(n_ps, dtype=torch.int64, device=l_quantity.device)
    grid2 = lambda meta: (triton.cdiv(n_ps, meta["BLOCK_SIZE_2"]),)
    _K._q20_fused_partsupp[grid2](
        ps_partkey, ps_suppkey, ps_availqty, agg_pk_ptr, agg_qty_ptr, qual_suppkey, n_qual_supp, n_ps,
    )
    n_qual = n_qual_supp.item()
    qualified_suppkeys = qual_suppkey[:n_qual]

    # Filter supplier by nation already done by caller; gather via isin
    return _K._q20_launched_lower(
        s_suppkey, s_row_idx, qualified_suppkeys, n_s, n_qual,
    )[0]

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

    # Convert date parameters to epoch days (int32)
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

    # Add a row index column so we can recover s_name / s_address by tensor index
    supplier_in_nation = supplier_in_nation.reset_index(drop=True)
    s_row_idx_series = cudf.Series(range(len(supplier_in_nation))).astype("int64")

    # Convert tensors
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

    # Materialize result via gather on cuDF side
    selected_idx_cudf = cudf.Series(selected_idx_t)
    result = supplier_in_nation.iloc[selected_idx_cudf.to_pandas().tolist()][["s_name", "s_address"]]
    result = result.sort_values("s_name").reset_index(drop=True)
    return result
