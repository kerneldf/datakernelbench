import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Triton kernel source – written to disk at import time
# ---------------------------------------------------------------------------
_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.jit
def _lineitem_qty_sum_kernel(
    l_partkey_ptr,
    l_suppkey_ptr,
    l_quantity_ptr,
    l_shipdate_ptr,
    date_lo,
    date_hi,
    key_table_ptr,   # int64[table_size * 2]: pk0,sk0, pk1,sk1, ...
    qty_out_ptr,     # float64[table_size]
    table_size,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    shipdate = tl.load(l_shipdate_ptr + offs, mask=mask, other=date_hi)
    keep = mask & (shipdate >= date_lo) & (shipdate < date_hi)

    partkey = tl.load(l_partkey_ptr + offs, mask=keep, other=-1)
    suppkey = tl.load(l_suppkey_ptr + offs, mask=keep, other=-1)
    quantity = tl.load(l_quantity_ptr + offs, mask=keep, other=0.0)

    combined = partkey * 200001 + suppkey
    h = combined % table_size

    found = tl.zeros([BLOCK_SIZE], dtype=tl.int1)
    for _probe in tl.static_range(32):
        active = keep & ~found
        slot_pk = tl.load(key_table_ptr + h * 2,     mask=active, other=-1)
        slot_sk = tl.load(key_table_ptr + h * 2 + 1, mask=active, other=-1)
        hit  = active & (slot_pk == partkey) & (slot_sk == suppkey)
        miss = active & (slot_pk == -1)
        tl.atomic_add(qty_out_ptr + h, quantity, mask=hit)
        found = found | hit | miss
        h = tl.where(active & ~found, (h + 1) % table_size, h)


@triton.jit
def _ps_filter_kernel(
    ps_partkey_ptr,
    ps_suppkey_ptr,
    ps_availqty_ptr,
    key_table_ptr,
    qty_table_ptr,
    table_size,
    out_mask_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    partkey  = tl.load(ps_partkey_ptr  + offs, mask=mask, other=-1)
    suppkey  = tl.load(ps_suppkey_ptr  + offs, mask=mask, other=-1)
    availqty = tl.load(ps_availqty_ptr + offs, mask=mask, other=0).to(tl.float64)

    combined = partkey * 200001 + suppkey
    h = combined % table_size

    found_qty = tl.zeros([BLOCK_SIZE], dtype=tl.float64)
    found     = tl.zeros([BLOCK_SIZE], dtype=tl.int1)
    for _probe in tl.static_range(32):
        active  = mask & ~found
        slot_pk = tl.load(key_table_ptr + h * 2,     mask=active, other=-1)
        slot_sk = tl.load(key_table_ptr + h * 2 + 1, mask=active, other=-1)
        hit     = active & (slot_pk == partkey) & (slot_sk == suppkey)
        miss    = active & (slot_pk == -1)
        qty     = tl.load(qty_table_ptr + h, mask=hit, other=0.0)
        found_qty = tl.where(hit, qty, found_qty)
        found   = found | hit | miss
        h = tl.where(active & ~found, (h + 1) % table_size, h)

    qualifies = mask & (found_qty > 0.0) & (availqty > 0.5 * found_qty)
    out_val = tl.where(qualifies,
                       tl.full([BLOCK_SIZE], 1, dtype=tl.int8),
                       tl.zeros([BLOCK_SIZE], dtype=tl.int8))
    tl.store(out_mask_ptr + offs, out_val, mask=mask)
'''


def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q20_triton_")
    path = os.path.join(tmpdir, "_q20_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q20_kernels", path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()

# Fixed block sizes – avoids autotune compilation latency
_BLOCK_LI = 4096   # lineitem kernel
_BLOCK_PS = 1024   # partsupp kernel


def _build_hash_table_np(
    pk_np: np.ndarray,
    sk_np: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, int]:
    """
    Vectorised numpy open-addressing hash table build.
    Returns key_table GPU tensor [table_size, 2] (int64) and table_size.
    """
    n = len(pk_np)
    if n == 0:
        tbl = torch.full((64, 2), -1, dtype=torch.int64, device=device)
        return tbl, 64

    table_size = int(2 ** int(np.ceil(np.log2(max(n * 3, 64)))))
    key_arr = np.full((table_size, 2), -1, dtype=np.int64)

    combined = (pk_np.astype(np.int64) * 200001 + sk_np.astype(np.int64))
    h = (combined % table_size).astype(np.int64)

    # Insert one-by-one but in numpy dtype (still a Python loop, but small n)
    for i in range(n):
        hi = int(h[i])
        while key_arr[hi, 0] != -1:
            hi = (hi + 1) % table_size
        key_arr[hi, 0] = int(pk_np[i])
        key_arr[hi, 1] = int(sk_np[i])

    tbl = torch.from_numpy(key_arr).to(device)
    return tbl, table_size


def _query_core(
    l_partkey: torch.Tensor,
    l_suppkey: torch.Tensor,
    l_quantity: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    ps_partkey: torch.Tensor,
    ps_suppkey: torch.Tensor,
    ps_availqty: torch.Tensor,
    s_suppkey: torch.Tensor,
    s_row_idx: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
    ps_pk_np: np.ndarray,
    ps_sk_np: np.ndarray,
) -> torch.Tensor:
    """
    Hot path (Triton).
    cuDF filtering already done by caller; this function does:
      - hash-table build over (ps_partkey, ps_suppkey)
      - fused lineitem scan: filter by shipdate + scatter sum(qty)
      - fused partsupp scan: threshold check
      - supplier isin
    """
    device = l_partkey.device
    n_ps = ps_partkey.shape[0]

    if n_ps == 0:
        return s_row_idx[:0]

    # Build hash table
    key_table, table_size = _build_hash_table_np(ps_pk_np, ps_sk_np, device)
    qty_table = torch.zeros(table_size, dtype=torch.float64, device=device)
    key_flat  = key_table.view(-1)

    # Kernel 1: lineitem scan
    n_li = l_partkey.shape[0]
    if n_li > 0:
        grid1 = (triton.cdiv(n_li, _BLOCK_LI),)
        _K._lineitem_qty_sum_kernel[grid1](
            l_partkey, l_suppkey, l_quantity, l_shipdate_days,
            shipdate_lo_days, shipdate_hi_days,
            key_flat, qty_table, table_size, n_li,
            BLOCK_SIZE=_BLOCK_LI,
        )

    # Kernel 2: partsupp filter
    out_mask = torch.zeros(n_ps, dtype=torch.int8, device=device)
    grid2 = (triton.cdiv(n_ps, _BLOCK_PS),)
    _K._ps_filter_kernel[grid2](
        ps_partkey, ps_suppkey, ps_availqty,
        key_flat, qty_table, table_size,
        out_mask, n_ps,
        BLOCK_SIZE=_BLOCK_PS,
    )

    qualifying_suppkeys = torch.unique(ps_suppkey[out_mask.bool()])
    supp_mask = torch.isin(s_suppkey, qualifying_suppkeys)
    return s_row_idx[supp_mask]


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
            SELECT ps_suppkey FROM partsupp
            WHERE ps_partkey IN (
                SELECT p_partkey FROM part WHERE p_name LIKE 'forest%')
            AND ps_availqty > (
                SELECT 0.5 * sum(l_quantity) FROM lineitem
                WHERE l_partkey = ps_partkey AND l_suppkey = ps_suppkey
                  AND l_shipdate >= DATE '1994-01-01'
                  AND l_shipdate < DATE '1995-01-01'))
        AND s_nationkey = n_nationkey AND n_name = 'CANADA'
        ORDER BY s_name;

    Description:
        TPC-H Q20.
        cuDF handles: string prefix filter (part), joins (part→partsupp,
        supplier→nation), final gather+sort.
        Triton (memory-bound fused scans):
          Kernel 1 – single pass over ~60M lineitem rows: shipdate filter in
          registers + atomic scatter of l_quantity into a GPU hash table.
          Kernel 2 – partsupp scan: hash-table lookup + 0.5× threshold check.
        No autotune → no JIT compilation delay on first call.

    Params:
        tables:      TPC-H tables as cudf.DataFrames.
        name_prefix: Prefix for part name LIKE filter.
        nation_name: Nation name for supplier filter.
        shipdate_lo: Inclusive lower bound on l_shipdate (YYYY-MM-DD).
        shipdate_hi: Exclusive upper bound on l_shipdate (YYYY-MM-DD).
    """
    df_supplier = tables["supplier"]
    df_nation   = tables["nation"]
    df_partsupp = tables["partsupp"]
    df_part     = tables["part"]
    df_lineitem = tables["lineitem"]

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # --- cuDF: part filter ---
    part_mask      = df_part["p_name"].str.startswith(name_prefix)
    filtered_part  = df_part[part_mask][["p_partkey"]]

    # --- cuDF: partsupp join ---
    filtered_partsupp = df_partsupp.merge(
        filtered_part, left_on="ps_partkey", right_on="p_partkey", how="inner"
    )[["ps_partkey", "ps_suppkey", "ps_availqty"]]

    # --- cuDF: supplier × nation ---
    nation_filtered    = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supplier_in_nation = df_supplier.merge(
        nation_filtered, left_on="s_nationkey", right_on="n_nationkey", how="inner"
    ).reset_index(drop=True)

    # --- Tensors: lineitem (full, filter in kernel) ---
    l_shipdate_days = torch.as_tensor(
        (df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32").to_cupy()
    )
    l_partkey_t  = torch.as_tensor(df_lineitem["l_partkey"].to_cupy(), dtype=torch.int64)
    l_suppkey_t  = torch.as_tensor(df_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)

    # --- Tensors: partsupp (already filtered) ---
    ps_partkey_t  = torch.as_tensor(filtered_partsupp["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_suppkey_t  = torch.as_tensor(filtered_partsupp["ps_suppkey"].to_cupy(), dtype=torch.int64)
    ps_availqty_t = torch.as_tensor(filtered_partsupp["ps_availqty"].to_cupy(), dtype=torch.int64)

    # numpy copies for hash-table build (avoids GPU→CPU round-trip inside core)
    ps_pk_np = filtered_partsupp["ps_partkey"].to_pandas().to_numpy(dtype=np.int64)
    ps_sk_np = filtered_partsupp["ps_suppkey"].to_pandas().to_numpy(dtype=np.int64)

    # --- Tensors: supplier ---
    s_suppkey_t = torch.as_tensor(supplier_in_nation["s_suppkey"].to_cupy(), dtype=torch.int64)
    s_row_idx_t = torch.arange(len(supplier_in_nation), dtype=torch.int64,
                               device=s_suppkey_t.device)

    # --- Triton hot path ---
    selected_idx_t = _query_core(
        l_partkey_t, l_suppkey_t, l_quantity_t, l_shipdate_days,
        ps_partkey_t, ps_suppkey_t, ps_availqty_t,
        s_suppkey_t, s_row_idx_t,
        shipdate_lo_days, shipdate_hi_days,
        ps_pk_np, ps_sk_np,
    )

    if selected_idx_t.numel() == 0:
        return cudf.DataFrame({
            "s_name":    cudf.Series([], dtype="object"),
            "s_address": cudf.Series([], dtype="object"),
        })

    selected_idx_list = selected_idx_t.cpu().numpy().tolist()
    result = supplier_in_nation.iloc[selected_idx_list][["s_name", "s_address"]]
    result = result.sort_values("s_name").reset_index(drop=True)
    return result
