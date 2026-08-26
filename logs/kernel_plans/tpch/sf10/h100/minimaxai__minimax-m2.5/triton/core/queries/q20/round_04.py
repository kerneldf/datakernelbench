import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd

# ----------------------------------------------------------------------
# Triton kernels – write to disk on import (required pattern)
# ----------------------------------------------------------------------
_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.jit
def _agg_kernel(part_ptr, supp_ptr, qty_ptr, out_part, out_supp, out_qty, N, mask):
    MIX_CONST = 0x9e3779b97f4a7c15
    pid = tl.program_id(0)
    offs = pid * 1024 + tl.arange(0, 1024)
    m = offs < N

    pk = tl.load(part_ptr + offs, mask=m, other=0)
    sk = tl.load(supp_ptr + offs, mask=m, other=0)
    q = tl.load(qty_ptr + offs, mask=m, other=0.0)

    key = pk ^ (sk * MIX_CONST)
    h = key & mask

    for _ in range(16):
        cur = tl.load(out_part + h, mask=m, other=0)
        old = tl.atomic_cas(out_part + h, 0, pk)
        if old == 0:
            tl.store(out_supp + h, sk)
            tl.store(out_qty + h, q)
            break
        elif old == pk:
            cur_sk = tl.load(out_supp + h, mask=m, other=0)
            if cur_sk == sk:
                tl.atomic_add(out_qty + h, q)
                break
        h = (h + 1) & mask

@triton.jit
def _lookup_kernel(ps_pk, ps_sk, ht_pk, ht_sk, ht_qty, out, N, mask):
    MIX_CONST = 0x9e3779b97f4a7c15
    pid = tl.program_id(0)
    offs = pid * 1024 + tl.arange(0, 1024)
    m = offs < N

    pk = tl.load(ps_pk + offs, mask=m, other=0)
    sk = tl.load(ps_sk + offs, mask=m, other=0)

    key = pk ^ (sk * MIX_CONST)
    h = key & mask

    acc = tl.zeros(1, tl.float64)
    for _ in range(16):
        cur_pk = tl.load(ht_pk + h, mask=m, other=0)
        cur_sk = tl.load(ht_sk + h, mask=m, other=0)
        match = (cur_pk == pk) & (cur_sk == sk) & m
        val = tl.load(ht_qty + h, mask=match, other=0.0)
        acc = tl.where(match, val, acc)
        h = (h + 1) & mask
    tl.store(out + offs, acc, mask=m)
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q20_triton_")
    path = os.path.join(tmpdir, "_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()

# ----------------------------------------------------------------------
# Launch helpers
# ----------------------------------------------------------------------
def _build_hash(l_partkey, l_suppkey, l_quantity):
    N = l_partkey.shape[0]
    size = 1 << max(24, (N * 2).bit_length())
    ht_pk = torch.zeros(size, dtype=torch.int64, device=l_partkey.device)
    ht_sk = torch.zeros(size, dtype=torch.int64, device=l_partkey.device)
    ht_qty = torch.zeros(size, dtype=torch.float64, device=l_partkey.device)
    mask = size - 1
    grid = (triton.cdiv(N, 1024),)
    _K._agg_kernel[grid](l_partkey, l_suppkey, l_quantity, ht_pk, ht_sk, ht_qty, N, mask, num_warps=4)
    return ht_pk, ht_sk, ht_qty, mask

def _lookup(ps_partkey, ps_suppkey, ht_pk, ht_sk, ht_qty, mask):
    N = ps_partkey.shape[0]
    out = torch.empty(N, dtype=torch.float64, device=ps_partkey.device)
    grid = (triton.cdiv(N, 1024),)
    _K._lookup_kernel[grid](ps_partkey, ps_suppkey, ht_pk, ht_sk, ht_qty, out, N, mask, num_warps=4)
    return out

# ----------------------------------------------------------------------
# Core compute (public API fixed)
# ----------------------------------------------------------------------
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
    """Hash‑table aggregation in Triton (faster than torch.unique+scatter)."""
    ht_pk, ht_sk, ht_qty, mask = _build_hash(l_partkey, l_suppkey, l_quantity)
    ps_sum = _lookup(ps_partkey, ps_suppkey, ht_pk, ht_sk, ht_qty, mask)
    mask_pred = (ps_availqty.to(torch.float64) > 0.5 * ps_sum) & (ps_sum > 0)
    qual_supp = ps_suppkey[mask_pred]
    uniq = torch.unique(qual_supp)
    supp_ok = torch.isin(s_suppkey, uniq)
    return s_row_idx[supp_ok]

# ----------------------------------------------------------------------
# run_query (verbatim from reference, except fixed arange)
# ----------------------------------------------------------------------
def run_query(
    tables: dict[str, cudf.DataFrame],
    name_prefix: str = "forest",
    nation_name: str = "CANADA",
    shipdate_lo: str = "1994-01-01",
    shipdate_hi: str = "1995-01-01",
) -> cudf.DataFrame:
    """SQL: TPC-H Q20 (suppliers with excess inventory for forest parts)."""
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
    s_row_idx_series = cudf.Series(range(len(supplier_in_nation)), dtype="int64")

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
