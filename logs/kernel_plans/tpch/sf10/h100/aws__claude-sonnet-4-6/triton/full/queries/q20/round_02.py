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
# Triton kernel source
# ---------------------------------------------------------------------------
_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["qty_out_ptr"],
)
@triton.jit
def _lineitem_qty_sum_kernel(
    l_partkey_ptr,
    l_suppkey_ptr,
    l_quantity_ptr,
    l_shipdate_ptr,
    date_lo,
    date_hi,
    key_table_ptr,   # int64[table_size, 2] flattened: pk, sk interleaved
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

    for _probe in tl.static_range(48):
        active = keep & ~found
        slot_pk = tl.load(key_table_ptr + h * 2,     mask=active, other=-1)
        slot_sk = tl.load(key_table_ptr + h * 2 + 1, mask=active, other=-1)
        hit = active & (slot_pk == partkey) & (slot_sk == suppkey)
        tl.atomic_add(qty_out_ptr + h, quantity, mask=hit)
        found = found | hit
        empty = active & (slot_pk == -1)
        found = found | empty
        h = tl.where(active & ~found, (h + 1) % table_size, h)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [512, 1024, 2048]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
)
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

    partkey = tl.load(ps_partkey_ptr + offs, mask=mask, other=-1)
    suppkey = tl.load(ps_suppkey_ptr + offs, mask=mask, other=-1)
    availqty = tl.load(ps_availqty_ptr + offs, mask=mask, other=0).to(tl.float64)

    combined = partkey * 200001 + suppkey
    h = combined % table_size

    found_qty = tl.zeros([BLOCK_SIZE], dtype=tl.float64)
    found = tl.zeros([BLOCK_SIZE], dtype=tl.int1)

    for _probe in tl.static_range(48):
        active = mask & ~found
        slot_pk = tl.load(key_table_ptr + h * 2,     mask=active, other=-1)
        slot_sk = tl.load(key_table_ptr + h * 2 + 1, mask=active, other=-1)
        hit = active & (slot_pk == partkey) & (slot_sk == suppkey)
        qty = tl.load(qty_table_ptr + h, mask=hit, other=0.0)
        found_qty = tl.where(hit, qty, found_qty)
        empty = active & (slot_pk == -1)
        found = found | hit | empty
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
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _build_hash_table_gpu(
    partkeys: torch.Tensor,
    suppkeys: torch.Tensor,
) -> tuple[torch.Tensor, int]:
    """
    Build open-addressing hash table on CPU, transfer to GPU.
    Returns key_table (GPU int64[table_size, 2]) and table_size.
    """
    n = partkeys.shape[0]
    if n == 0:
        return torch.full((64, 2), -1, dtype=torch.int64, device=partkeys.device), 64

    table_size = int(2 ** np.ceil(np.log2(max(n * 3, 64))))

    pk_cpu = partkeys.cpu().numpy().astype(np.int64)
    sk_cpu = suppkeys.cpu().numpy().astype(np.int64)

    key_arr = np.full((table_size, 2), -1, dtype=np.int64)

    for i in range(n):
        combined = pk_cpu[i] * 200001 + sk_cpu[i]
        h = int(combined) % table_size
        while key_arr[h, 0] != -1:
            h = (h + 1) % table_size
        key_arr[h, 0] = pk_cpu[i]
        key_arr[h, 1] = sk_cpu[i]

    key_table_gpu = torch.as_tensor(key_arr, dtype=torch.int64).cuda()
    return key_table_gpu, table_size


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
) -> torch.Tensor:
    """
    Fused Triton hot path:
    1. Build hash table over (ps_partkey, ps_suppkey).
    2. Kernel 1: scan lineitem, filter by shipdate, scatter sum(l_quantity).
    3. Kernel 2: scan partsupp, check ps_availqty > 0.5 * sum_qty.
    4. Intersect qualifying suppkeys with nation suppliers.
    """
    device = l_partkey.device
    n_ps = ps_partkey.shape[0]

    if n_ps == 0:
        return s_row_idx[:0]

    # Build hash table from partsupp (ps_partkey, ps_suppkey)
    key_table, table_size = _build_hash_table_gpu(ps_partkey, ps_suppkey)
    qty_table = torch.zeros(table_size, dtype=torch.float64, device=device)

    # Kernel 1: accumulate l_quantity sums
    n_li = l_partkey.shape[0]
    if n_li > 0:
        grid1 = lambda meta: (triton.cdiv(n_li, meta["BLOCK_SIZE"]),)
        _K._lineitem_qty_sum_kernel[grid1](
            l_partkey, l_suppkey, l_quantity, l_shipdate_days,
            shipdate_lo_days, shipdate_hi_days,
            key_table.view(-1),
            qty_table,
            table_size,
            n_li,
        )

    # Kernel 2: filter partsupp
    out_mask = torch.zeros(n_ps, dtype=torch.int8, device=device)
    grid2 = lambda meta: (triton.cdiv(n_ps, meta["BLOCK_SIZE"]),)
    _K._ps_filter_kernel[grid2](
        ps_partkey, ps_suppkey, ps_availqty,
        key_table.view(-1),
        qty_table,
        table_size,
        out_mask,
        n_ps,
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
        TPC-H Q20. cuDF: string prefix filter, part→partsupp join, supplier→nation join.
        Triton: two fused memory-bound scan kernels — (1) lineitem shipdate filter +
        scatter-add l_quantity into a GPU hash table; (2) partsupp threshold check.
        Avoids multiple cuDF groupby/merge passes on the 60M-row lineitem table.

    Params:
        tables:      TPC-H tables as cudf.DataFrames.
        name_prefix: Prefix for part name filter (LIKE '<prefix>%').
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

    # cuDF: part filter
    part_mask = df_part["p_name"].str.startswith(name_prefix)
    filtered_part = df_part[part_mask][["p_partkey"]]

    # cuDF: partsupp join
    filtered_partsupp = df_partsupp.merge(
        filtered_part, left_on="ps_partkey", right_on="p_partkey", how="inner"
    )[["ps_partkey", "ps_suppkey", "ps_availqty"]]

    # cuDF: supplier × nation filter
    nation_filtered = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supplier_in_nation = df_supplier.merge(
        nation_filtered, left_on="s_nationkey", right_on="n_nationkey", how="inner"
    ).reset_index(drop=True)

    # Tensors: lineitem (full table, filter in kernel)
    l_shipdate_days = torch.as_tensor(
        (df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32").to_cupy()
    )
    l_partkey_t  = torch.as_tensor(df_lineitem["l_partkey"].to_cupy(), dtype=torch.int64)
    l_suppkey_t  = torch.as_tensor(df_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)

    # Tensors: partsupp (already filtered)
    ps_partkey_t  = torch.as_tensor(filtered_partsupp["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_suppkey_t  = torch.as_tensor(filtered_partsupp["ps_suppkey"].to_cupy(), dtype=torch.int64)
    ps_availqty_t = torch.as_tensor(filtered_partsupp["ps_availqty"].to_cupy(), dtype=torch.int64)

    # Tensors: supplier
    s_suppkey_t = torch.as_tensor(supplier_in_nation["s_suppkey"].to_cupy(), dtype=torch.int64)
    s_row_idx_t = torch.arange(len(supplier_in_nation), dtype=torch.int64, device=s_suppkey_t.device)

    selected_idx_t = _query_core(
        l_partkey_t, l_suppkey_t, l_quantity_t, l_shipdate_days,
        ps_partkey_t, ps_suppkey_t, ps_availqty_t,
        s_suppkey_t, s_row_idx_t,
        shipdate_lo_days, shipdate_hi_days,
    )

    if selected_idx_t.numel() == 0:
        return cudf.DataFrame({"s_name": cudf.Series([], dtype="object"),
                               "s_address": cudf.Series([], dtype="object")})

    selected_idx_np = selected_idx_t.cpu().numpy().tolist()
    result = supplier_in_nation.iloc[selected_idx_np][["s_name", "s_address"]]
    result = result.sort_values("s_name").reset_index(drop=True)
    return result
