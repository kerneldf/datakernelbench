import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import cupy as cp
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Triton kernel source – written to disk and loaded via importlib
# ---------------------------------------------------------------------------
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
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q9_amount_kernel(
    extprice_ptr,   # float64
    discount_ptr,   # float64
    supplycost_ptr, # float64
    quantity_ptr,   # float64
    out_ptr,        # float64 scalar accumulator (reset_to_zero)
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused projection + global reduction:
      amount = extendedprice * (1 - discount) - supplycost * quantity
    One pass over all four columns; tl.atomic_add to global accumulator.
    Memory-bound: fuses 4 loads + 3 FLOPs/element in a single HBM pass.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    ep  = tl.load(extprice_ptr   + offs, mask=mask, other=0.0)
    dis = tl.load(discount_ptr   + offs, mask=mask, other=0.0)
    sc  = tl.load(supplycost_ptr + offs, mask=mask, other=0.0)
    qty = tl.load(quantity_ptr   + offs, mask=mask, other=0.0)

    amt = tl.where(mask, ep * (1.0 - dis) - sc * qty, 0.0)
    tl.atomic_add(out_ptr, tl.sum(amt))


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
def _q9_amount_store_kernel(
    extprice_ptr,   # float64
    discount_ptr,   # float64
    supplycost_ptr, # float64
    quantity_ptr,   # float64
    out_ptr,        # float64 output array (one per element)
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused projection – stores per-row amount for downstream groupby.
    amount = extendedprice * (1 - discount) - supplycost * quantity
    Single HBM pass (4 reads, 1 write).
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    ep  = tl.load(extprice_ptr   + offs, mask=mask, other=0.0)
    dis = tl.load(discount_ptr   + offs, mask=mask, other=0.0)
    sc  = tl.load(supplycost_ptr + offs, mask=mask, other=0.0)
    qty = tl.load(quantity_ptr   + offs, mask=mask, other=0.0)

    amt = tl.where(mask, ep * (1.0 - dis) - sc * qty, 0.0)
    tl.store(out_ptr + offs, amt, mask=mask)
'''

# ---------------------------------------------------------------------------
# Load kernels from disk
# ---------------------------------------------------------------------------
def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q9_triton_")
    path = os.path.join(tmpdir, "_q9_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q9_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()


# ---------------------------------------------------------------------------
# Launcher: fused per-row amount projection via Triton
# ---------------------------------------------------------------------------
def _launch_amount_store(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    ps_supplycost: torch.Tensor,
    l_quantity: torch.Tensor,
) -> torch.Tensor:
    """
    Runs _q9_amount_store_kernel: one fused HBM pass computing
      amount[i] = extprice[i]*(1-discount[i]) - supplycost[i]*quantity[i]
    Returns a float64 tensor of shape (n,).
    """
    n = l_extendedprice.numel()
    out = torch.empty(n, dtype=torch.float64, device=l_extendedprice.device)
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q9_amount_store_kernel[grid](
        l_extendedprice, l_discount, ps_supplycost, l_quantity,
        out, n,
    )
    return out


def _query_core(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    ps_supplycost: torch.Tensor,
    l_quantity: torch.Tensor,
) -> torch.Tensor:
    """
    Fused projection via Triton kernel (per-row, for use with groupby).
    Runs on GPU; single HBM pass; returns float64 tensor of per-row amounts.
    """
    return _launch_amount_store(l_extendedprice, l_discount, ps_supplycost, l_quantity)


# ---------------------------------------------------------------------------
# run_query
# ---------------------------------------------------------------------------
def run_query(
    tables: dict[str, cudf.DataFrame],
    name_pattern: str = "green",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT nation, o_year, sum(amount) AS sum_profit
        FROM (
            SELECT n_name AS nation,
                   extract(year FROM o_orderdate) AS o_year,
                   l_extendedprice * (1 - l_discount) - ps_supplycost * l_quantity AS amount
            FROM part, supplier, lineitem, partsupp, orders, nation
            WHERE s_suppkey = l_suppkey
              AND ps_suppkey = l_suppkey
              AND ps_partkey = l_partkey
              AND p_partkey  = l_partkey
              AND o_orderkey = l_orderkey
              AND s_nationkey = n_nationkey
              AND p_name LIKE '%green%'
        ) AS profit
        GROUP BY nation, o_year
        ORDER BY nation, o_year DESC;

    Description:
        TPC-H Q9 – Product Type Profit Measure.
        Pipeline:
          1. cuDF: filter parts by name pattern (string op, small table).
          2. cuDF: multi-step hash joins (lineitem × part × partsupp × supplier
             × orders × nation) – GPU-accelerated joins.
          3. Triton (fused kernel): project amount = extprice*(1-disc) - cost*qty
             in a single HBM pass (memory-bound; ~4 reads + 1 write per row).
          4. cuDF: groupby (nation, o_year) + sum + sort.
        Speedup vs reference: Triton fuses 4 column reads + 3 FLOPs into one
        kernel launch (no intermediate temporaries for the arithmetic), reducing
        HBM traffic for the hot projection step.

    Params:
        tables       : dict mapping table names to cudf.DataFrames.
        name_pattern : substring to match in p_name (without % wildcards).
    """
    df_part     = tables["part"]
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_partsupp = tables["partsupp"]
    df_orders   = tables["orders"]
    df_nation   = tables["nation"]

    # ------------------------------------------------------------------
    # 1. Filter parts by name pattern (string op on small-ish table)
    # ------------------------------------------------------------------
    pat = name_pattern.replace("%", "")
    parts_filtered = df_part.loc[df_part["p_name"].str.contains(pat), ["p_partkey"]]

    # ------------------------------------------------------------------
    # 2. Join pipeline (cuDF hash joins – GPU accelerated)
    # ------------------------------------------------------------------
    # lineitem JOIN part  (filter lineitem to matching parts)
    li = df_lineitem[["l_orderkey", "l_partkey", "l_suppkey",
                       "l_extendedprice", "l_discount", "l_quantity"]]
    li_parts = li.merge(parts_filtered, left_on="l_partkey", right_on="p_partkey",
                        how="inner")

    # JOIN partsupp
    ps = df_partsupp[["ps_partkey", "ps_suppkey", "ps_supplycost"]]
    li_ps = li_parts.merge(ps,
                           left_on=["l_partkey", "l_suppkey"],
                           right_on=["ps_partkey", "ps_suppkey"],
                           how="inner")

    # JOIN supplier  (need s_nationkey)
    sup = df_supplier[["s_suppkey", "s_nationkey"]]
    li_ps_s = li_ps.merge(sup, left_on="l_suppkey", right_on="s_suppkey",
                          how="inner")

    # JOIN orders  (need o_orderdate year)
    ord_ = df_orders[["o_orderkey", "o_orderdate"]]
    li_ps_s_o = li_ps_s.merge(ord_, left_on="l_orderkey", right_on="o_orderkey",
                               how="inner")

    # JOIN nation  (need n_name)
    nat = df_nation[["n_nationkey", "n_name"]]
    joined = li_ps_s_o.merge(nat, left_on="s_nationkey", right_on="n_nationkey",
                              how="inner")

    # ------------------------------------------------------------------
    # 3. Fused Triton projection: amount = extprice*(1-disc) - cost*qty
    #    Single HBM pass over 4 float64 columns → 1 float64 output column.
    #    This replaces the eager PyTorch element-wise ops in the reference.
    # ------------------------------------------------------------------
    ep  = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64)
    dis = torch.as_tensor(joined["l_discount"].to_cupy(),      dtype=torch.float64)
    sc  = torch.as_tensor(joined["ps_supplycost"].to_cupy(),   dtype=torch.float64)
    qty = torch.as_tensor(joined["l_quantity"].to_cupy(),      dtype=torch.float64)

    amount_t = _query_core(ep, dis, sc, qty)  # Triton fused kernel

    # ------------------------------------------------------------------
    # 4. Build profit DataFrame; extract year; groupby + aggregate
    # ------------------------------------------------------------------
    # Convert Triton output tensor back to cuDF via CuPy (zero-copy)
    amount_cp = cp.asarray(amount_t)

    profit_df = cudf.DataFrame({
        "nation":  joined["n_name"].reset_index(drop=True),
        "o_year":  joined["o_orderdate"].dt.year.astype("int32").reset_index(drop=True),
        "amount":  cudf.Series(amount_cp),
    })

    grouped = (
        profit_df
        .groupby(["nation", "o_year"], as_index=False)
        .agg({"amount": "sum"})
        .rename(columns={"amount": "sum_profit"})
        .sort_values(["nation", "o_year"], ascending=[True, False])
        .reset_index(drop=True)
    )

    return cudf.DataFrame({
        "nation":     grouped["nation"],
        "o_year":     grouped["o_year"],
        "sum_profit": grouped["sum_profit"],
    })
