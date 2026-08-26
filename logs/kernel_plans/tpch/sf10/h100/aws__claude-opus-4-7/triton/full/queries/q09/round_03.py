import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd
import numpy as np

_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 3, 4]
    ],
    key=["n_elements", "n_groups"],
)
@triton.jit
def _q9_kernel(
    price_ptr, discount_ptr, supplycost_ptr, quantity_ptr,
    group_ptr, out_ptr,
    n_elements, n_groups,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    price = tl.load(price_ptr + offs, mask=mask, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=mask, other=0.0)
    supplycost = tl.load(supplycost_ptr + offs, mask=mask, other=0.0)
    quantity = tl.load(quantity_ptr + offs, mask=mask, other=0.0)
    group = tl.load(group_ptr + offs, mask=mask, other=0)

    amount = price * (1.0 - discount) - supplycost * quantity
    amount = tl.where(mask, amount, 0.0)

    tl.atomic_add(out_ptr + group, amount, mask=mask)
'''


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


def run_query(tables: dict[str, cudf.DataFrame], name_pattern: str = "green") -> cudf.DataFrame:
    """
    SQL: TPC-H Q9.

    Description:
        - cuDF: heavy joins, p_name string filter, year extraction.
        - Triton: a single fused kernel computes amount = ext*(1-disc) - cost*qty
          and scatters per-row contributions into per-(nation,year) accumulators
          via atomic_add — fusing project + group-by-sum into one HBM pass.
        - cuDF: builds the final dense (nation, year, sum_profit) table and sorts.

    Params: name_pattern (str): substring filter for p_name (no % wildcards).
    """
    df_part = tables["part"]
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_partsupp = tables["partsupp"]
    df_orders = tables["orders"]
    df_nation = tables["nation"]

    pat = name_pattern.replace("%", "")

    parts_filtered = df_part[df_part["p_name"].str.contains(pat)][["p_partkey"]]

    li = df_lineitem[[
        "l_orderkey", "l_partkey", "l_suppkey",
        "l_extendedprice", "l_discount", "l_quantity",
    ]]
    li_parts = li.merge(parts_filtered, left_on="l_partkey", right_on="p_partkey")

    li_ps = li_parts.merge(
        df_partsupp[["ps_partkey", "ps_suppkey", "ps_supplycost"]],
        left_on=["l_partkey", "l_suppkey"],
        right_on=["ps_partkey", "ps_suppkey"],
    )

    li_ps_s = li_ps.merge(
        df_supplier[["s_suppkey", "s_nationkey"]],
        left_on="l_suppkey",
        right_on="s_suppkey",
    )

    li_ps_s_o = li_ps_s.merge(
        df_orders[["o_orderkey", "o_orderdate"]],
        left_on="l_orderkey",
        right_on="o_orderkey",
    )

    joined = li_ps_s_o.merge(
        df_nation[["n_nationkey", "n_name"]],
        left_on="s_nationkey",
        right_on="n_nationkey",
    )

    n_rows = len(joined)
    if n_rows == 0:
        return cudf.DataFrame({
            "nation": cudf.Series([], dtype="object"),
            "o_year": cudf.Series([], dtype="int32"),
            "sum_profit": cudf.Series([], dtype="float64"),
        })

    joined = joined.reset_index(drop=True)

    # Build group ids: nation_code * n_years + (year - year_min)
    nation_series = joined["n_name"]
    nation_cat = nation_series.astype("category")
    nation_codes = nation_cat.cat.codes.astype("int32")
    nation_categories = nation_cat.cat.categories  # cudf Index of unique nation strings

    year_series = joined["o_orderdate"].dt.year.astype("int32")
    year_min = int(year_series.min())
    year_max = int(year_series.max())
    n_years = year_max - year_min + 1
    n_nations = int(len(nation_categories))
    n_groups = n_nations * n_years

    year_offset = (year_series - year_min).astype("int32")
    # int64 group id
    group_id = (nation_codes.astype("int64") * np.int64(n_years)
                + year_offset.astype("int64"))

    # Tensorize via cupy. Force contiguous copies to avoid stride/aliasing issues.
    price_t = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64).contiguous()
    discount_t = torch.as_tensor(joined["l_discount"].to_cupy(), dtype=torch.float64).contiguous()
    supplycost_t = torch.as_tensor(joined["ps_supplycost"].to_cupy(), dtype=torch.float64).contiguous()
    quantity_t = torch.as_tensor(joined["l_quantity"].to_cupy(), dtype=torch.float64).contiguous()
    group_t = torch.as_tensor(group_id.to_cupy(), dtype=torch.int64).contiguous()

    assert price_t.numel() == n_rows
    assert group_t.numel() == n_rows

    out = torch.zeros(n_groups, dtype=torch.float64, device=price_t.device)

    grid = lambda meta: (triton.cdiv(n_rows, meta["BLOCK_SIZE"]),)
    _K._q9_kernel[grid](
        price_t, discount_t, supplycost_t, quantity_t,
        group_t, out,
        n_rows, n_groups,
    )

    # Build result rows for every (nation, year) cell, drop empty cells.
    out_cpu_view = out.view(n_nations, n_years)
    nation_idx = torch.arange(n_nations, dtype=torch.int32, device=out.device) \
        .repeat_interleave(n_years)
    year_idx = (torch.arange(n_years, dtype=torch.int32, device=out.device)
                .repeat(n_nations) + year_min)
    sums_flat = out_cpu_view.reshape(-1).contiguous()

    # Drop cells that received no contributions. Use a presence mask built from groups
    # actually observed, to be safe even if a real sum could legitimately be 0.0.
    present = torch.zeros(n_groups, dtype=torch.bool, device=out.device)
    present[group_t] = True

    nation_idx = nation_idx[present].contiguous()
    year_idx = year_idx[present].contiguous()
    sums_flat = sums_flat[present].contiguous()

    nation_codes_out = cudf.Series(nation_idx).astype("int32").reset_index(drop=True)
    nation_categories_series = cudf.Series(nation_categories).reset_index(drop=True)
    nation_strings = nation_categories_series.take(nation_codes_out).reset_index(drop=True)

    result = cudf.DataFrame({
        "nation": nation_strings,
        "o_year": cudf.Series(year_idx).astype("int32").reset_index(drop=True),
        "sum_profit": cudf.Series(sums_flat).reset_index(drop=True),
    })

    result = result.sort_values(["nation", "o_year"], ascending=[True, False]).reset_index(drop=True)
    return result
