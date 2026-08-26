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

    # scatter atomic add by group id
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
    SQL: SELECT nation, o_year, sum(amount) AS sum_profit FROM (SELECT n_name AS nation,
         extract(year FROM o_orderdate) AS o_year,
         l_extendedprice * (1 - l_discount) - ps_supplycost * l_quantity AS amount
         FROM part, supplier, lineitem, partsupp, orders, nation
         WHERE s_suppkey = l_suppkey AND ps_suppkey = l_suppkey AND ps_partkey = l_partkey
         AND p_partkey = l_partkey AND o_orderkey = l_orderkey AND s_nationkey = n_nationkey
         AND p_name LIKE '%green%') AS profit
         GROUP BY nation, o_year ORDER BY nation, o_year DESC.

    Description: TPC-H Q9 - Product Type Profit Measure.
        - cuDF performs the heavy joins (lineitem x partsupp x supplier x orders x nation),
          string filtering on p_name, and the year extraction.
        - A single fused Triton kernel computes amount = ext*(1-disc) - cost*qty AND
          scatters it directly into per-(nation,year) accumulators via atomic_add,
          fusing project + group-by-sum into one HBM pass.
        - Final small dense table (n_nations * n_years) is materialized & sorted in cuDF.

    Params: name_pattern (str): substring filter for part name (without % wildcards).
    """
    df_part = tables["part"]
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_partsupp = tables["partsupp"]
    df_orders = tables["orders"]
    df_nation = tables["nation"]

    pat = name_pattern.replace("%", "")

    # 1) Filter parts by name pattern
    parts_filtered = df_part[df_part["p_name"].str.contains(pat)][["p_partkey"]]

    # 2) Joins (cuDF). Project minimal columns to keep bandwidth low.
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

    # 3) Build per-row group id from (nation, o_year).
    # Materialize compact int codes for nation, and integer year.
    nation_series = joined["n_name"]
    nation_cat = nation_series.astype("category")
    # In cuDF categorical: codes are int32, categories are the unique nation strings
    nation_codes = nation_cat.cat.codes.astype("int32")
    nation_categories = nation_cat.cat.categories  # cudf.Index of strings

    year_series = joined["o_orderdate"].dt.year.astype("int32")

    # Find year range
    year_min = int(year_series.min())
    year_max = int(year_series.max())
    n_years = year_max - year_min + 1
    n_nations = int(len(nation_categories))
    n_groups = n_nations * n_years

    # group_id = nation_code * n_years + (year - year_min)
    year_offset = (year_series - year_min).astype("int32")
    group_id = (nation_codes.astype("int64") * np.int64(n_years)
                + year_offset.astype("int64")).astype("int64")

    # 4) Tensorize columns
    price_t = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64)
    discount_t = torch.as_tensor(joined["l_discount"].to_cupy(), dtype=torch.float64)
    supplycost_t = torch.as_tensor(joined["ps_supplycost"].to_cupy(), dtype=torch.float64)
    quantity_t = torch.as_tensor(joined["l_quantity"].to_cupy(), dtype=torch.float64)
    group_t = torch.as_tensor(group_id.to_cupy(), dtype=torch.int64)

    # 5) Fused project + group-by-sum kernel
    out = torch.zeros(n_groups, dtype=torch.float64, device=price_t.device)

    grid = lambda meta: (triton.cdiv(n_rows, meta["BLOCK_SIZE"]),)
    _K._q9_kernel[grid](
        price_t, discount_t, supplycost_t, quantity_t,
        group_t, out,
        n_rows, n_groups,
    )

    # 6) Build dense (nation, year) table from `out`, drop empty cells, sort.
    # Reshape result to (n_nations, n_years)
    out_2d = out.view(n_nations, n_years)

    # Build index columns on GPU
    nation_idx = torch.arange(n_nations, dtype=torch.int32, device=out.device) \
        .repeat_interleave(n_years)
    year_idx = (torch.arange(n_years, dtype=torch.int32, device=out.device)
                .repeat(n_nations) + year_min)
    sums_flat = out_2d.reshape(-1)

    # Filter out groups with zero sum (typically empty combinations)
    nonzero_mask = sums_flat != 0.0
    if bool(nonzero_mask.any().item()):
        nation_idx = nation_idx[nonzero_mask]
        year_idx = year_idx[nonzero_mask]
        sums_flat = sums_flat[nonzero_mask]

    nation_codes_out = cudf.Series(nation_idx).astype("int32")
    # Map codes back to nation strings via categorical
    nation_strings = cudf.Series(
        cudf.core.column.build_categorical_column(
            categories=nation_categories,
            codes=nation_codes_out._column,
            mask=None,
            size=len(nation_codes_out),
            ordered=False,
        )
    ).astype("str") if False else None

    # Simpler: take nation strings from categories via gather
    nation_categories_series = cudf.Series(nation_categories)
    nation_strings = nation_categories_series.iloc[nation_codes_out.to_arrow().to_pylist()] \
        if False else nation_categories_series.take(nation_codes_out)

    result = cudf.DataFrame({
        "nation": nation_strings.reset_index(drop=True),
        "o_year": cudf.Series(year_idx).astype("int32").reset_index(drop=True),
        "sum_profit": cudf.Series(sums_flat).reset_index(drop=True),
    })

    result = result.sort_values(["nation", "o_year"], ascending=[True, False]).reset_index(drop=True)

    return result
