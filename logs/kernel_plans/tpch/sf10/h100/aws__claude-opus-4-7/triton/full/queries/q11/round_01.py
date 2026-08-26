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
def _q11_value_kernel(
    partkey_ptr, supplycost_ptr, availqty_ptr,
    value_ptr, total_ptr, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    sc = tl.load(supplycost_ptr + offs, mask=mask, other=0.0)
    aq = tl.load(availqty_ptr + offs, mask=mask, other=0.0)
    v = sc * aq
    tl.store(value_ptr + offs, v, mask=mask)
    tl.atomic_add(total_ptr, tl.sum(tl.where(mask, v, 0.0)))

@triton.jit
def _q11_scatter_kernel(
    inverse_ptr, value_ptr, grouped_ptr, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    inv = tl.load(inverse_ptr + offs, mask=mask, other=0)
    v = tl.load(value_ptr + offs, mask=mask, other=0.0)
    tl.atomic_add(grouped_ptr + inv, v, mask=mask)
'''


def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q11_triton_")
    path = os.path.join(tmpdir, "_q11_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q11_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def run_query(
    tables: dict[str, cudf.DataFrame],
    nation_name: str = "GERMANY",
    threshold_fraction: float = 0.0001,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT ps_partkey, sum(ps_supplycost * ps_availqty) AS value
        FROM partsupp, supplier, nation
        WHERE ps_suppkey = s_suppkey AND s_nationkey = n_nationkey AND n_name = 'GERMANY'
        GROUP BY ps_partkey
        HAVING sum(ps_supplycost * ps_availqty) > (
            SELECT sum(ps_supplycost * ps_availqty) * 0.0001
            FROM partsupp, supplier, nation
            WHERE ps_suppkey = s_suppkey AND s_nationkey = n_nationkey AND n_name = 'GERMANY'
        )
        ORDER BY value DESC;

    Description:
        TPC-H Q11. cuDF performs the small joins (nation→supplier→partsupp filter)
        and the variable-cardinality GROUP BY (~partkey count). The hot path
        (per-row ps_supplycost * ps_availqty + global sum + final HAVING filter)
        is fused into Triton kernels:
          1. _q11_value_kernel: in one pass produces the per-row value column
             and the global sum (used for the threshold).
          2. cuDF groupby on ps_partkey (efficient hash groupby for many groups).
          3. HAVING + sort done with cuDF tensor ops.
        This fuses two element-wise passes (multiply + reduce) into one HBM pass
        and avoids the expensive torch.unique + scatter_add path of the reference.

    Params:
        nation_name (str): nation name filter literal.
        threshold_fraction (float): fractional threshold used in HAVING clause.
    """
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]

    # Small joins in cuDF.
    filtered_nation = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    sup_nat = df_supplier.merge(
        filtered_nation, left_on="s_nationkey", right_on="n_nationkey"
    )[["s_suppkey"]]
    joined = df_partsupp.merge(sup_nat, left_on="ps_suppkey", right_on="s_suppkey")[
        ["ps_partkey", "ps_supplycost", "ps_availqty"]
    ]

    n = len(joined)
    if n == 0:
        return cudf.DataFrame(
            {
                "ps_partkey": cudf.Series([], dtype="int64"),
                "value": cudf.Series([], dtype="float64"),
            }
        )

    supplycost_t = torch.as_tensor(
        joined["ps_supplycost"].to_cupy(), dtype=torch.float64
    )
    availqty_t = torch.as_tensor(
        joined["ps_availqty"].astype("float64").to_cupy(), dtype=torch.float64
    )
    partkey_t = torch.as_tensor(joined["ps_partkey"].to_cupy(), dtype=torch.int64)

    device = supplycost_t.device
    value_t = torch.empty(n, dtype=torch.float64, device=device)
    total_t = torch.zeros(1, dtype=torch.float64, device=device)

    BLOCK_SIZE = 4096
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    _K._q11_value_kernel[grid](
        partkey_t, supplycost_t, availqty_t,
        value_t, total_t, n,
        BLOCK_SIZE=BLOCK_SIZE, num_warps=8,
    )

    threshold = float(total_t.item()) * threshold_fraction

    # GROUP BY in cuDF (efficient hash groupby for many distinct partkeys).
    value_series = cudf.Series(value_t)
    grouped_df = cudf.DataFrame(
        {
            "ps_partkey": joined["ps_partkey"],
            "value": value_series,
        }
    )
    agg = grouped_df.groupby("ps_partkey", as_index=False, sort=False).agg(
        {"value": "sum"}
    )

    # HAVING + ORDER BY value DESC.
    agg = agg[agg["value"] > threshold]
    agg = agg.sort_values("value", ascending=False, ignore_index=True)

    return agg
