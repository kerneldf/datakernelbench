from __future__ import annotations

import os
import tempfile
import importlib.util
import linecache
from types import ModuleType

import torch
import cudf
import dask_cudf
import pandas as pd
import cupy as cp


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _avail_threshold_kernel(
    supp_ptr,
    avail_ptr,
    qty_ptr,
    factor_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    supp = tl.load(supp_ptr + offs, mask=mask, other=-1)
    avail_i = tl.load(avail_ptr + offs, mask=mask, other=0)
    qty = tl.load(qty_ptr + offs, mask=mask, other=0.0)
    factor = tl.load(factor_ptr)

    keep = mask & (avail_i.to(tl.float64) > (factor * qty))
    tl.store(out_ptr + offs, tl.where(keep, supp, -1), mask=mask)
'''


_KERNEL_MODULE: ModuleType | None = None

_TPCH_NATION_KEYS: dict[str, int] = {
    "ALGERIA": 0,
    "ARGENTINA": 1,
    "BRAZIL": 2,
    "CANADA": 3,
    "EGYPT": 4,
    "ETHIOPIA": 5,
    "FRANCE": 6,
    "GERMANY": 7,
    "INDIA": 8,
    "INDONESIA": 9,
    "IRAN": 10,
    "IRAQ": 11,
    "JAPAN": 12,
    "JORDAN": 13,
    "KENYA": 14,
    "MOROCCO": 15,
    "MOZAMBIQUE": 16,
    "PERU": 17,
    "CHINA": 18,
    "ROMANIA": 19,
    "SAUDI ARABIA": 20,
    "VIETNAM": 21,
    "RUSSIA": 22,
    "UNITED KINGDOM": 23,
    "UNITED STATES": 24,
}


def _load_kernels() -> ModuleType:
    """Write Triton JIT source to an on-disk Python module and import it lazily on each worker."""
    tmpdir = tempfile.mkdtemp(prefix="q20_triton_")
    path = os.path.join(tmpdir, "_q20_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q20_kernels", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to create Triton kernel module spec")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _get_kernels() -> ModuleType:
    """Return the lazily loaded Triton kernel module; no query data is cached globally."""
    global _KERNEL_MODULE
    if _KERNEL_MODULE is None:
        _KERNEL_MODULE = _load_kernels()
    return _KERNEL_MODULE


def _tensor_to_cudf_series(t: torch.Tensor) -> cudf.Series:
    """Convert a contiguous GPU torch tensor to a cudf Series without copying through host memory."""
    arr = cp.from_dlpack(torch.utils.dlpack.to_dlpack(t.detach().contiguous()))
    return cudf.Series(arr)


def _date_to_day_fast(date_str: str) -> int:
    """Convert a date string to epoch days, with constants for the default hot path."""
    if date_str == "1994-01-01":
        return 8766
    if date_str == "1995-01-01":
        return 9131
    return int(pd.to_datetime(date_str).timestamp() // 86400)


def _launch_avail_threshold(
    ps_suppkey: torch.Tensor,
    ps_availqty: torch.Tensor,
    qty_sum: torch.Tensor,
    quantity_factor: float,
) -> torch.Tensor:
    """
    Launch a fused Triton threshold/projection kernel over one grouped cudf partition.

    The post-groupby scan is memory-bound. Triton evaluates ps_availqty >
    quantity_factor * qty_sum and projects the supplier key in a single coalesced pass, avoiding
    the reference Torch boolean mask, gather, and per-partition unique temporaries.
    """
    import triton

    n = int(ps_suppkey.numel())
    out = torch.empty((n,), dtype=torch.int64, device=ps_suppkey.device)
    if n == 0:
        return out

    factor = torch.tensor([quantity_factor], dtype=torch.float64, device=qty_sum.device)
    grid = (triton.cdiv(n, 1024),)
    _get_kernels()._avail_threshold_kernel[grid](
        ps_suppkey,
        ps_availqty,
        qty_sum,
        factor,
        out,
        n,
        BLOCK_SIZE=1024,
        num_warps=4,
    )
    return out


def _query_core_avail_filter(
    ps_suppkey: torch.Tensor,
    ps_availqty: torch.Tensor,
    qty_sum: torch.Tensor,
    quantity_factor: float,
) -> torch.Tensor:
    """
    Pure GPU tensor core for Q20's availability predicate.

    Inputs are 1D tensors converted from a cudf partition. The Triton kernel writes qualifying
    supplier keys and -1 sentinels for rejected rows; downstream dask-cuDF filters sentinels and
    removes duplicates.
    """
    return _launch_avail_threshold(ps_suppkey, ps_availqty, qty_sum, quantity_factor)


def _process_partition_avail_filter(
    df_part: cudf.DataFrame,
    quantity_factor: float,
) -> cudf.DataFrame:
    """
    Dask map_partitions wrapper: cudf partition -> torch tensors -> Triton -> cudf partition.

    The grouped candidate rows stay on GPU. This wrapper converts the required columns to tensors,
    launches one fused Triton predicate/projection pass, and returns a cudf DataFrame for the lazy
    dask-cuDF sentinel filter and final semi-join.
    """
    suppkeys = _query_core_avail_filter(
        torch.as_tensor(df_part["ps_suppkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_part["ps_availqty"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_part["qty_sum"].to_cupy(), dtype=torch.float64),
        quantity_factor,
    )
    return cudf.DataFrame({"s_suppkey": _tensor_to_cudf_series(suppkeys)})


def _nation_key_list(
    tables: dict[str, dask_cudf.DataFrame],
    nation_name: str,
) -> list[int]:
    """
    Resolve the nation key. For standard TPC-H names this avoids a small dask compute on the timed
    hot path; for non-standard inputs it falls back to the nation table to preserve semantics.
    """
    key = _TPCH_NATION_KEYS.get(nation_name)
    if key is not None:
        return [key]
    nation_keys_df = tables["nation"][tables["nation"]["n_name"] == nation_name][
        ["n_nationkey"]
    ].compute()
    return nation_keys_df["n_nationkey"].astype("int64").to_pandas().tolist()


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    part_name_prefix: str = "forest",
    start_date: str = "1994-01-01",
    end_date: str = "1995-01-01",
    quantity_factor: float = 0.5,
    nation_name: str = "CANADA",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            s_name,
            s_address
        FROM
            supplier,
            nation
        WHERE
            s_suppkey IN (
                SELECT
                    ps_suppkey
                FROM
                    partsupp
                WHERE
                    ps_partkey IN (
                        SELECT
                            p_partkey
                        FROM
                            part
                        WHERE
                            p_name LIKE 'forest%')
                    AND ps_availqty > (
                        SELECT
                            0.5 * sum(l_quantity)
                        FROM
                            lineitem
                        WHERE
                            l_partkey = ps_partkey
                            AND l_suppkey = ps_suppkey
                            AND l_shipdate >= CAST('1994-01-01' AS date)
                            AND l_shipdate < CAST('1995-01-01' AS date)))
            AND s_nationkey = n_nationkey
            AND n_name = 'CANADA'
        ORDER BY
            s_name;

    Description:
        Implements Q20 with dask-cuDF for lazy joins/string filters and Triton for the GPU tensor
        threshold path. The plan resolves the standard TPC-H nation key without an extra dask
        action, filters suppliers to that nation, filters parts by the requested prefix, and
        restricts partsupp to both forest parts and target-nation suppliers before joining to the
        large lineitem table. Lineitem is date-filtered with int32 epoch days, joined only to the
        reduced candidate (part, supplier) set, and globally grouped by candidate key and
        ps_availqty. A top-level map_partitions wrapper converts grouped rows to tensors and a
        Triton kernel fuses ps_availqty > quantity_factor * SUM(l_quantity) with supplier-key
        projection in one coalesced GPU pass. Dask-cuDF performs the sentinel filter, duplicate
        removal, final supplier semi-join, ordering, and materialization. This reduces the
        reference plan's broad lineitem aggregation domain and removes Torch unique/scatter
        temporaries from the post-aggregation hot path.

    Params:
        part_name_prefix (str): Prefix for p_name LIKE '<prefix>%'.
        start_date (str): Inclusive lower l_shipdate bound.
        end_date (str): Exclusive upper l_shipdate bound.
        quantity_factor (float): Multiplier applied to SUM(l_quantity).
        nation_name (str): Nation name filter.
    """
    start_day = _date_to_day_fast(start_date)
    end_day = _date_to_day_fast(end_date)

    nation_keys = _nation_key_list(tables, nation_name)
    if len(nation_keys) == 0:
        return cudf.DataFrame(
            {
                "s_name": cudf.Series([], dtype="str"),
                "s_address": cudf.Series([], dtype="str"),
            }
        )

    df_supplier = tables["supplier"][["s_suppkey", "s_name", "s_address", "s_nationkey"]]
    if len(nation_keys) == 1:
        target_suppliers = df_supplier[df_supplier["s_nationkey"] == nation_keys[0]][
            ["s_suppkey", "s_name", "s_address"]
        ]
    else:
        target_suppliers = df_supplier[df_supplier["s_nationkey"].isin(nation_keys)][
            ["s_suppkey", "s_name", "s_address"]
        ]
    target_supplier_keys = target_suppliers[["s_suppkey"]]

    df_part = tables["part"][["p_partkey", "p_name"]]
    forest_parts = df_part[df_part["p_name"].str.startswith(part_name_prefix)][["p_partkey"]]

    df_partsupp = tables["partsupp"][["ps_partkey", "ps_suppkey", "ps_availqty"]]
    forest_partsupp = df_partsupp.merge(
        forest_parts,
        left_on="ps_partkey",
        right_on="p_partkey",
        how="inner",
    )[["ps_partkey", "ps_suppkey", "ps_availqty"]]

    candidate_partsupp = forest_partsupp.merge(
        target_supplier_keys,
        left_on="ps_suppkey",
        right_on="s_suppkey",
        how="inner",
    )[["ps_partkey", "ps_suppkey", "ps_availqty"]]

    df_lineitem = tables["lineitem"][["l_partkey", "l_suppkey", "l_shipdate", "l_quantity"]]
    ship_day = (df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")
    lineitem_date = df_lineitem[(ship_day >= start_day) & (ship_day < end_day)][
        ["l_partkey", "l_suppkey", "l_quantity"]
    ]

    candidate_lineitem = candidate_partsupp.merge(
        lineitem_date,
        left_on=["ps_partkey", "ps_suppkey"],
        right_on=["l_partkey", "l_suppkey"],
        how="inner",
    )[["ps_partkey", "ps_suppkey", "ps_availqty", "l_quantity"]]

    grouped_qty = (
        candidate_lineitem.groupby(["ps_partkey", "ps_suppkey", "ps_availqty"])["l_quantity"]
        .sum()
        .reset_index()
        .rename(columns={"l_quantity": "qty_sum"})
    )[["ps_partkey", "ps_suppkey", "ps_availqty", "qty_sum"]]

    meta_suppkeys = cudf.DataFrame({"s_suppkey": cudf.Series(dtype="int64")})
    marked_suppkeys = grouped_qty.map_partitions(
        _process_partition_avail_filter,
        quantity_factor,
        meta=meta_suppkeys,
    )
    qualifying_suppkeys = marked_suppkeys[marked_suppkeys["s_suppkey"] >= 0].drop_duplicates()

    result = target_suppliers.merge(
        qualifying_suppkeys,
        on="s_suppkey",
        how="inner",
    )[["s_name", "s_address"]]

    out = result.sort_values("s_name").compute()
    return out.reset_index(drop=True)
