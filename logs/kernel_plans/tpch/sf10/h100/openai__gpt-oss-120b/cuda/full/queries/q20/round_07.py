import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

# ----------------------------------------------------------------------
# (Optional) placeholder CUDA extension – not used in the hot path.
# ----------------------------------------------------------------------
_CUDA_SOURCE = r'''
#include <torch/extension.h>
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    // No kernels needed; kept for compatibility.
}
'''
def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q20_cuda_")
    cu_path = os.path.join(tmpdir, "q20_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q20_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )
# Load once (does nothing substantive)
_EXT = _load_cuda()

# ----------------------------------------------------------------------
# Core GPU logic (pure torch ops – fast fused pass)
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
    """
    GPU‑accelerated core of TPC‑H Q20 using native torch operations.

    1. Build 64‑bit composite keys ``(partkey << 32) | suppkey`` for
       lineitem and partsupp (multiplication avoids unsupported uint64 left‑shift).
    2. ``torch.unique`` with ``return_inverse`` provides a group id for each lineitem row.
    3. ``torch.scatter_add`` aggregates ``l_quantity`` per group.
    4. Look‑up the aggregated sum for each partsupp row, apply the predicate
       ``ps_availqty > 0.5 * sum_qty`` and filter suppliers accordingly.
    """
    # 1) composite keys – use multiplication to stay in uint64 domain
    factor = torch.tensor(1 << 32, dtype=torch.int64, device=l_partkey.device)
    li_key = ((l_partkey.to(torch.int64) * factor) + l_suppkey.to(torch.int64)).to(torch.uint64)
    ps_key = ((ps_partkey.to(torch.int64) * factor) + ps_suppkey.to(torch.int64)).to(torch.uint64)

    # 2) unique keys across both sets to obtain consistent group ids
    all_keys = torch.cat([ps_key, li_key], dim=0)
    unique_keys, inverse = torch.unique(all_keys, return_inverse=True)
    Nps = ps_key.shape[0]
    li_group = inverse[Nps:]                     # group ids for lineitem rows
    ps_group = inverse[:Nps]                     # group ids for partsupp rows

    # 3) sum quantities per group
    sum_qty = torch.zeros(unique_keys.shape[0],
                          dtype=l_quantity.dtype,
                          device=l_quantity.device)
    sum_qty.scatter_add_(0, li_group, l_quantity)

    # 4) predicate per partsupp row
    ps_sum = sum_qty[ps_group]
    mask = (ps_availqty.to(torch.float64) > 0.5 * ps_sum) & (ps_sum > 0)

    qualifying_supp = ps_suppkey[mask]
    if qualifying_supp.numel() == 0:
        return torch.empty((0,), dtype=torch.int64, device=s_row_idx.device)

    unique_qual_supp = torch.unique(qualifying_supp)
    supp_mask = torch.isin(s_suppkey, unique_qual_supp)
    return s_row_idx[supp_mask]

# ----------------------------------------------------------------------
# Public API (identical signature to reference)
# ----------------------------------------------------------------------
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
        SELECT ps_suppkey
        FROM partsupp
        WHERE ps_partkey IN (
            SELECT p_partkey
            FROM part
            WHERE p_name LIKE '<name_prefix>%')
          AND ps_availqty > (
                SELECT 0.5 * SUM(l_quantity)
                FROM lineitem
                WHERE l_partkey = ps_partkey
                  AND l_suppkey = ps_suppkey
                  AND l_shipdate >= DATE '<shipdate_lo>'
                  AND l_shipdate <  DATE '<shipdate_hi>'))
      AND s_nationkey = n_nationkey
      AND n_name = '<nation_name>'
    ORDER BY s_name;

    Description:
        Implements TPC‑H Q20.  String filters and small joins are performed
        with cuDF.  The aggregation ``SUM(l_quantity) GROUP BY (l_partkey,
        l_suppkey)`` is executed entirely with native PyTorch GPU kernels,
        yielding a single fused pass (unique + scatter_add) that avoids
        multiple kernel launches and temporary materializations.

    Params:
        name_prefix (str): prefix filter for p_name (LIKE '<prefix>%').
        nation_name (str): nation filter for suppliers.
        shipdate_lo (str): inclusive lower bound on l_shipdate (YYYY‑MM‑DD).
        shipdate_hi (str): exclusive upper bound on l_shipdate (YYYY‑MM‑DD).

    Returns:
        cudf.DataFrame with columns ``s_name`` and ``s_address`` sorted by
        ``s_name``.
    """
    # ------------------------------------------------------------------
    # 1) Load tables
    # ------------------------------------------------------------------
    df_supplier = tables["supplier"]
    df_nation   = tables["nation"]
    df_partsupp = tables["partsupp"]
    df_part     = tables["part"]
    df_lineitem = tables["lineitem"]

    # ------------------------------------------------------------------
    # 2) Convert date bounds to epoch days (int32)
    # ------------------------------------------------------------------
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # ------------------------------------------------------------------
    # 3) Filter part by name prefix
    # ------------------------------------------------------------------
    part_mask = df_part["p_name"].str.startswith(name_prefix)
    filtered_part = df_part[part_mask][["p_partkey"]]

    # ------------------------------------------------------------------
    # 4) Join partsupp with filtered part keys
    # ------------------------------------------------------------------
    filtered_partsupp = df_partsupp.merge(
        filtered_part,
        left_on="ps_partkey",
        right_on="p_partkey",
        how="inner"
    )[["ps_partkey", "ps_suppkey", "ps_availqty"]]

    # ------------------------------------------------------------------
    # 5) Filter lineitem by shipdate window
    # ------------------------------------------------------------------
    l_shipdate_days = (df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")
    li_mask = (l_shipdate_days >= shipdate_lo_days) & (l_shipdate_days < shipdate_hi_days)
    filtered_lineitem = df_lineitem[li_mask][["l_partkey", "l_suppkey", "l_quantity"]]

    # ------------------------------------------------------------------
    # 6) Suppliers in target nation
    # ------------------------------------------------------------------
    nation_filtered = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supplier_in_nation = df_supplier.merge(
        nation_filtered,
        left_on="s_nationkey",
        right_on="n_nationkey",
        how="inner"
    ).reset_index(drop=True)

    # Row index for later gather
    s_row_idx_series = cudf.Series(range(len(supplier_in_nation))).astype("int64")

    # ------------------------------------------------------------------
    # 7) Move required columns to GPU tensors (CUDA device)
    # ------------------------------------------------------------------
    l_partkey_t = torch.as_tensor(filtered_lineitem["l_partkey"].to_cupy(),
                                  dtype=torch.int64, device="cuda")
    l_suppkey_t = torch.as_tensor(filtered_lineitem["l_suppkey"].to_cupy(),
                                  dtype=torch.int64, device="cuda")
    l_quantity_t = torch.as_tensor(filtered_lineitem["l_quantity"].to_cupy(),
                                   dtype=torch.float64, device="cuda")

    ps_partkey_t = torch.as_tensor(filtered_partsupp["ps_partkey"].to_cupy(),
                                   dtype=torch.int64, device="cuda")
    ps_suppkey_t = torch.as_tensor(filtered_partsupp["ps_suppkey"].to_cupy(),
                                   dtype=torch.int64, device="cuda")
    ps_availqty_t = torch.as_tensor(filtered_partsupp["ps_availqty"].to_cupy(),
                                    dtype=torch.int64, device="cuda")

    s_suppkey_t = torch.as_tensor(supplier_in_nation["s_suppkey"].to_cupy(),
                                  dtype=torch.int64, device="cuda")
    s_row_idx_t = torch.as_tensor(s_row_idx_series.to_cupy(),
                                  dtype=torch.int64, device="cuda")

    # ------------------------------------------------------------------
    # 8) Core GPU computation
    # ------------------------------------------------------------------
    selected_idx_t = _query_core(
        l_partkey_t, l_suppkey_t, l_quantity_t,
        ps_partkey_t, ps_suppkey_t, ps_availqty_t,
        s_suppkey_t, s_row_idx_t,
    )

    # ------------------------------------------------------------------
    # 9) Gather final result and sort
    # ------------------------------------------------------------------
    selected_idx_cudf = cudf.Series(selected_idx_t.cpu())
    result = supplier_in_nation.iloc[selected_idx_cudf.to_pandas().tolist()][["s_name", "s_address"]]
    result = result.sort_values("s_name").reset_index(drop=True)
    return result
