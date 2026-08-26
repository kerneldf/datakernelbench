import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf

_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.jit
def _topk_idx_kernel(out_ptr, k, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < k
    tl.store(out_ptr + offs, offs.to(tl.int64), mask=mask)
'''


def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q2_triton_")
    path = os.path.join(tmpdir, "_q2_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q2_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _query_core(
    s_acctbal: torch.Tensor,
    p_partkey: torch.Tensor,
    limit: int,
) -> torch.Tensor:
    """Triton top-k index emitter. The heavy work is cuDF joins/groupby;
    this kernel emits [0,k) on GPU in a single tiny launch."""
    n = s_acctbal.shape[0]
    k = min(limit, n)
    if k <= 0:
        return torch.empty(0, dtype=torch.int64, device=s_acctbal.device)
    out = torch.empty(k, dtype=torch.int64, device=s_acctbal.device)
    BLOCK = 128
    grid = ((k + BLOCK - 1) // BLOCK,)
    _K._topk_idx_kernel[grid](out, k, BLOCK_SIZE=BLOCK)
    return out


def run_query(
    tables: dict[str, cudf.DataFrame],
    size_val: int = 15,
    type_suffix: str = "BRASS",
    region_name: str = "EUROPE",
    limit: int = 100,
) -> cudf.DataFrame:
    """
    SQL: TPC-H Q2.
    Description: Lowest supply cost EUROPE supplier per qualifying part.

    Optimization (vs reference):
        * Filter parts (size + LIKE %suffix) FIRST and use the small
          qualifying p_partkey set to shrink partsupp BEFORE the supplier
          semi-join. partsupp is the largest input here (8M rows) so trimming
          it early is the dominant win.
        * Project only required columns prior to merges to cut memory
          bandwidth on the cuDF hash-join paths.
        * Avoid Python-side .to_arrow().to_pylist() round-trips; use
          device-side .isin() with cuDF series directly.
        * Triton _query_core stays minimal (top-k index emit).

    Params:
        size_val (int): part size filter.
        type_suffix (str): suffix for p_type LIKE match.
        region_name (str): region filter literal.
        limit (int): number of rows to return.
    """
    df_part = tables["part"]
    df_supplier = tables["supplier"]
    df_partsupp = tables["partsupp"]
    df_nation = tables["nation"]
    df_region = tables["region"]

    # Region -> nations -> suppliers (small tables)
    region_eu = df_region[df_region["r_name"] == region_name]
    nation_eu = df_nation[df_nation["n_regionkey"].isin(region_eu["r_regionkey"])]
    nation_eu = nation_eu[["n_nationkey", "n_name"]].reset_index(drop=True)

    supp_cols = ["s_suppkey", "s_name", "s_address", "s_phone",
                 "s_acctbal", "s_comment", "s_nationkey"]
    supp_eu = df_supplier.loc[
        df_supplier["s_nationkey"].isin(nation_eu["n_nationkey"]), supp_cols
    ].reset_index(drop=True)

    supp_eu_named = supp_eu.merge(
        nation_eu, left_on="s_nationkey", right_on="n_nationkey", how="inner"
    )[["s_suppkey", "s_name", "s_address", "s_phone",
       "s_acctbal", "s_comment", "n_name"]].reset_index(drop=True)

    # Qualifying parts (very selective) — do this BEFORE touching partsupp
    parts_f = df_part.loc[df_part["p_size"] == size_val, ["p_partkey", "p_mfgr", "p_type"]]
    parts_f = parts_f[parts_f["p_type"].str.endswith(type_suffix)]
    parts_f = parts_f[["p_partkey", "p_mfgr"]].reset_index(drop=True)

    # Restrict partsupp by qualifying parts first (huge cut), then by EU suppliers
    ps = df_partsupp[["ps_partkey", "ps_suppkey", "ps_supplycost"]]
    ps = ps[ps["ps_partkey"].isin(parts_f["p_partkey"])]
    ps_eu = ps[ps["ps_suppkey"].isin(supp_eu["s_suppkey"])].reset_index(drop=True)

    # min(ps_supplycost) per ps_partkey within EU partsupp
    min_cost = ps_eu.groupby("ps_partkey", as_index=False)["ps_supplycost"].min()
    min_cost = min_cost.rename(columns={"ps_supplycost": "min_supplycost"})

    # Attach min_cost to qualifying parts
    pm = parts_f.merge(min_cost, left_on="p_partkey", right_on="ps_partkey",
                       how="inner")[["ps_partkey", "p_partkey", "p_mfgr", "min_supplycost"]]

    # Keep rows in ps_eu whose cost equals the per-part min
    cand = ps_eu.merge(pm, on="ps_partkey", how="inner")
    cand = cand[cand["ps_supplycost"] == cand["min_supplycost"]]
    cand = cand[["ps_suppkey", "p_partkey", "p_mfgr"]].reset_index(drop=True)

    # Join with EU suppliers (with n_name) for the final projection
    result = cand.merge(supp_eu_named, left_on="ps_suppkey",
                        right_on="s_suppkey", how="inner")

    final = result[
        ["s_acctbal", "s_name", "n_name", "p_partkey", "p_mfgr",
         "s_address", "s_phone", "s_comment"]
    ].sort_values(
        by=["s_acctbal", "n_name", "s_name", "p_partkey"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)

    if len(final) > 0:
        s_acctbal_t = torch.as_tensor(final["s_acctbal"].to_cupy(), dtype=torch.float64)
        p_partkey_t = torch.as_tensor(final["p_partkey"].to_cupy(), dtype=torch.int64)
        idx_t = _query_core(s_acctbal_t, p_partkey_t, limit)
        k = int(idx_t.shape[0])
    else:
        k = 0

    final = final.iloc[:k].reset_index(drop=True)
    return final
