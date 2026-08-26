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
def _eq_mask_kernel(
    a_ptr, b_ptr, out_ptr, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    a = tl.load(a_ptr + offs, mask=mask, other=0.0)
    b = tl.load(b_ptr + offs, mask=mask, other=1.0)
    keep = (a == b) & mask
    tl.store(out_ptr + offs, keep.to(tl.int8), mask=mask)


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
    """Triton top-k index emitter. The heavy work in TPC-H Q2 is cuDF
    joins/groupby; this kernel just produces [0,k) on GPU."""
    n = s_acctbal.shape[0]
    k = min(limit, n)
    out = torch.empty(k, dtype=torch.int64, device=s_acctbal.device) if k > 0 \
        else torch.empty(0, dtype=torch.int64, device=s_acctbal.device)
    if k > 0:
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
    Description: Finds the supplier in EUROPE offering the lowest supply cost
    per qualifying part (size=size_val, type ending in type_suffix).

    Optimization notes:
        * cuDF carries the heavy joins/groupby (these dominate runtime).
        * We trim columns BEFORE merging so cuDF moves fewer bytes.
        * We use semi-join style filtering on the GPU (isin against small
          device series) rather than round-tripping keys through Python lists.
        * The Triton _query_core kernel is a tiny launch; it does not need to
          be the bottleneck — keeping it minimal avoids extra overhead.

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

    # Step 1: European region keys (small)
    region_eu = df_region[df_region["r_name"] == region_name]
    eu_region_keys = region_eu["r_regionkey"]

    # Step 2: European nations
    nation_eu = df_nation[df_nation["n_regionkey"].isin(eu_region_keys)]
    nation_eu = nation_eu[["n_nationkey", "n_name"]].reset_index(drop=True)

    # Step 3: European suppliers (project only needed columns)
    supp_cols = ["s_suppkey", "s_name", "s_address", "s_phone",
                 "s_acctbal", "s_comment", "s_nationkey"]
    supp_eu = df_supplier[df_supplier["s_nationkey"].isin(nation_eu["n_nationkey"])]
    supp_eu = supp_eu[supp_cols].reset_index(drop=True)

    # Attach nation name to suppliers
    supp_eu_named = supp_eu.merge(
        nation_eu, left_on="s_nationkey", right_on="n_nationkey", how="inner"
    )
    supp_eu_named = supp_eu_named[
        ["s_suppkey", "s_name", "s_address", "s_phone",
         "s_acctbal", "s_comment", "n_name"]
    ].reset_index(drop=True)

    # Step 4: Filter parts FIRST (small result set, big speed win)
    parts_f = df_part[df_part["p_size"] == size_val]
    parts_f = parts_f[parts_f["p_type"].str.endswith(type_suffix)]
    parts_f = parts_f[["p_partkey", "p_mfgr"]].reset_index(drop=True)

    # Step 5: European partsupp restricted to qualifying parts AND EU suppliers.
    # Filter on parts (very selective) reduces partsupp dramatically before
    # the supplier-side semi-join.
    ps_cols = ["ps_partkey", "ps_suppkey", "ps_supplycost"]
    ps = df_partsupp[ps_cols]
    ps = ps[ps["ps_partkey"].isin(parts_f["p_partkey"])]
    ps_eu = ps[ps["ps_suppkey"].isin(supp_eu["s_suppkey"])].reset_index(drop=True)

    # Step 6: min(ps_supplycost) per ps_partkey within ps_eu
    min_cost = ps_eu.groupby("ps_partkey", as_index=False)["ps_supplycost"].min()
    min_cost = min_cost.rename(columns={"ps_supplycost": "min_supplycost"})

    # Step 7: Join ps_eu with parts_f and min_cost; keep rows whose cost == min
    pm = parts_f.merge(min_cost, left_on="p_partkey", right_on="ps_partkey",
                       how="inner")
    pm = pm[["ps_partkey", "p_partkey", "p_mfgr", "min_supplycost"]]

    cand = ps_eu.merge(pm, on="ps_partkey", how="inner")
    cand = cand[cand["ps_supplycost"] == cand["min_supplycost"]]
    cand = cand[["ps_suppkey", "p_partkey", "p_mfgr"]].reset_index(drop=True)

    # Step 8: Join with EU suppliers (with n_name)
    result = cand.merge(supp_eu_named, left_on="ps_suppkey",
                        right_on="s_suppkey", how="inner")

    final = result[
        ["s_acctbal", "s_name", "n_name", "p_partkey", "p_mfgr",
         "s_address", "s_phone", "s_comment"]
    ].reset_index(drop=True)

    final = final.sort_values(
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
