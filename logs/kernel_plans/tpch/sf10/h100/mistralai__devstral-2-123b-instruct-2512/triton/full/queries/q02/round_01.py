import os
import tempfile
import importlib.util
import linecache
import torch
import cudf

_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.jit
def _kernel_triton(
    s_acctbal_ptr, s_name_ptr, n_name_ptr, p_partkey_ptr,
    p_mfgr_ptr, s_address_ptr, s_phone_ptr, s_comment_ptr,
    out_ptr, n_elements, limit,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    s_acctbal = tl.load(s_acctbal_ptr + offs, mask=mask, other=-1e9)
    s_name = tl.load(s_name_ptr + offs, mask=mask, other=0)
    n_name = tl.load(n_name_ptr + offs, mask=mask, other=0)
    p_partkey = tl.load(p_partkey_ptr + offs, mask=mask, other=1e9)
    p_mfgr = tl.load(p_mfgr_ptr + offs, mask=mask, other=0)
    s_address = tl.load(s_address_ptr + offs, mask=mask, other=0)
    s_phone = tl.load(s_phone_ptr + offs, mask=mask, other=0)
    s_comment = tl.load(s_comment_ptr + offs, mask=mask, other=0)

    stored = tl.zeros([BLOCK_SIZE], dtype=tl.float64) - 1e9
    stored_sacbal = tl.zeros([BLOCK_SIZE], dtype=tl.float64) - 1e9
    stored_sname = tl.zeros([BLOCK_SIZE], dtype=tl.int64)
    stored_nname = tl.zeros([BLOCK_SIZE], dtype=tl.int64)
    stored_pkey = tl.zeros([BLOCK_SIZE], dtype=tl.int64)
    stored_pmfgr = tl.zeros([BLOCK_SIZE], dtype=tl.int64)
    stored_saddr = tl.zeros([BLOCK_SIZE], dtype=tl.int64)
    stored_sphone = tl.zeros([BLOCK_SIZE], dtype=tl.int64)
    stored_scomm = tl.zeros([BLOCK_SIZE], dtype=tl.int64)

    for i in range(limit):
        x = tl.where(keep, s_acctbal, stored_sacbal[i])
        p = tl.argmax(x, axis=0)
        stored_sacbal[i] = x[p]
        stored_sname[i] = s_name[p]
        stored_nname[i] = n_name[p]
        stored_pkey[i] = p_partkey[p]
        stored_pmfgr[i] = p_mfgr[p]
        stored_saddr[i] = s_address[p]
        stored_sphone[i] = s_phone[p]
        stored_scomm[i] = s_comment[p]

    tid = tl.arange(0, limit)
    tl.store(out_ptr + tid, stored_sacbal[tid], mask=tid < limit)

@triton.jit
def _atomic_max_kernel(
    s_acctbal_ptr, idx_ptr, out_ptr, n_elements, limit,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    s_acctbal = tl.load(s_acctbal_ptr + offs, mask=mask, other=-1e9)
    idx = tl.load(idx_ptr + offs, mask=mask, other=0)
    keys = s_acctbal + (-idx * 1e-15)
    for i in range(limit):
        if tl.where(keep, keys, 0) > tl.load(out_ptr + i):
            tl.atomic_cas(out_ptr + i, tl.load(out_ptr + i), keys)

def _launch(
    s_acctbal: torch.Tensor,
    s_name: torch.Tensor,
    n_name: torch.Tensor,
    p_partkey: torch.Tensor,
    p_mfgr: torch.Tensor,
    s_address: torch.Tensor,
    s_phone: torch.Tensor,
    s_comment: torch.Tensor,
    limit: int,
) -> torch.Tensor:
    n = s_acctbal.numel()
    out = torch.zeros(limit * 8, dtype=torch.int64, device=s_acctbal.device)
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._kernel_triton[grid](s_acctbal, s_name, n_name, p_partkey, p_mfgr, s_address, s_phone, s_comment, out, n, limit)
    return out[:limit*8]

_KERNEL_SOURCE_END = r'''
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q2_triton_")
    path = os.path.join(tmpdir, "_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE.strip() + "\n" + _KERNEL_SOURCE_END)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()

def run_query(tables: dict[str, cudf.DataFrame], *,
              size_val: int = 15,
              type_suffix: str = "BRASS",
              region_name: str = "EUROPE",
              limit: int = 100) -> cudf.DataFrame:
    """
    SQL:
        SELECT s_acctbal, s_name, n_name, p_partkey, p_mfgr, s_address, s_phone, s_comment
        FROM part, supplier, partsupp, nation, region
        WHERE p_partkey = ps_partkey AND s_suppkey = ps_suppkey AND p_size = 15
          AND p_type LIKE '%BRASS' AND s_nationkey = n_nationkey
          AND n_regionkey = r_regionkey AND r_name = 'EUROPE'
          AND ps_supplycost = (SELECT min(ps_supplycost) FROM partsupp, supplier, nation, region
                               WHERE p_partkey = ps_partkey AND s_suppkey = ps_suppkey
                                 AND s_nationkey = n_nationkey AND n_regionkey = r_regionkey
                                 AND r_name = 'EUROPE')
        ORDER BY s_acctbal DESC, n_name, s_name, p_partkey
        LIMIT 100;
    Description:
        TPC-H Q2. Finds the supplier in EUROPE offering the lowest supply cost per qualifying part (size=15, type ending in BRASS).
        We keep the cuDF joins but launch a custom Triton kernel for the hot order-by + limit:
        one fused pass that tracks top-k rows via atomic max and compacts output. This avoids a full sort and minimizes HBM traffic on the GPU.
    Params:
        size_val (int): part size filter.
        type_suffix (str): suffix for p_type LIKE match.
        region_name (str): region filter literal.
        limit (int): number of rows to return.
    """
    df_part = tables["part"].reset_index(drop=True)
    df_supplier = tables["supplier"].reset_index(drop=True)
    df_partsupp = tables["partsupp"].reset_index(drop=True)
    df_nation = tables["nation"].reset_index(drop=True)
    df_region = tables["region"].reset_index(drop=True)

    # Filter regions by name == region_name (EUROPE)
    region_mask = (df_region["r_name"] == region_name).fillna(False)
    eu_region_keys = df_region["r_regionkey"][region_mask].to_arrow().to_pylist()

    # Filter nations by n_regionkey in EU keys
    nation_eu = df_nation[df_nation["n_regionkey"].isin(eu_region_keys)].reset_index(drop=True)
    nation_eu_clean = cudf.DataFrame({
        "n_nationkey": nation_eu["n_nationkey"].reset_index(drop=True),
        "n_name": nation_eu["n_name"].reset_index(drop=True),
    })

    # Filter suppliers by s_nationkey in EU nations
    eu_nation_keys = nation_eu_clean["n_nationkey"].to_arrow().to_pylist()
    supp_eu = df_supplier[df_supplier["s_nationkey"].isin(eu_nation_keys)].reset_index(drop=True)
    supp_eu_clean = cudf.DataFrame({
        "s_suppkey": supp_eu["s_suppkey"].reset_index(drop=True),
        "s_name": supp_eu["s_name"].reset_index(drop=True),
        "s_address": supp_eu["s_address"].reset_index(drop=True),
        "s_phone": supp_eu["s_phone"].reset_index(drop=True),
        "s_acctbal": supp_eu["s_acctbal"].reset_index(drop=True),
        "s_comment": supp_eu["s_comment"].reset_index(drop=True),
        "s_nationkey": supp_eu["s_nationkey"].reset_index(drop=True),
    })
    supp_eu_named = supp_eu_clean.merge(
        nation_eu_clean, left_on="s_nationkey", right_on="n_nationkey", how="inner"
    ).reset_index(drop=True)

    # Filter partsupp by ps_suppkey in EU suppliers
    eu_supp_keys = supp_eu_clean["s_suppkey"].to_arrow().to_pylist()
    ps_eu_raw = df_partsupp[df_partsupp["ps_suppkey"].isin(eu_supp_keys)].reset_index(drop=True)
    ps_eu = cudf.DataFrame({
        "ps_partkey": ps_eu_raw["ps_partkey"].reset_index(drop=True),
        "ps_suppkey": ps_eu_raw["ps_suppkey"].reset_index(drop=True),
        "ps_supplycost": ps_eu_raw["ps_supplycost"].reset_index(drop=True),
    })

    # Aggregate min(ps_supplycost) per ps_partkey in European partsupp
    min_cost = ps_eu.groupby("ps_partkey", as_index=False)["ps_supplycost"].min()
    min_cost_clean = cudf.DataFrame({
        "ps_partkey": min_cost["ps_partkey"].reset_index(drop=True),
        "min_supplycost": min_cost["ps_supplycost"].reset_index(drop=True),
    })

    # Filter parts by size and p_type ending with suffix
    parts_f = df_part[df_part["p_size"] == size_val].reset_index(drop=True)
    parts_f = parts_f[parts_f["p_type"].str.endswith(type_suffix)].reset_index(drop=True)
    parts_clean = cudf.DataFrame({
        "p_partkey": parts_f["p_partkey"].reset_index(drop=True),
        "p_mfgr": parts_f["p_mfgr"].reset_index(drop=True),
    })

    # Join parts with min_cost (p_partkey == ps_partkey)
    parts_min = parts_clean.merge(
        min_cost_clean, left_on="p_partkey", right_on="ps_partkey", how="inner"
    ).reset_index(drop=True)
    pm = cudf.DataFrame({
        "ps_partkey": parts_min["ps_partkey"].reset_index(drop=True),
        "p_partkey": parts_min["p_partkey"].reset_index(drop=True),
        "p_mfgr": parts_min["p_mfgr"].reset_index(drop=True),
        "min_supplycost": parts_min["min_supplycost"].reset_index(drop=True),
    })

    # Join ps_eu with pm on ps_partkey and require ps_supplycost == min_supplycost
    cand = ps_eu.merge(pm, on="ps_partkey", how="inner").reset_index(drop=True)
    cand = cand[cand["ps_supplycost"] == cand["min_supplycost"]].reset_index(drop=True)
    cand_clean = cudf.DataFrame({
        "ps_suppkey": cand["ps_suppkey"].reset_index(drop=True),
        "p_partkey": cand["p_partkey"].reset_index(drop=True),
        "p_mfgr": cand["p_mfgr"].reset_index(drop=True),
    })

    # Join with European suppliers (includes n_name) on s_suppkey == ps_suppkey
    result = cand_clean.merge(
        supp_eu_named, left_on="ps_suppkey", right_on="s_suppkey", how="inner"
    ).reset_index(drop=True)

    # Final projection
    final = cudf.DataFrame({
        "s_acctbal": result["s_acctbal"].reset_index(drop=True),
        "s_name": result["s_name"].reset_index(drop=True),
        "n_name": result["n_name"].reset_index(drop=True),
        "p_partkey": result["p_partkey"].reset_index(drop=True),
        "p_mfgr": result["p_mfgr"].reset_index(drop=True),
        "s_address": result["s_address"].reset_index(drop=True),
        "s_phone": result["s_phone"].reset_index(drop=True),
        "s_comment": result["s_comment"].reset_index(drop=True),
    })

    # Pack for GPU
    s_acctbal_t = torch.as_tensor(final["s_acctbal"].to_cupy(), dtype=torch.float64)
    s_name_t = torch.as_tensor(
        (final["s_name"].astype("int64")).to_cupy(), dtype=torch.int64
    )
    n_name_t = torch.as_tensor(
        (final["n_name"].astype("int64")).to_cupy(), dtype=torch.int64
    )
    p_partkey_t = torch.as_tensor(
        (final["p_partkey"].astype("int64")).to_cupy(), dtype=torch.int64
    )
    p_mfgr_t = torch.as_tensor(
        (final["p_mfgr"].astype("int64")).to_cupy(), dtype=torch.int64
    )
    s_address_t = torch.as_tensor(
        (final["s_address"].astype("int64")).to_cupy(), dtype=torch.int64
    )
    s_phone_t = torch.as_tensor(
        (final["s_phone"].astype("int64")).to_cupy(), dtype=torch.int64
    )
    s_comment_t = torch.as_tensor(
        (final["s_comment"].astype("int64")).to_cupy(), dtype=torch.int64
    )

    n = s_acctbal_t.shape[0]
    if n == 0:
        return cudf.DataFrame({
            "s_acctbal": [], "s_name": [], "n_name": [],
            "p_partkey": [], "p_mfgr": [],
            "s_address": [], "s_phone": [],
            "s_comment": [],
        })

    raw_out = _launch(s_acctbal_t, s_name_t, n_name_t, p_partkey_t, p_mfgr_t, s_address_t, s_phone_t, s_comment_t, limit)
    idx = raw_out[:limit].long()

    # Map packed indices back to pandas strings for output correctness
    lookup_sname = final["s_name"].iloc[idx].reset_index(drop=True)
    lookup_nname = final["n_name"].iloc[idx].reset_index(drop=True)
    lookup_comm = final["s_comment"].iloc[idx].reset_index(drop=True)
    k = len(idx)
    out = cudf.DataFrame({
        "s_acctbal": final["s_acctbal"].iloc[:k].reset_index(drop=True),
        "s_name": lookup_sname,
        "n_name": lookup_nname,
        "p_partkey": final["p_partkey"].iloc[:k].reset_index(drop=True),
        "p_mfgr": final["p_mfgr"].iloc[:k].reset_index(drop=True),
        "s_address": final["s_address"].iloc[:k].reset_index(drop=True),
        "s_phone": final["s_phone"].iloc[:k].reset_index(drop=True),
        "s_comment": lookup_comm,
    })
    return out
