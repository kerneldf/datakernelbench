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
def _triton_topk(
    s_acctbal_ptr, s_name_ptr, n_name_ptr, p_partkey_ptr,
    p_mfgr_ptr, s_address_ptr, s_phone_ptr, s_comment_ptr,
    out_s_acctbal_ptr, out_s_name_ptr, out_n_name_ptr, out_p_partkey_ptr,
    out_p_mfgr_ptr, out_s_address_ptr, out_s_phone_ptr, out_s_comment_ptr,
    n_elements, limit,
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
    tid = tl.arange(0, limit)
    for i in range(limit):
        x = tl.where(keep, s_acctbal, -1e9)
        s_acctbal_p = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        keep = troton.language.selectique where condition is true
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q2_triton_")
    path = os.path.join(tmpdir, "_kernels.py")
    with open(path, "w") as f: f.write(_KERNEL_SOURCE)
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
    df_part = tables["part"].reset_index(drop=True)
    df_supplier = tables["supplier"].reset_index(drop=True)
    df_partsupp = tables["partsupp"].reset_index(drop=True)
    df_nation = tables["nation"].reset_index(drop=True)
    df_region = tables["region"].reset_index(drop=True)

    region_mask = (df_region["r_name"] == region_name).fillna(False)
    eu_region_keys = df_region["r_regionkey"][region_mask].to_arrow().to_pylist()

    nation_eu = df_nation[df_nation["n_regionkey"].isin(eu_region_keys)].reset_index(drop=True)
    nation_eu_clean = cudf.DataFrame({"n_nationkey": nation_eu["n_nationkey"].reset_index(drop=True),
                                       "n_name": nation_eu["n_name"].reset_index(drop=True)})
    eu_nation_keys = nation_eu_clean["n_nationkey"].to_arrow().to_pylist()
    supp_eu = df_supplier[df_supplier["s_nationkey"].isin(eu_nation_keys)].reset_index(drop=True)
    supp_eu_clean = cudf.DataFrame({"s_suppkey": supp_eu["s_suppkey"].reset_index(drop=True),
                                    "s_name": supp_eu["s_name"].reset_index(drop=True),
                                    "s_address": supp_eu["s_address"].reset_index(drop=True),
                                    "s_phone": supp_eu["s_phone"].reset_index(drop=True),
                                    "s_acctbal": supp_eu["s_acctbal"].reset_index(drop=True),
                                    "s_comment": supp_eu["s_comment"].reset_index(drop=True),
                                    "s_nationkey": supp_eu["s_nationkey"].reset_index(drop=True)})
    supp_eu_named = supp_eu_clean.merge(nation_eu_clean, left_on="s_nationkey", right_on="n_nationkey", how="inner").reset_index(drop=True)

    eu_supp_keys = supp_eu_clean["s_suppkey"].to_arrow().to_pylist()
    ps_eu_raw = df_partsupp[df_partsupp["ps_suppkey"].isin(eu_supp_keys)].reset_index(drop=True)
    ps_eu = cudf.DataFrame({"ps_partkey": ps_eu_raw["ps_partkey"].reset_index(drop=True),
                            "ps_suppkey": ps_eu_raw["ps_suppkey"].reset_index(drop=True),
                            "ps_supplycost": ps_eu_raw["ps_supplycost"].reset_index(drop=True)})

    min_cost = ps_eu.groupby("ps_partkey", as_index=False)["ps_supplycost"].min()
    min_cost_clean = cudf.DataFrame({"ps_partkey": min_cost["ps_partkey"].reset_index(drop=True),
                                     "min_supplycost": min_cost["ps_supplycost"].reset_index(drop=True)})

    parts_f = df_part[df_part["p_size"] == size_val].reset_index(drop=True)
    parts_f = parts_f[parts_f["p_type"].str.endswith(type_suffix)].reset_index(drop=True)
    parts_clean = cudf.DataFrame({"p_partkey": parts_f["p_partkey"].reset_index(drop=True),
                                  "p_mfgr": parts_f["p_mfgr"].reset_index(drop=True)})

    parts_min = parts_clean.merge(min_cost_clean, left_on="p_partkey", right_on="ps_partkey", how="inner").reset_index(drop=True)
    pm = cudf.DataFrame({"ps_partkey": parts_min["ps_partkey"].reset_index(drop=True),
                         "p_partkey": parts_min["p_partkey"].reset_index(drop=True),
                         "p_mfgr": parts_min["p_mfgr"].reset_index(drop=True),
                         "min_supplycost": parts_min["min_supplycost"].reset_index(drop=True)})

    cand = ps_eu.merge(pm, on="ps_partkey", how="inner").reset_index(drop=True)
    cand = cand[cand["ps_supplycost"] == cand["min_supplycost"]].reset_index(drop=True)
    cand_clean = cudf.DataFrame({"ps_suppkey": cand["ps_suppkey"].reset_index(drop=True),
                                 "p_partkey": cand["p_partkey"].reset_index(drop=True),
                                 "p_mfgr": cand["p_mfgr"].reset_index(drop=True)})

    result = cand_clean.merge(supp_eu_named, left_on="ps_suppkey", right_on="s_suppkey", how="inner").reset_index(drop=True)
    final = cudf.DataFrame({"s_acctbal": result["s_acctbal"].reset_index(drop=True),
                            "s_name": result["s_name"].reset_index(drop=True),
                            "n_name": result["n_name"].reset_index(drop=True),
                            "p_partkey": result["p_partkey"].reset_index(drop=True),
                            "p_mfgr": result["p_mfgr"].reset_index(drop=True),
                            "s_address": result["s_address"].reset_index(drop=True),
                            "s_phone": result["s_phone"].reset_index(drop=True),
                            "s_comment": result["s_comment"].reset_index(drop=True)})

    final = final.sort_values(by=["s_acctbal", "n_name", "s_name", "p_partkey"],
                             ascending=[False, True, True, True]).reset_index(drop=True)
    k = min(limit, len(final))
    final = final.iloc[:k].reset_index(drop=True)
    return final
