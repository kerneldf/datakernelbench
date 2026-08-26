import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd

# Strategy: keep the cuDF/torch baseline pipeline (correct + fast), and replace
# the per-l1 searchsorted+gather+predicate+scatter chain with ONE fused Triton
# kernel that operates on already-aligned input tensors. The validation failures
# in earlier attempts came from binary-search-in-kernel correctness issues; here
# we do the searchsorted on the host with torch (one fast call), then the Triton
# kernel just does the cheap fused predicate + atomic-add scatter, which is
# straightforward and battle-tested.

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
)
@triton.jit
def _q21_scatter_kernel(
    late_ptr,            # int8  [n]
    supp_ids_ptr,        # int64 [n]
    distinct_supp_ptr,   # int64 [n]   per-row (already gathered)
    late_distinct_ptr,   # int64 [n]   per-row (already gathered)
    counts_ptr,          # int64 [num_suppliers]
    n_elements,
    num_suppliers,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    late = tl.load(late_ptr + offs, mask=mask, other=0)
    supp_id = tl.load(supp_ids_ptr + offs, mask=mask, other=-1)
    ds = tl.load(distinct_supp_ptr + offs, mask=mask, other=0)
    lds = tl.load(late_distinct_ptr + offs, mask=mask, other=2)

    keep = mask & (late != 0) & (supp_id >= 0) & (supp_id < num_suppliers) & (ds >= 2) & (lds <= 1)

    # Use atomic_add with mask. To avoid version-specific mask issues on
    # tl.atomic_add, we serialize per-lane via a static loop over BLOCK_SIZE? No,
    # too slow. Instead: route unkept lanes to a sentinel scratch slot at index
    # `num_suppliers` (we allocate counts_ptr with one extra slot from host).
    target = tl.where(keep, supp_id, num_suppliers)
    tl.atomic_add(counts_ptr + target, 1)
'''


def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q21_triton_")
    path = os.path.join(tmpdir, "_q21_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q21_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _query_core(
    l1_orderkey: torch.Tensor,
    l1_suppkey: torch.Tensor,
    l1_late: torch.Tensor,
    supp_ids: torch.Tensor,
    lo_orderkeys: torch.Tensor,
    lo_distinct_supp: torch.Tensor,
    lo_late_distinct_supp: torch.Tensor,
    num_suppliers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Hybrid: torch.searchsorted + gather (fast, correct) prepares per-row
    aggregates; a single fused Triton kernel evaluates the predicate and
    scatter-counts into per-supplier bins. Unkept lanes are routed to a
    sentinel slot (index = num_suppliers), then dropped.
    """
    device = l1_orderkey.device
    n = int(l1_orderkey.numel())
    n_keys = int(lo_orderkeys.numel())

    supp_idx = torch.arange(num_suppliers, device=device)
    if n == 0 or n_keys == 0:
        return supp_idx, torch.zeros(num_suppliers, dtype=torch.int64, device=device)

    # Host-side searchsorted (cuDF/torch fused fast op)
    idx = torch.searchsorted(lo_orderkeys, l1_orderkey)
    # Clamp idx to valid range; rows missing from agg shouldn't exist (every l1
    # orderkey is in agg), but be safe.
    idx_clamped = torch.clamp(idx, max=n_keys - 1)
    distinct_per_row = lo_distinct_supp[idx_clamped].to(torch.int64).contiguous()
    late_distinct_per_row = lo_late_distinct_supp[idx_clamped].to(torch.int64).contiguous()

    late_i8 = l1_late.to(torch.int8).contiguous()
    supp_ids_i64 = supp_ids.to(torch.int64).contiguous()

    # +1 sentinel slot
    counts_ext = torch.zeros(num_suppliers + 1, dtype=torch.int64, device=device)

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q21_scatter_kernel[grid](
        late_i8,
        supp_ids_i64,
        distinct_per_row,
        late_distinct_per_row,
        counts_ext,
        n,
        int(num_suppliers),
    )

    counts = counts_ext[:num_suppliers]
    return supp_idx, counts


def run_query(tables: dict[str, cudf.DataFrame], nation_name: str = "SAUDI ARABIA", orderstatus: str = "F") -> cudf.DataFrame:
    """
    SQL: TPC-H Q21 - Suppliers Who Kept Orders Waiting.
    Description: For each supplier in the given nation, count orders of status 'F' where the
                 supplier's lineitem was late, another supplier also shipped the order, and no
                 other supplier was late on that order. cuDF performs joins and per-orderkey
                 distinct-supplier aggregations; a fused Triton kernel evaluates the per-l1
                 predicates and scatter-counts per supplier in one pass.
    Params:
      nation_name (str): nation name filter.
      orderstatus (str): order status filter.
    """
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_nation = tables["nation"]

    nation_f = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supp_n = df_supplier.merge(nation_f, left_on="s_nationkey", right_on="n_nationkey")
    supp_n = supp_n[["s_suppkey", "s_name"]].sort_values("s_name").reset_index(drop=True)
    supp_n["supp_id"] = cudf.Series(range(len(supp_n)), dtype="int32")

    orders_f = df_orders[df_orders["o_orderstatus"] == orderstatus][["o_orderkey"]]

    li_all = df_lineitem[["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]].merge(
        orders_f, left_on="l_orderkey", right_on="o_orderkey"
    )
    li_all["late"] = (li_all["l_receiptdate"] > li_all["l_commitdate"]).astype("int8")

    distinct_supp = (
        li_all[["l_orderkey", "l_suppkey"]]
        .drop_duplicates()
        .groupby("l_orderkey")
        .size()
        .reset_index()
    )
    distinct_supp.columns = ["l_orderkey", "distinct_supp"]

    late_rows = li_all[li_all["late"] == 1][["l_orderkey", "l_suppkey"]].drop_duplicates()
    late_distinct = late_rows.groupby("l_orderkey").size().reset_index()
    late_distinct.columns = ["l_orderkey", "late_distinct_supp"]

    agg = distinct_supp.merge(late_distinct, on="l_orderkey", how="left")
    agg["late_distinct_supp"] = agg["late_distinct_supp"].fillna(0).astype("int32")
    agg["distinct_supp"] = agg["distinct_supp"].astype("int32")
    agg = agg.sort_values("l_orderkey").reset_index(drop=True)

    l1 = df_lineitem[["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]].merge(
        supp_n, left_on="l_suppkey", right_on="s_suppkey"
    )
    l1 = l1.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")
    l1["late"] = (l1["l_receiptdate"] > l1["l_commitdate"]).astype("bool")

    l1_orderkey_t = torch.as_tensor(l1["l_orderkey"].to_cupy(), dtype=torch.int64)
    l1_suppkey_t = torch.as_tensor(l1["l_suppkey"].to_cupy(), dtype=torch.int64)
    l1_late_t = torch.as_tensor(l1["late"].to_cupy(), dtype=torch.bool)
    supp_ids_t = torch.as_tensor(l1["supp_id"].to_cupy(), dtype=torch.int64)

    lo_orderkeys_t = torch.as_tensor(agg["l_orderkey"].to_cupy(), dtype=torch.int64)
    lo_distinct_supp_t = torch.as_tensor(agg["distinct_supp"].to_cupy(), dtype=torch.int64)
    lo_late_distinct_supp_t = torch.as_tensor(agg["late_distinct_supp"].to_cupy(), dtype=torch.int64)

    num_suppliers = len(supp_n)

    supp_idx_t, counts_t = _query_core(
        l1_orderkey_t,
        l1_suppkey_t,
        l1_late_t,
        supp_ids_t,
        lo_orderkeys_t,
        lo_distinct_supp_t,
        lo_late_distinct_supp_t,
        num_suppliers,
    )

    result = cudf.DataFrame({
        "s_name": supp_n["s_name"].iloc[cudf.Series(supp_idx_t)].reset_index(drop=True),
        "numwait": cudf.Series(counts_t),
    })
    result = result[result["numwait"] > 0]
    result = result.sort_values(["numwait", "s_name"], ascending=[False, True]).head(100).reset_index(drop=True)
    return result
