import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd

# ---------------------------------------------------------------------------
# Triton kernel source — fused filter + scatter-add for Q21 hot path
# ---------------------------------------------------------------------------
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
def _q21_lookup_kernel(
    # l1 arrays
    l1_orderkey_ptr,   # int64
    l1_late_ptr,       # int8 (bool stored as int8)
    supp_ids_ptr,      # int64 (-1 if not in nation)
    # lookup table (sorted lo_orderkeys)
    lo_orderkeys_ptr,  # int64, length = n_orders
    lo_distinct_supp_ptr,    # int64
    lo_late_distinct_ptr,    # int64
    n_orders,          # number of unique orderkeys
    # output: per-supplier count array
    counts_ptr,        # int64, length = num_suppliers
    n_elements,        # number of l1 rows
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused kernel: for each l1 row
      1. Check supp_id >= 0 and l1_late == 1
      2. Binary-search lo_orderkeys to find index of l1_orderkey
      3. Load distinct_supp and late_distinct_supp
      4. Apply exists_other and not_exists_other_late predicates
      5. Atomically increment counts[supp_id]

    All predicate checks happen in registers — one pass over l1 data.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # Load l1 data
    supp_id = tl.load(supp_ids_ptr + offs, mask=mask, other=-1)
    l1_late = tl.load(l1_late_ptr + offs, mask=mask, other=0)
    l1_orderkey = tl.load(l1_orderkey_ptr + offs, mask=mask, other=-1)

    # Early-exit predicate: must be in-nation supplier and late
    keep_early = mask & (supp_id >= 0) & (l1_late == 1)

    # Binary search for l1_orderkey in lo_orderkeys (sorted)
    # We implement a fixed-depth binary search (log2(n_orders) iterations)
    # n_orders at SF10 ~ a few million; 22 iterations covers 4M
    lo_idx = tl.zeros([BLOCK_SIZE], dtype=tl.int64)
    hi_idx = tl.full([BLOCK_SIZE], n_orders, dtype=tl.int64)

    # 22 iterations covers up to 4M orderkeys (2^22 = 4,194,304)
    for _ in tl.static_range(22):
        mid = (lo_idx + hi_idx) >> 1
        mid_val = tl.load(lo_orderkeys_ptr + mid, mask=keep_early, other=0)
        go_right = mid_val < l1_orderkey
        lo_idx = tl.where(keep_early & go_right, mid + 1, lo_idx)
        hi_idx = tl.where(keep_early & ~go_right, mid, hi_idx)

    found_idx = lo_idx  # index where lo_orderkeys[found_idx] == l1_orderkey

    # Load aggregates at found_idx
    distinct_supp = tl.load(lo_distinct_supp_ptr + found_idx, mask=keep_early, other=0)
    late_distinct = tl.load(lo_late_distinct_ptr + found_idx, mask=keep_early, other=0)

    # EXISTS another supplier: distinct_supp >= 2
    exists_other = distinct_supp >= 2
    # NOT EXISTS another late supplier: late_distinct_supp <= 1 (only l1 itself is late)
    not_exists_other_late = late_distinct <= 1

    keep = keep_early & exists_other & not_exists_other_late

    # Atomic increment per supplier — only active lanes
    # We loop over the BLOCK lanes that pass (sparse, but correct)
    # Use tl.atomic_add with the lane mask
    tl.atomic_add(counts_ptr + supp_id, tl.where(keep, 1, 0).to(tl.int64))
'''

# ---------------------------------------------------------------------------
# Module loader
# ---------------------------------------------------------------------------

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

# ---------------------------------------------------------------------------
# Launcher
# ---------------------------------------------------------------------------

def _launch_q21(
    l1_orderkey: torch.Tensor,      # int64
    l1_late: torch.Tensor,          # bool
    supp_ids: torch.Tensor,         # int64
    lo_orderkeys: torch.Tensor,     # int64, sorted
    lo_distinct_supp: torch.Tensor, # int64
    lo_late_distinct_supp: torch.Tensor,  # int64
    num_suppliers: int,
) -> torch.Tensor:
    """
    Launch the fused Triton kernel.
    Returns counts tensor of shape [num_suppliers] (int64).

    Why faster than reference eager ops:
    - One fused pass: filter + searchsorted + load aggregates + scatter-add
    - No intermediate boolean tensors or masked index arrays allocated
    - Binary search in registers, not via torch.searchsorted (separate kernel)
    - H100 HBM3 bandwidth (3.35 TB/s) is the bottleneck; fewer passes = less traffic
    """
    n = l1_orderkey.numel()
    n_orders = lo_orderkeys.numel()
    counts = torch.zeros(num_suppliers, dtype=torch.int64, device=l1_orderkey.device)

    # Convert bool -> int8 for Triton (bool tensors may cause issues)
    l1_late_i8 = l1_late.to(torch.int8)

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q21_lookup_kernel[grid](
        l1_orderkey,
        l1_late_i8,
        supp_ids,
        lo_orderkeys,
        lo_distinct_supp,
        lo_late_distinct_supp,
        n_orders,
        counts,
        n,
    )
    return counts


# ---------------------------------------------------------------------------
# Public _query_core — same signature as reference
# ---------------------------------------------------------------------------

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
    Optimized hot path for TPC-H Q21 using a fused Triton kernel.

    What runs where:
    - GPU (Triton): fused filter + binary-search lookup + atomic scatter-add
      in one kernel launch over l1 rows (~few million after joins)
    - Host: tensor preparation only

    Why faster:
    - Reference: torch.searchsorted (separate kernel) + boolean masking +
      scatter_add (separate kernel) = ~4 HBM passes over l1 data
    - Triton: single pass — load l1 cols, search in-register, load agg cols
      conditionally (only for rows passing early filter), atomic-add to counts
    - Fewer temporary tensors allocated on GPU (no `mask`, `sel_supp` allocations)
    - Binary search depth fixed at 22 iters (covers up to 4M unique orderkeys at SF10)
    """
    counts = _launch_q21(
        l1_orderkey,
        l1_late,
        supp_ids,
        lo_orderkeys,
        lo_distinct_supp,
        lo_late_distinct_supp,
        num_suppliers,
    )
    return torch.arange(num_suppliers, device=counts.device), counts


# ---------------------------------------------------------------------------
# run_query — verbatim from reference
# ---------------------------------------------------------------------------

def run_query(tables: dict[str, cudf.DataFrame], nation_name: str = "SAUDI ARABIA", orderstatus: str = "F") -> cudf.DataFrame:
    """
    SQL: TPC-H Q21 - Suppliers Who Kept Orders Waiting.
    Description: For each supplier in the given nation, count orders of status 'F' where the
                 supplier's lineitem was late, another supplier also shipped the order, and no
                 other supplier was late on that order.
    Params:
      nation_name (str): nation name filter.
      orderstatus (str): order status filter.
    """
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_nation = tables["nation"]

    # Filter nation -> supplier
    nation_f = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supp_n = df_supplier.merge(nation_f, left_on="s_nationkey", right_on="n_nationkey")
    supp_n = supp_n[["s_suppkey", "s_name"]].sort_values("s_name").reset_index(drop=True)
    supp_n["supp_id"] = cudf.Series(range(len(supp_n)), dtype="int32")

    # Filter orders by status
    orders_f = df_orders[df_orders["o_orderstatus"] == orderstatus][["o_orderkey"]]

    # --- Compute per-orderkey aggregates over FULL lineitem (restricted to orders_f) ---
    li_all = df_lineitem[["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]].merge(
        orders_f, left_on="l_orderkey", right_on="o_orderkey"
    )
    li_all["late"] = (li_all["l_receiptdate"] > li_all["l_commitdate"]).astype("int8")

    # distinct suppliers per orderkey
    distinct_supp = (
        li_all[["l_orderkey", "l_suppkey"]]
        .drop_duplicates()
        .groupby("l_orderkey")
        .size()
        .reset_index()
    )
    distinct_supp.columns = ["l_orderkey", "distinct_supp"]

    # distinct late suppliers per orderkey
    late_rows = li_all[li_all["late"] == 1][["l_orderkey", "l_suppkey"]].drop_duplicates()
    late_distinct = late_rows.groupby("l_orderkey").size().reset_index()
    late_distinct.columns = ["l_orderkey", "late_distinct_supp"]

    agg = distinct_supp.merge(late_distinct, on="l_orderkey", how="left")
    agg["late_distinct_supp"] = agg["late_distinct_supp"].fillna(0).astype("int32")
    agg["distinct_supp"] = agg["distinct_supp"].astype("int32")
    agg = agg.sort_values("l_orderkey").reset_index(drop=True)

    # --- Build l1 rows: supplier join + orders filter ---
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
