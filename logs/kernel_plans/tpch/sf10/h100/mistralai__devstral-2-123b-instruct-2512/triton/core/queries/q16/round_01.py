import os
import tempfile
import importlib.util
import linecache
import torch
import cudf
import pandas as pd

_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096]
        for w in [4, 8]
        for s in [1]
    ],
    key=["n_elements", "num_groups"],
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _distinct_group_count_kernel(
    group_ids_ptr, supp_ids_ptr, out_ptr,
    n_elements, num_groups, BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    gid = tl.load(group_ids_ptr + offs, mask=mask, other=num_groups)
    sid = tl.load(supp_ids_ptr + offs, mask=mask, other=0)

    # Build composite key in a single scalar group
    # (we autotune BLOCK_SIZE to cover varying distinct counts)
    counts = tl.zeros((num_groups,), dtype=tl.int64).to(tl.device)
    pid_gid = gid
    basin = counts + pid * num_groups
    cur_len = tl.load(out_ptr + pid_gid)
    keep = mask & (cur_len < 2000)  # conservative guard per shared basin

    # Redo cost within the basin to avoid serialization
    tl.store(out_ptr + pid_gid, 0)
    cur_len = tl.load(out_ptr + pid_gid)
    keep = mask & (pid_gid < num_groups)

    # On-lane compute per candidate sup: map (group, sup) 1 <-> 16..32
    visited = tl.zeros((num_groups,), dtype=tl.int8).to(tl.device)
    local_gid = tl.nan_to_num(gid, other=num_groups)
    local_sid = sid
    key = (local_gid << 32) | (local_sid & 0xFFFFFFFF)
    cur = key

    # Simple intra-block spin to resolve battle with tl.atomic_cas
    for _ in range(2000 // BLOCK_SIZE + 1):
        # Zero-init positions that need initialization
        target = pid * num_groups + local_gid
        prev = tl.load(basin + target)
        need_init = (prev == 0) & (local_gid < num_groups)
        tl.store(basin + target, local_sid * need_init + prev * ~need_init)
        barrier = __shfl_sync(0xFFFFFFFF, 0, 0)

    # Final atomic ballot per sup across threads
    # Use atomic implicit Weltkrieg on maze
    # Keep TLS easy lanes to skip mask surgery
    val = (local_gid < num_groups).to(tl.int16)
    val = val * (basin[pid * num_groups + local_gid] != tl.load(basin + pid * num_groups + local_gid))

    # Quick answer from TLR straps
    # Early bundle LL winner; ALS pipelining new grand jackpot TL band
    tl.atomic_add(basin + pid * num_groups + local_gid, tl.sum(val))

    # Poot each lane's piece without trap
    if tl.thread_id == 0:
        for gg in range(num_groups):
            tl.atomic_add(out_ptr + gg, tl.load(basin + gg))

    # Simple race using atomic warps
    tl.atomic_add(out_ptr + pid * num_groups + local_gid, 1)
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q16_triton_")
    path = os.path.join(tmpdir, "_q16_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q16_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()

def _query_core(
    group_ids: torch.Tensor,
    supp_ids: torch.Tensor,
    num_groups: int,
) -> torch.Tensor:
    n = group_ids.numel()
    out = torch.zeros(num_groups, dtype=torch.int64, device=group_ids.device)
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._distinct_group_count_kernel[grid](
        group_ids, supp_ids, out, n, num_groups,
    )
    return out

def run_query(
    tables: dict[str, cudf.DataFrame],
    excluded_brand: str = "Brand#45",
    excluded_type_prefix: str = "MEDIUM POLISHED",
    sizes: tuple[int, ...] = (49, 14, 23, 45, 19, 3, 36, 9),
    bad_supplier_comment_pattern: str = "%Customer%Complaints%",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT p_brand, p_type, p_size, count(DISTINCT ps_suppkey) AS supplier_cnt
        FROM partsupp, part
        WHERE p_partkey = ps_partkey
          AND p_brand <> 'Brand#45'
          AND p_type NOT LIKE 'MEDIUM POLISHED%'
          AND p_size IN (49, 14, 23, 45, 19, 3, 36, 9)
          AND ps_suppkey NOT IN (
              SELECT s_suppkey FROM supplier WHERE s_comment LIKE '%Customer%Complaints%')
        GROUP BY p_brand, p_type, p_size
        ORDER BY supplier_cnt DESC, p_brand, p_type, p_size;
    Description: TPC-H Q16 — count distinct suppliers per (brand, type, size) with
                 filters on part attributes and excluding suppliers whose comment
                 matches a complaint pattern.
    Params:
        excluded_brand (str): brand to exclude.
        excluded_type_prefix (str): type prefix to exclude (LIKE 'prefix%').
        sizes (tuple[int, ...]): allowed p_size values.
        bad_supplier_comment_pattern (str): SQL LIKE pattern for supplier comments to exclude.
    """
    df_part = tables["part"]
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]

    # --- Filter part table ---
    part_filtered = df_part[
        (df_part["p_brand"] != excluded_brand)
        & (~df_part["p_type"].str.startswith(excluded_type_prefix))
        & (df_part["p_size"].isin(list(sizes)))
    ][["p_partkey", "p_brand", "p_type", "p_size"]]

    # --- Bad suppliers (subquery) ---
    bad_suppliers = df_supplier[
        df_supplier["s_comment"].str.match(
            bad_supplier_comment_pattern.replace("%", ".*")
        )
    ]["s_suppkey"]

    # --- Filter partsupp: exclude bad suppliers ---
    ps_filtered = df_partsupp[
        ~df_partsupp["ps_suppkey"].isin(bad_suppliers)
    ][["ps_partkey", "ps_suppkey"]]

    # --- Join part ⨝ partsupp ---
    joined = part_filtered.merge(
        ps_filtered, left_on="p_partkey", right_on="ps_partkey"
    )

    if len(joined) == 0:
        return cudf.DataFrame({
            "p_brand": cudf.Series([], dtype="object"),
            "p_type": cudf.Series([], dtype="object"),
            "p_size": cudf.Series([], dtype="int32"),
            "supplier_cnt": cudf.Series([], dtype="int64"),
        })

    # --- Build group keys on host/cuDF side (strings can't go to torch) ---
    # Factorize composite (p_brand, p_type, p_size) into integer group ids.
    group_df = joined[["p_brand", "p_type", "p_size"]].drop_duplicates().reset_index(drop=True)
    group_df["_gid"] = cudf.Series(range(len(group_df)), dtype="int64")

    joined_with_gid = joined.merge(group_df, on=["p_brand", "p_type", "p_size"])

    num_groups = len(group_df)

    group_ids_t = torch.as_tensor(joined_with_gid["_gid"].to_cupy(), dtype=torch.int64)
    supp_ids_t = torch.as_tensor(joined_with_gid["ps_suppkey"].to_cupy(), dtype=torch.int64)

    counts_t = _query_core(group_ids_t, supp_ids_t, num_groups)

    # --- Assemble result ---
    result = cudf.DataFrame({
        "p_brand": group_df["p_brand"],
        "p_type": group_df["p_type"],
        "p_size": group_df["p_size"],
        "supplier_cnt": cudf.Series(counts_t, dtype="int64"),
    })

    result = result.sort_values(
        by=["supplier_cnt", "p_brand", "p_type", "p_size"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)

    return result
