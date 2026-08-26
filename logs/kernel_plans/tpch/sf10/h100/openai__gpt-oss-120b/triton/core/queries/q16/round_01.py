import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd

# ----------------------------------------------------------------------
# Triton kernel source – written to a temporary .py file and imported.
# ----------------------------------------------------------------------
_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

# ---------------------------------------------------------------
# Distinct count of (group_id, supp_id) pairs.
# For each new unique pair we atomically increment per‑group count.
# ---------------------------------------------------------------
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=4, num_stages=2)
        for bs in [1024, 2048, 4096, 8192]
    ],
    key=["n_elements"],
    reset_to_zero=["counts_ptr"],
)
@triton.jit
def _distinct_count_kernel(
    group_ptr,          # int64*  (group ids)
    supp_ptr,           # int64*  (supplier ids)
    n_elements,         # int64   total number of rows
    hash_ptr,           # int64*  hash table (size = hash_size, init -1)
    hash_size,          # int64   power‑of‑two table size
    counts_ptr,         # int64*  per‑group distinct counts
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # Load group & supplier ids
    gid = tl.load(group_ptr + offs, mask=mask, other=0)
    sid = tl.load(supp_ptr + offs, mask=mask, other=0)

    # Pack into a single 64‑bit key: (gid << 32) | (sid & 0xffffffff)
    combined = (gid << 32) | (sid & 0xffffffff)

    # Initial hash slot (simple modulo power‑of‑two)
    h = tl.cast(combined, tl.uint64) & (hash_size - 1)

    # Active lanes – only those that still need insertion
    active = mask

    # Linear probing – fixed number of attempts (32 is safe for low load factor)
    for i in range(32):
        # Compute probed slot
        slot = (h + i) & (hash_size - 1)

        # Try to claim the slot if it is empty (-1)
        old = tl.atomic_cas(hash_ptr + slot, -1, combined)

        # Was the slot empty? → new distinct pair
        is_new = (old == -1) & active
        # Was the slot already containing our key? → duplicate, nothing to do
        is_dup = (old == combined) & active

        # Increment per‑group counter for truly new pairs
        tl.atomic_add(counts_ptr + gid, 1, mask=is_new)

        # Deactivate lanes that have finished (new or duplicate)
        active = active & (~(is_new | is_dup))

        # When all lanes are inactive we could break, but Triton does not allow
        # a runtime break; the remaining iterations become no‑ops because
        # `active` is false.
        # (The loop runs a constant small number of iterations, which is cheap.)

        # No further work for inactive lanes
        # (the mask argument to atomic ops already prevents any work)
        # -----------------------------------------------------------------
    # End of kernel
'''

def _load_kernels():
    """Write the kernel source to a temporary file and import it."""
    tmpdir = tempfile.mkdtemp(prefix="q16_triton_")
    path = os.path.join(tmpdir, "_q16_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q16_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

# Load the Triton kernels at import time
_K = _load_kernels()


def _launch_distinct_count(
    group_ids: torch.Tensor,
    supp_ids: torch.Tensor,
    num_groups: int,
) -> torch.Tensor:
    """
    Launch the fused Triton kernel that computes
    `count(DISTINCT ps_suppkey)` per group.
    """
    n = group_ids.numel()
    device = group_ids.device

    # ---- Hash table sizing (power‑of‑two >= 2 * n) -----------------
    # Load factor ≤ 0.5 keeps probe length small.
    hash_size = 1 << ((2 * n - 1).bit_length())
    hash_table = torch.full(
        (hash_size,), -1, dtype=torch.int64, device=device
    )

    # ---- Output buffer (per‑group distinct counts) ----------------
    counts = torch.zeros(num_groups, dtype=torch.int64, device=device)

    # ---- Grid configuration ---------------------------------------
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)

    # ---- Kernel launch --------------------------------------------
    _K._distinct_count_kernel[grid](
        group_ids,
        supp_ids,
        n,
        hash_table,
        hash_size,
        counts,
        BLOCK_SIZE=4096,  # a good default; autotune will try others
    )
    return counts


def _query_core(
    group_ids: torch.Tensor,
    supp_ids: torch.Tensor,
    num_groups: int,
) -> torch.Tensor:
    """
    Public API – unchanged signature.
    Returns a 1‑D int64 tensor ``counts`` where ``counts[i]`` is the number
    of distinct ``ps_suppkey`` values for group ``i``.
    The heavy lifting is done by a fused Triton kernel that:
      * packs (group, supp) into a 64‑bit key,
      * inserts into a global hash table with linear probing,
      * atomically increments the per‑group counter *only* for first
        occurrence of each key.
    This eliminates the multiple passes required by the reference
    implementation (torch.unique + scatter_add) and therefore reduces
    HBM traffic and kernel launch overhead.
    """
    return _launch_distinct_count(group_ids, supp_ids, num_groups)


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
