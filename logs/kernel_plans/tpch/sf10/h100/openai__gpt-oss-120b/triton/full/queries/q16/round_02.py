import os
import tempfile
import importlib.util
import linecache
import math

import torch
import cudf
import pandas as pd

# ----------------------------------------------------------------------
# Triton kernel source (written to a temporary file before import)
# ----------------------------------------------------------------------
_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

# ------------------------------------------------------------------
# Count distinct (group_id, supp_id) pairs.
# A global open‑addressing hash table stores seen composite keys.
# When a new key is inserted we atomically increment the per‑group counter.
# ------------------------------------------------------------------
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=4, num_stages=2)
        for bs in [1024, 2048, 4096, 8192]
    ],
    key=["n_elements"],
    reset_to_zero=["count_ptr"],
)
@triton.jit
def _distinct_count_kernel(
    group_ptr,                 # int64 *
    supp_ptr,                  # int64 *
    n_elements,                # total rows (scalar)
    table_ptr,                 # uint64 *  (hash table, 0 = empty)
    table_mask,                # int64   (table_size-1, power‑of‑two)
    count_ptr,                 # int64 *  (per‑group distinct counts)
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # Load ids only for active lanes
    gid = tl.load(group_ptr + offs, mask=mask, other=0)
    sid = tl.load(supp_ptr + offs, mask=mask, other=0)

    # Build 64‑bit composite key: high 32 bits = group, low 32 bits = supplier
    key = (tl.cast(gid, tl.uint64) << 32) | tl.cast(sid, tl.uint64)

    # Simple hash: lower bits (table size is power‑of‑two)
    h = tl.cast(key, tl.int64) & table_mask

    # Linear probing, max 32 attempts (load factor kept low)
    for i in range(32):
        idx = (h + i) & table_mask          # wrap‑around
        prev = tl.atomic_cas(table_ptr + idx, 0, key)   # try insert

        # If slot was empty we inserted a new distinct pair
        is_new = (prev == 0)
        # If slot already held the same key, pair was already seen
        is_seen = (prev == key)

        # Increment per‑group counter only on first insertion
        if is_new:
            tl.atomic_add(count_ptr + gid, 1)

        # Stop probing when we either inserted or found the key
        if is_new | is_seen:
            break
'''

def _load_kernels() -> object:
    """Write Triton source to a temporary file and import as a module."""
    tmpdir = tempfile.mkdtemp(prefix="q16_triton_")
    path = os.path.join(tmpdir, "_q16_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q16_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore
    return mod

_K = _load_kernels()   # module containing _distinct_count_kernel


def _next_pow2(x: int) -> int:
    """Return the smallest power of two >= x."""
    return 1 << (x - 1).bit_length()


def _launch_distinct_count(
    group_ids: torch.Tensor,
    supp_ids: torch.Tensor,
    num_groups: int,
) -> torch.Tensor:
    """
    Fuse filter, projection and distinct‑count into a single Triton kernel.
    Returns a 1‑D int64 tensor of length ``num_groups``.
    """
    assert group_ids.is_cuda and supp_ids.is_cuda
    n = group_ids.numel()
    device = group_ids.device

    # Hash table size = 2× rows, rounded up to next power‑of‑two (minimum 1024)
    table_size = _next_pow2(max(2 * n, 1024))
    table = torch.zeros(table_size, dtype=torch.uint64, device=device)

    # Per‑group distinct counters
    counts = torch.zeros(num_groups, dtype=torch.int64, device=device)

    table_mask = table_size - 1  # scalar int

    # Triton launch configuration (autotune will select BLOCK_SIZE)
    grid = lambda meta: (math.ceil(n / meta["BLOCK_SIZE"]),)
    _K._distinct_count_kernel[grid](
        group_ids,
        supp_ids,
        n,
        table,
        table_mask,
        counts,
    )
    return counts


def _query_core(
    group_ids: torch.Tensor,
    supp_ids: torch.Tensor,
    num_groups: int,
) -> torch.Tensor:
    """
    Wrapper around the fused distinct‑count kernel.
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
        SELECT p_brand, p_type, p_size,
               count(DISTINCT ps_suppkey) AS supplier_cnt
        FROM partsupp, part
        WHERE p_partkey = ps_partkey
          AND p_brand <> 'Brand#45'
          AND p_type NOT LIKE 'MEDIUM POLISHED%'
          AND p_size IN (49,14,23,45,19,3,36,9)
          AND ps_suppkey NOT IN (
                SELECT s_suppkey FROM supplier
                WHERE s_comment LIKE '%Customer%Complaints%')
        GROUP BY p_brand, p_type, p_size
        ORDER BY supplier_cnt DESC, p_brand, p_type, p_size;
    Description:
        *cuDF* performs all string‑based predicates, factorisation of the
        three grouping columns, and the equi‑join.  The numerically intensive
        distinct‑count per group is executed on the GPU by a single fused
        Triton kernel, eliminating the multiple passes (unique + scatter)
        of the reference implementation.
    Params:
        excluded_brand (str): brand to exclude.
        excluded_type_prefix (str): type prefix to exclude (LIKE 'prefix%').
        sizes (tuple[int, ...]): allowed p_size values.
        bad_supplier_comment_pattern (str): SQL LIKE pattern for supplier
                                            comments to exclude.
    Returns:
        cudf.DataFrame with columns
        [p_brand (object), p_type (object), p_size (int32), supplier_cnt (int64)]
        sorted according to the ORDER BY clause.
    """
    # ------------------------------------------------------------------
    # 1️⃣ Filter `part` table (string predicates)
    # ------------------------------------------------------------------
    df_part = tables["part"]
    part_filtered = df_part[
        (df_part["p_brand"] != excluded_brand)
        & (~df_part["p_type"].str.startswith(excluded_type_prefix))
        & (df_part["p_size"].isin(list(sizes)))
    ][["p_partkey", "p_brand", "p_type", "p_size"]]

    # ------------------------------------------------------------------
    # 2️⃣ Identify bad suppliers (sub‑query)
    # ------------------------------------------------------------------
    df_supplier = tables["supplier"]
    regex = bad_supplier_comment_pattern.replace("%", ".*")
    bad_suppliers = df_supplier[
        df_supplier["s_comment"].str.match(regex)
    ]["s_suppkey"]

    # ------------------------------------------------------------------
    # 3️⃣ Filter `partsupp` to exclude bad suppliers
    # ------------------------------------------------------------------
    df_partsupp = tables["partsupp"]
    ps_filtered = df_partsupp[
        ~df_partsupp["ps_suppkey"].isin(bad_suppliers)
    ][["ps_partkey", "ps_suppkey"]]

    # ------------------------------------------------------------------
    # 4️⃣ Join on partkey
    # ------------------------------------------------------------------
    joined = part_filtered.merge(
        ps_filtered, left_on="p_partkey", right_on="ps_partkey"
    )

    if len(joined) == 0:
        return cudf.DataFrame(
            {
                "p_brand": cudf.Series([], dtype="object"),
                "p_type": cudf.Series([], dtype="object"),
                "p_size": cudf.Series([], dtype="int32"),
                "supplier_cnt": cudf.Series([], dtype="int64"),
            }
        )

    # ------------------------------------------------------------------
    # 5️⃣ Factorise grouping columns into integer gid
    # ------------------------------------------------------------------
    group_df = (
        joined[["p_brand", "p_type", "p_size"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    group_df["_gid"] = cudf.Series(
        range(len(group_df)), dtype="int64"
    )
    joined_with_gid = joined.merge(group_df, on=["p_brand", "p_type", "p_size"])

    num_groups = len(group_df)

    # ------------------------------------------------------------------
    # 6️⃣ Transfer numeric columns to GPU tensors
    # ------------------------------------------------------------------
    group_ids_t = torch.as_tensor(
        joined_with_gid["_gid"].to_cupy(), dtype=torch.int64
    )
    supp_ids_t = torch.as_tensor(
        joined_with_gid["ps_suppkey"].to_cupy(), dtype=torch.int64
    )

    # ------------------------------------------------------------------
    # 7️⃣ Distinct count per group via fused Triton kernel
    # ------------------------------------------------------------------
    counts_t = _query_core(group_ids_t, supp_ids_t, num_groups)

    # ------------------------------------------------------------------
    # 8️⃣ Assemble final result and apply ordering
    # ------------------------------------------------------------------
    result = cudf.DataFrame(
        {
            "p_brand": group_df["p_brand"],
            "p_type": group_df["p_type"],
            "p_size": group_df["p_size"],
            "supplier_cnt": cudf.Series(counts_t, dtype="int64"),
        }
    )
    result = result.sort_values(
        by=["supplier_cnt", "p_brand", "p_type", "p_size"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)

    return result
