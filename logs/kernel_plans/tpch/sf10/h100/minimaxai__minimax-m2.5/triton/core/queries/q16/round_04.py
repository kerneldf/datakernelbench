import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import triton.language as tl
import cudf


# Triton kernel source: parallel scan to count unique (group, supp) pairs
# Uses block-level parallelism with tl.sum for efficiency
_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [1, 2]
    ],
    key=["n_elements"],
)
@triton.jit
def _count_unique_kernel(
    group_ptr, supp_ptr, output_ptr, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    # Parallel block-level unique counting
    # Each block finds unique (group, supp) pairs in its segment
    # and counts them per group using tl.sum over an "is_unique" mask
    
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load group and supp data for this block
    g = tl.load(group_ptr + offs, mask=mask, other=-1)
    s = tl.load(supp_ptr + offs, mask=mask, other=-1)
    
    # Determine if each element is unique within the block
    # An element is unique if it's different from the previous element
    # (or if it's the first element of the block)
    
    # Create shift-by-1 versions for comparison
    g_prev = tl.concat([tl.full((1,), -1, tl.int64), g[:-1]])
    s_prev = tl.concat([tl.full((1,), -1, tl.int64), s[:-1]])
    
    # is_unique = (g != g_prev) OR (s != s_prev)
    is_unique = (g != g_prev) or (s != s_prev)
    
    # For first element of block 0, always count it
    # For other blocks, check if first element continues from previous block
    if pid == 0:
        # First block: first element is always unique
        first_is_unique = tl.full((BLOCK_SIZE,), False, tl.int1)
        first_is_unique = tl.where(tl.arange(0, BLOCK_SIZE) == 0, True, first_is_unique)
        is_unique = is_unique or first_is_unique
    else:
        # Check continuation from previous block
        prev_last_idx = BLOCK_SIZE - 1
        prev_last_g = tl.load(group_ptr + block_start - 1)
        prev_last_s = tl.load(supp_ptr + block_start - 1)
        first_g = tl.load(group_ptr + block_start)
        first_s = tl.load(supp_ptr + block_start)
        
        # If first element continues from previous block, it's not unique
        continues = (first_g == prev_last_g) and (first_s == prev_last_s)
        
        # Mask out the first element if it continues
        first_idx_is_unique = tl.where(tl.arange(0, BLOCK_SIZE) == 0, continues, False)
        is_unique = is_unique and not first_idx_is_unique
    
    # Now for each unique element, add 1 to its group's count
    # We need to do this per unique element, using atomic_add
    for i in range(BLOCK_SIZE):
        if i < n_elements - block_start:
            if tl.to_python_bool(is_unique[i]):
                g_val = tl.load(group_ptr + block_start + i)
                tl.atomic_add(output_ptr + g_val, 1)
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


def _launch_unique_count(
    group_ids: torch.Tensor,
    supp_ids: torch.Tensor,
    num_groups: int,
) -> torch.Tensor:
    """
    Optimized distinct count using sort + parallel scan.
    
    Steps:
    1. Sort by (group_id, supp_id) using GPU-optimized torch.sort
    2. Use Triton kernel to find unique transitions in parallel and count per group
    
    Expected speedup: comparable to or better than reference due to 
    parallel block processing vs sequential unique.
    """
    n = group_ids.numel()
    
    # Sort by (group, supp) - composite key approach
    max_supp = supp_ids.max().item() + 1
    composite_key = group_ids * max_supp + supp_ids
    
    sorted_idx = torch.argsort(composite_key, stable=True)
    sorted_group = group_ids[sorted_idx]
    sorted_supp = supp_ids[sorted_idx]
    
    # Output tensor for counts per group
    counts = torch.zeros(num_groups, dtype=torch.int64, device=group_ids.device)
    
    # Launch parallel kernel
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    
    _K._count_unique_kernel[grid](
        sorted_group, sorted_supp, counts, n,
    )
    
    return counts


def _query_core(
    group_ids: torch.Tensor,
    supp_ids: torch.Tensor,
    num_groups: int,
) -> torch.Tensor:
    """
    Count distinct ps_suppkey per group using optimized Triton kernel.
    
    Optimized approach:
    - Sort by (group_id, supp_id) using GPU-optimized torch.sort
    - Parallel Triton kernel to find unique transitions per block
    - Atomic add for efficient per-group counting
    
    This replaces torch.unique + scatter_add with sort + parallel scan.
    """
    return _launch_unique_count(group_ids, supp_ids, num_groups)


# run_query is copied verbatim from reference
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
