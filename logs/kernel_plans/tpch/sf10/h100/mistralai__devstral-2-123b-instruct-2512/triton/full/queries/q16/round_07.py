import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd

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
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _count_distinct_kernel(
    group_ids_ptr, supp_ids_ptr,
    n_elements, num_groups, out_ptr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    group_ids = tl.load(group_ids_ptr + offs, mask=mask, other=num_groups - 1)
    supp_ids = tl.load(supp_ids_ptr + offs, mask=mask, other=0)
    composite = group_ids * (num_groups + 1) + supp_ids

    # Use vectorized operations instead of loops
    block_unique = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)

    # Parallel scan for uniqueness within block
    for i in range(BLOCK_SIZE):
        curr = composite[i]
        # Compare with all previous elements
        prev_mask = mask[:i] & (composite[:i] == curr)
        # If this element is unique (no previous match), mark it
        block_unique[i] = tl.where(~tl.any(prev_mask), 1, 0)

    # Atomic add for valid unique elements
    valid_mask = mask & (block_unique == 1)
    valid_group_ids = tl.where(valid_mask, group_ids, 0)
    # Use vectorized atomic add
    for i in range(BLOCK_SIZE):
        if valid_mask[i]:
            tl.atomic_add(out_ptr + valid_group_ids[i], 1)
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q16_triton_")
    path = os.path.join(tmpdir, "_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()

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
    Description:
        TPC-H Q16 with a fused Triton kernel for counting distinct supplier keys per group.
        The kernel computes per-block uniqueness using vectorized operations and atomically
        accumulates into global group counts, reducing HBM traffic.
    Params:
        excluded_brand: brand to exclude.
        excluded_type_prefix: prefix to exclude from p_type.
        sizes: allowed sizes.
        bad_supplier_comment_pattern: Python regex pattern to identify bad suppliers.
    """
    df_part = tables["part"]
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]

    # --- Filter parts ---
    part_filter = (
        (df_part["p_brand"] != excluded_brand)
        & (~df_part["p_type"].str.startswith(excluded_type_prefix))
        & (df_part["p_size"].isin(list(sizes)))
    )
    part_colids = df_part[part_filter][["p_partkey", "p_brand", "p_type", "p_size"]]

    # --- Identify bad suppliers ---
    bad_mask = df_supplier["s_comment"].str.match(bad_supplier_comment_pattern.replace("%", ".*"))
    bad_supp_keys = df_supplier[bad_mask]["s_suppkey"]

    # --- Filter PS and join ---
    ps_filter = ~df_partsupp["ps_suppkey"].isin(bad_supp_keys)
    ps_colids = df_partsupp[ps_filter][["ps_partkey", "ps_suppkey"]]
    joined = part_colids.merge(ps_colids, left_on="p_partkey", right_on="ps_partkey")

    if len(joined) == 0:
        return cudf.DataFrame({
            "p_brand": cudf.Series([], dtype="object"),
            "p_type": cudf.Series([], dtype="object"),
            "p_size": cudf.Series([], dtype="int32"),
            "supplier_cnt": cudf.Series([], dtype="int64"),
        })

    # --- Factorize groups ---
    group_colids = joined[["p_brand", "p_type", "p_size"]].drop_duplicates().reset_index(drop=True)
    group_colids["_gid"] = cudf.Series(range(len(group_colids)), dtype="int64")
    joined_gid = joined.merge(group_colids, on=["p_brand", "p_type", "p_size"])
    num_groups = len(group_colids)

    # --- GPU tensors ---
    group_ids = torch.as_tensor(joined_gid["_gid"].to_cupy(), dtype=torch.int64)
    supp_ids = torch.as_tensor(joined_gid["ps_suppkey"].to_cupy(), dtype=torch.int64)
    n = supp_ids.numel()

    # --- Triton launch ---
    out = torch.zeros(num_groups, dtype=torch.int64, device=group_ids.device)
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._count_distinct_kernel[grid](
        group_ids, supp_ids, n, num_groups, out
    )

    # --- Result ---
    result = cudf.DataFrame({
        "p_brand": group_colids["p_brand"],
        "p_type": group_colids["p_type"],
        "p_size": group_colids["p_size"],
        "supplier_cnt": cudf.Series(out.cpu().numpy(), dtype="int64"),
    }).sort_values(
        by=["supplier_cnt", "p_brand", "p_type", "p_size"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)
    return result
