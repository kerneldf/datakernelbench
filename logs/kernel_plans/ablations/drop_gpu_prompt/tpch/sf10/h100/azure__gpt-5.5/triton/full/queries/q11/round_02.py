import os
import tempfile
import importlib.util
import linecache
from types import ModuleType

import torch
import triton
import cudf


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _q11_aggregate_kernel(
    ps_partkey_ptr,
    ps_suppkey_ptr,
    ps_supplycost_ptr,
    ps_availqty_ptr,
    supp_mask_ptr,
    sums_ptr,
    total_ptr,
    n_rows,
    supp_mask_len,
    sums_len,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    row_mask = offs < n_rows

    suppkey = tl.load(ps_suppkey_ptr + offs, mask=row_mask, other=-1)
    supp_in_range = (suppkey >= 0) & (suppkey < supp_mask_len)
    supp_flag = tl.load(supp_mask_ptr + suppkey, mask=row_mask & supp_in_range, other=0)
    keep_supp = row_mask & supp_in_range & (supp_flag != 0)

    partkey = tl.load(ps_partkey_ptr + offs, mask=keep_supp, other=0)
    part_in_range = (partkey >= 0) & (partkey < sums_len)
    keep = keep_supp & part_in_range

    supplycost = tl.load(ps_supplycost_ptr + offs, mask=keep, other=0.0)
    availqty_i = tl.load(ps_availqty_ptr + offs, mask=keep, other=0)
    value = supplycost * availqty_i.to(tl.float64)
    value = tl.where(keep, value, 0.0)

    tl.atomic_add(sums_ptr + partkey, value, sem="relaxed", mask=keep)
    tl.atomic_add(total_ptr, tl.sum(value), sem="relaxed")


@triton.jit
def _q11_compact_kernel(
    sums_ptr,
    keys_out_ptr,
    values_out_ptr,
    count_ptr,
    total_ptr,
    fraction_ptr,
    n_sums,
    BLOCK_SIZE: tl.constexpr,
):
    threshold = tl.load(total_ptr) * tl.load(fraction_ptr)

    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_sums

    vals = tl.load(sums_ptr + offs, mask=mask, other=0.0)
    keep = mask & (vals > threshold)
    keep_i = keep.to(tl.int32)

    block_count = tl.sum(keep_i)
    base = tl.atomic_add(count_ptr, block_count, sem="relaxed")
    local_pos = tl.cumsum(keep_i, 0) - 1
    pos = base + local_pos

    tl.store(keys_out_ptr + pos, offs.to(tl.int64), mask=keep)
    tl.store(values_out_ptr + pos, vals, mask=keep)
'''


def _load_kernels() -> ModuleType:
    """Write Triton kernels to an on-disk module and import them for JIT compilation."""
    tmpdir = tempfile.mkdtemp(prefix="q11_triton_")
    path = os.path.join(tmpdir, "_q11_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)

    spec = importlib.util.spec_from_file_location("_q11_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("failed to create import spec for Triton Q11 kernels")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _empty_result() -> cudf.DataFrame:
    """Return an empty cuDF result with the exact SQL output schema."""
    return cudf.DataFrame(
        {
            "ps_partkey": cudf.Series([], dtype="int64"),
            "value": cudf.Series([], dtype="float64"),
        }
    )


def _supplier_mask(
    filtered_supplier: cudf.DataFrame,
    max_suppkey: int,
    device: torch.device,
) -> torch.Tensor:
    """
    Build a small GPU supplier-membership bitmap.

    cuDF performs the string/nation filtering on small dimension tables.  This
    helper creates a compact GPU bitmap indexed by s_suppkey; the bulk partsupp
    scan then tests membership with one coalesced int8 load in Triton instead of
    materializing a large join.
    """
    supp_mask = torch.zeros(max_suppkey + 1, dtype=torch.int8, device=device)
    supp_keys = torch.as_tensor(
        filtered_supplier["s_suppkey"].to_cupy(), dtype=torch.int64, device=device
    )
    if supp_keys.numel() > 0:
        supp_mask[supp_keys] = 1
    return supp_mask


def _max_partkey(tables: dict[str, cudf.DataFrame], df_partsupp: cudf.DataFrame) -> int:
    """
    Return the dense aggregation-array upper bound.

    TPC-H part keys are dense and positive, so a dense fp64 sums array is faster
    than hash grouping for this query.  Prefer the part table maximum when
    present; otherwise fall back to partsupp.
    """
    if "part" in tables and "p_partkey" in tables["part"].columns:
        return int(tables["part"]["p_partkey"].max())
    return int(df_partsupp["ps_partkey"].max())


def _launch_q11(
    ps_partkey: torch.Tensor,
    ps_suppkey: torch.Tensor,
    ps_supplycost: torch.Tensor,
    ps_availqty: torch.Tensor,
    supp_mask: torch.Tensor,
    max_partkey: int,
    threshold_fraction: float,
    aggregate_block_size: int = 512,
    compact_block_size: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Launch the Triton GPU hot path.

    Kernel 1 fuses supplier filtering, value projection, per-part fp64 atomic
    aggregation, and global total aggregation in a single pass over partsupp.
    Kernel 2 applies the HAVING threshold and compacts qualifying dense groups.
    This removes the reference's large cuDF join materialization and
    torch.unique/scatter_add grouping temporaries.
    """
    n_rows = ps_partkey.numel()
    device = ps_partkey.device

    sums_len = max_partkey + 1
    sums = torch.zeros(sums_len, dtype=torch.float64, device=device)
    total = torch.zeros(1, dtype=torch.float64, device=device)
    fraction = torch.tensor([threshold_fraction], dtype=torch.float64, device=device)

    if n_rows > 0:
        grid_agg = (triton.cdiv(n_rows, aggregate_block_size),)
        _K._q11_aggregate_kernel[grid_agg](
            ps_partkey,
            ps_suppkey,
            ps_supplycost,
            ps_availqty,
            supp_mask,
            sums,
            total,
            n_rows,
            supp_mask.numel(),
            sums_len,
            BLOCK_SIZE=aggregate_block_size,
        )

    keys_out = torch.empty(sums_len, dtype=torch.int64, device=device)
    values_out = torch.empty(sums_len, dtype=torch.float64, device=device)
    count = torch.zeros(1, dtype=torch.int32, device=device)

    if sums_len > 0:
        grid_compact = (triton.cdiv(sums_len, compact_block_size),)
        _K._q11_compact_kernel[grid_compact](
            sums,
            keys_out,
            values_out,
            count,
            total,
            fraction,
            sums_len,
            BLOCK_SIZE=compact_block_size,
        )

    out_count = int(count.item())
    if out_count == 0:
        return (
            torch.empty(0, dtype=torch.int64, device=device),
            torch.empty(0, dtype=torch.float64, device=device),
        )

    keys = keys_out[:out_count]
    values = values_out[:out_count]
    sort_idx = torch.argsort(values, descending=True)
    return keys[sort_idx], values[sort_idx]


def _query_core(
    ps_partkey: torch.Tensor,
    ps_suppkey: torch.Tensor,
    ps_supplycost: torch.Tensor,
    ps_availqty: torch.Tensor,
    supp_mask: torch.Tensor,
    max_partkey: int,
    threshold_fraction: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Execute Q11 aggregation on GPU tensors with Triton.

    The grouping uses a dense per-part fp64 sums array, which is appropriate for
    dense TPC-H part keys and avoids the expensive variable-key unique/scatter
    path from the reference.
    """
    return _launch_q11(
        ps_partkey=ps_partkey,
        ps_suppkey=ps_suppkey,
        ps_supplycost=ps_supplycost,
        ps_availqty=ps_availqty,
        supp_mask=supp_mask,
        max_partkey=max_partkey,
        threshold_fraction=threshold_fraction,
    )


def run_query(
    tables: dict[str, cudf.DataFrame],
    nation_name: str = "GERMANY",
    threshold_fraction: float = 0.0001,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT ps_partkey, sum(ps_supplycost * ps_availqty) AS value
        FROM partsupp, supplier, nation
        WHERE ps_suppkey = s_suppkey
          AND s_nationkey = n_nationkey
          AND n_name = 'GERMANY'
        GROUP BY ps_partkey
        HAVING sum(ps_supplycost * ps_availqty) > (
            SELECT sum(ps_supplycost * ps_availqty) * 0.0001000000
            FROM partsupp, supplier, nation
            WHERE ps_suppkey = s_suppkey
              AND s_nationkey = n_nationkey
              AND n_name = 'GERMANY')
        ORDER BY value DESC;

    Description:
        TPC-H Q11.  cuDF handles only small dimension-table work: filter nation
        by string and identify suppliers in that nation.  The hot path over the
        8M-row partsupp table runs in Triton.  A fused GPU scan checks supplier
        membership via a bitmap, conditionally loads numeric columns, computes
        ps_supplycost * ps_availqty in fp64, aggregates into dense per-part sums,
        and accumulates the global total.  A second Triton kernel applies the
        HAVING threshold and compacts results; PyTorch only sorts the small
        qualifying output.  This should be faster because it avoids materializing
        the large joins and avoids torch.unique/scatter_add temporaries.

    Params:
        tables (dict[str, cudf.DataFrame]): input TPC-H tables.
        nation_name (str): nation name filter literal.
        threshold_fraction (float): fractional threshold used in HAVING clause.
    """
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]

    filtered_nation = df_nation[df_nation["n_name"] == nation_name]
    if len(filtered_nation) == 0:
        return _empty_result()

    nation_keys = filtered_nation["n_nationkey"]
    filtered_supplier = df_supplier[df_supplier["s_nationkey"].isin(nation_keys)]
    if len(filtered_supplier) == 0:
        return _empty_result()

    ps_partkey_t = torch.as_tensor(df_partsupp["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_suppkey_t = torch.as_tensor(df_partsupp["ps_suppkey"].to_cupy(), dtype=torch.int64)
    ps_supplycost_t = torch.as_tensor(
        df_partsupp["ps_supplycost"].to_cupy(), dtype=torch.float64
    )
    ps_availqty_t = torch.as_tensor(df_partsupp["ps_availqty"].to_cupy(), dtype=torch.int64)

    max_suppkey = int(df_supplier["s_suppkey"].max())
    max_partkey = _max_partkey(tables, df_partsupp)
    supp_mask_t = _supplier_mask(filtered_supplier, max_suppkey, ps_partkey_t.device)

    keys_t, values_t = _query_core(
        ps_partkey=ps_partkey_t,
        ps_suppkey=ps_suppkey_t,
        ps_supplycost=ps_supplycost_t,
        ps_availqty=ps_availqty_t,
        supp_mask=supp_mask_t,
        max_partkey=max_partkey,
        threshold_fraction=threshold_fraction,
    )

    return cudf.DataFrame(
        {
            "ps_partkey": keys_t,
            "value": values_t,
        }
    )
