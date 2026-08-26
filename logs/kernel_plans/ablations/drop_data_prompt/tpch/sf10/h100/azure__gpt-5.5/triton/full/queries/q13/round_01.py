import os
import re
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
def _count_orders_masked_kernel(
    o_custkey_ptr,
    keep_ptr,
    counts_ptr,
    n_orders: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = offs < n_orders

    keep_vals = tl.load(keep_ptr + offs, mask=valid, other=0)
    keys = tl.load(o_custkey_ptr + offs, mask=valid, other=0)

    do_count = valid & keep_vals
    one = tl.full((BLOCK_SIZE,), 1, tl.int64)
    tl.atomic_add(counts_ptr + keys, one, sem="relaxed", mask=do_count)


@triton.jit
def _max_customer_count_kernel(
    c_custkey_ptr,
    counts_ptr,
    max_ptr,
    n_customers: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = offs < n_customers

    keys = tl.load(c_custkey_ptr + offs, mask=valid, other=0)
    vals = tl.load(counts_ptr + keys, mask=valid, other=0)
    vals = tl.where(valid, vals, 0)
    block_max = tl.max(vals, axis=0)
    tl.atomic_max(max_ptr, block_max, sem="relaxed")


@triton.jit
def _hist_customer_counts_small_kernel(
    c_custkey_ptr,
    counts_ptr,
    hist_ptr,
    n_customers: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    MAX_BINS: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = offs < n_customers

    keys = tl.load(c_custkey_ptr + offs, mask=valid, other=0)
    vals = tl.load(counts_ptr + keys, mask=valid, other=0)

    one = tl.full((BLOCK_SIZE,), 1, tl.int64)
    zero = tl.full((BLOCK_SIZE,), 0, tl.int64)

    for b in tl.static_range(0, MAX_BINS):
        addends = tl.where(valid & (vals == b), one, zero)
        partial = tl.sum(addends, axis=0)
        tl.atomic_add(hist_ptr + b, partial, sem="relaxed")


@triton.jit
def _hist_customer_counts_atomic_kernel(
    c_custkey_ptr,
    counts_ptr,
    hist_ptr,
    n_customers: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = offs < n_customers

    keys = tl.load(c_custkey_ptr + offs, mask=valid, other=0)
    vals = tl.load(counts_ptr + keys, mask=valid, other=0)

    one = tl.full((BLOCK_SIZE,), 1, tl.int64)
    tl.atomic_add(hist_ptr + vals, one, sem="relaxed", mask=valid)
'''


def _load_kernels() -> ModuleType:
    """Write Triton JIT kernels to a real Python file and import them from disk."""
    tmpdir = tempfile.mkdtemp(prefix="q13_triton_")
    path = os.path.join(tmpdir, "_q13_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)

    spec = importlib.util.spec_from_file_location("_q13_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to create import specification for Triton kernels")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _like_to_regex(pattern: str) -> str:
    """Convert a simple SQL LIKE pattern to a cuDF regex string."""
    if pattern == "%special%requests%":
        return "special.*requests"

    out: list[str] = []
    for ch in pattern:
        if ch == "%":
            out.append(".*")
        elif ch == "_":
            out.append(".")
        else:
            out.append(re.escape(ch))
    return "".join(out)


def _hist_capacity(max_count: int) -> int:
    """Choose a small static histogram capacity for the optimized Triton block histogram."""
    if max_count < 32:
        return 32
    if max_count < 64:
        return 64
    if max_count < 128:
        return 128
    return 256


def _launch_count_orders_masked(
    o_custkey: torch.Tensor,
    keep_mask: torch.Tensor,
    counts: torch.Tensor,
    block_size: int = 256,
) -> None:
    """
    GPU/Triton: count orders per customer in one masked pass.

    This avoids materializing a filtered orders table. cuDF computes the string predicate mask,
    then Triton directly consumes that mask and atomically increments the per-customer counts.
    """
    n_orders = int(o_custkey.numel())
    if n_orders == 0:
        return
    grid = (triton.cdiv(n_orders, block_size),)
    _K._count_orders_masked_kernel[grid](
        o_custkey,
        keep_mask,
        counts,
        n_orders,
        BLOCK_SIZE=block_size,
    )


def _launch_max_customer_count(
    c_custkey: torch.Tensor,
    counts: torch.Tensor,
    block_size: int = 1024,
) -> torch.Tensor:
    """
    GPU/Triton: reduce customer order counts to a single maximum count.

    The maximum determines the compact histogram size without using torch.unique or a large
    temporary distribution over all possible order rows.
    """
    max_out = torch.zeros(1, dtype=torch.int64, device=c_custkey.device)
    n_customers = int(c_custkey.numel())
    if n_customers == 0:
        return max_out
    grid = (triton.cdiv(n_customers, block_size),)
    _K._max_customer_count_kernel[grid](
        c_custkey,
        counts,
        max_out,
        n_customers,
        BLOCK_SIZE=block_size,
    )
    return max_out


def _launch_hist_customer_counts(
    c_custkey: torch.Tensor,
    counts: torch.Tensor,
    max_count: int,
    block_size: int = 1024,
) -> torch.Tensor:
    """
    GPU/Triton: build c_count -> custdist.

    For the normal TPC-H Q13 case the number of orders per customer is small, so the small-bin
    kernel does per-block reductions and emits far fewer global atomics than one atomic per
    customer. A generic atomic fallback preserves correctness for unusually large counts.
    """
    n_customers = int(c_custkey.numel())
    if n_customers == 0:
        return torch.empty(0, dtype=torch.int64, device=c_custkey.device)

    if max_count < 256:
        bin_count = _hist_capacity(max_count)
        hist = torch.zeros(bin_count, dtype=torch.int64, device=c_custkey.device)
        grid = (triton.cdiv(n_customers, block_size),)
        _K._hist_customer_counts_small_kernel[grid](
            c_custkey,
            counts,
            hist,
            n_customers,
            BLOCK_SIZE=block_size,
            MAX_BINS=bin_count,
        )
        return hist

    hist = torch.zeros(max_count + 1, dtype=torch.int64, device=c_custkey.device)
    grid = (triton.cdiv(n_customers, block_size),)
    _K._hist_customer_counts_atomic_kernel[grid](
        c_custkey,
        counts,
        hist,
        n_customers,
        BLOCK_SIZE=block_size,
    )
    return hist


def _query_core(
    c_custkey: torch.Tensor,
    o_custkey: torch.Tensor,
    keep_mask: torch.Tensor,
    num_customers: int,
) -> torch.Tensor:
    """
    GPU/Triton core for TPC-H Q13 after cuDF string predicate evaluation.

    Runs three Triton stages on GPU:
      1. masked order scan -> per-customer order counts,
      2. max count reduction for compact histogram sizing,
      3. customer scan -> histogram of c_count values.

    This replaces eager torch scatter_add + gather + unique/sort on the hot numeric path with
    fused/coalesced Triton scans and a small-bin histogram that reduces global atomic pressure.
    """
    counts = torch.zeros(num_customers + 1, dtype=torch.int64, device=c_custkey.device)
    _launch_count_orders_masked(o_custkey, keep_mask, counts)

    max_out = _launch_max_customer_count(c_custkey, counts)
    max_count = int(max_out.item())

    return _launch_hist_customer_counts(c_custkey, counts, max_count)


def run_query(
    tables: dict[str, cudf.DataFrame],
    comment_pattern: str = "%special%requests%",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            c_count,
            count(*) AS custdist
        FROM (
            SELECT
                c_custkey,
                count(o_orderkey)
            FROM
                customer
            LEFT OUTER JOIN orders ON c_custkey = o_custkey
            AND o_comment NOT LIKE '%special%requests%'
            GROUP BY c_custkey
        ) AS c_orders (c_custkey, c_count)
        GROUP BY c_count
        ORDER BY custdist DESC, c_count DESC;

    Description:
        TPC-H Q13 customer distribution by number of orders whose comments do not match the
        special-requests pattern. cuDF evaluates the string predicate because string regex is
        library-specialized there. The numeric hot path then stays on GPU in Triton: it consumes
        the boolean predicate mask directly, counts orders per customer, builds the c_count
        distribution, and leaves only the tiny final filter/sort to cuDF. This avoids materializing
        a filtered orders DataFrame and replaces torch scatter/unique temporaries with compact
        fused GPU passes.

    Params:
        tables: Dictionary containing cuDF DataFrames "customer" and "orders".
        comment_pattern: SQL LIKE pattern to exclude from orders; default is
            "%special%requests%".
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    if len(df_customer) == 0:
        return cudf.DataFrame(
            {
                "c_count": cudf.Series([], dtype="int64"),
                "custdist": cudf.Series([], dtype="int64"),
            }
        )

    regex = _like_to_regex(comment_pattern)
    contains = df_orders["o_comment"].str.contains(regex, regex=True)
    keep_orders = (~contains).fillna(False)

    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    o_custkey_t = torch.as_tensor(df_orders["o_custkey"].to_cupy(), dtype=torch.int64)
    keep_t = torch.as_tensor(keep_orders.to_cupy(), dtype=torch.bool)

    num_customers = int(df_customer["c_custkey"].max())
    hist_t = _query_core(c_custkey_t, o_custkey_t, keep_t, num_customers)

    c_count_t = torch.arange(hist_t.numel(), dtype=torch.int64, device=hist_t.device)
    result = cudf.DataFrame(
        {
            "c_count": c_count_t,
            "custdist": hist_t,
        }
    )
    result = result[result["custdist"] > 0]
    result = result.sort_values(["custdist", "c_count"], ascending=[False, False])
    return result.reset_index(drop=True)
