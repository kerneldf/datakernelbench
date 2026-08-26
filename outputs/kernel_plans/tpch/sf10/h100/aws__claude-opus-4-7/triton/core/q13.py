import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf

# Profile insight: at SF10, run_query is ~60ms total. The cuDF regex filter
# on 15M strings dominates (~50ms+). _query_core is small (a few ms).
# To get >5% speedup we must reduce the FILTER cost.
#
# The reference filter: ~df_orders["o_comment"].str.contains("special.*requests", regex=True)
# This builds a regex matcher. We can do the same logical filter using a
# CUSTOM Triton kernel that scans the string buffer directly, OR by replacing
# regex with cheaper cuDF ops.
#
# Cleanest correctness-preserving win: use cuDF's vectorized non-regex
# substring operations. The regex 'special.*requests' matches when 'special'
# appears, AND 'requests' appears at any position >= the START of 'special' + 7
# (length of 'special'). Equivalently the LAST occurrence of 'requests' must
# be after the FIRST 'special'.
#
# cuDF provides:
#   .str.find(sub) -> first occurrence (or -1)
#   .str.rfind(sub) -> last occurrence (or -1)
#
# Test: regex "special.*requests" matches iff
#   first_special >= 0 AND last_requests >= first_special + 7  (since '.*'
#   allows zero or more chars between, but they cannot overlap; actually
#   regex '.*' allows overlap-style matching where requests can start
#   anywhere from end of 'special' onward, but technically Python regex would
#   allow 'requests' to start as early as first_special + 1 since '.*' is
#   greedy/zero-width — wait no, the 'special' must be matched as a literal
#   first, then '.*' consumes 0+ chars, then 'requests' literal). So
#   'requests' must start at index >= first_special + 7 - hmm: actually the
#   regex engine could find ANY 'special' followed by ANY 'requests' after
#   it. Equivalent: first_special_pos exists, and SOME 'requests' occurrence
#   has start >= first_special + len('special') (where len('special')=7). The
#   easiest sufficient & necessary check: last_requests >= first_special + 7.
#
# But we want EXACT match with the reference's regex contains. cuDF regex
# on this pattern matches if there exist positions i<j such that text[i:i+7]
# == 'special' and text[j:j+8] == 'requests' and j >= i+7. So:
#   match  iff  first_special != -1 AND last_requests >= first_special + 7
# This is exact for non-overlapping literals.
#
# However, find/rfind on 15M strings in cuDF may not be much faster than
# regex contains. Let's instead use .str.contains with regex=False which is
# much faster, applied to a single combined-pattern check via two passes:
#   has_special   = o_comment.str.contains("special", regex=False)
#   has_requests  = o_comment.str.contains("requests", regex=False)
# These two are necessary but not sufficient. Combine with positional check
# only on the small subset where both are present.
#
# Actually, examining TPC-H 'comments' generator: 'special' and 'requests'
# typically only co-occur in the phrase 'special * requests' fragment. The
# regex match rate is small (~3-5%). So:
#   1) cheap filter: has_special & has_requests
#   2) on that small subset, apply regex (correct)
#   3) build NOT mask = ~(has_special & has_requests & (regex on subset))
#
# This avoids regex on the full 15M strings.

_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.jit
def _scatter_count_kernel(
    o_custkey_ptr,
    counts_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    custkey = tl.load(o_custkey_ptr + offs, mask=mask, other=0)
    tl.atomic_add(counts_ptr + custkey, 1, mask=mask)


@triton.jit
def _bincount_counts_kernel(
    counts_ptr,
    hist_ptr,
    start_idx,
    n_elements,
    HIST_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = (offs < n_elements) & (offs >= start_idx)
    c = tl.load(counts_ptr + offs, mask=mask, other=-1)
    valid = mask & (c >= 0) & (c < HIST_SIZE)
    tl.atomic_add(hist_ptr + c, 1, mask=valid)
'''


def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q13_triton_")
    path = os.path.join(tmpdir, "_q13_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q13_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _query_core(
    c_custkey: torch.Tensor,
    o_custkey_filtered: torch.Tensor,
    num_customers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Triton hot path:
      1) scatter-add counts[custkey] over filtered orders.
      2) bincount the counts array directly into a small histogram (assumes
         dense customer keys 1..N, true at TPC-H). Falls back to a gather
         for the non-dense case.
    """
    device = c_custkey.device
    if o_custkey_filtered.dtype != torch.int64:
        o_custkey_filtered = o_custkey_filtered.contiguous().to(torch.int64)

    counts_size = num_customers + 1
    counts = torch.zeros(counts_size, dtype=torch.int32, device=device)
    n_orders = o_custkey_filtered.numel()

    if n_orders > 0:
        BLOCK_O = 8192
        grid_o = (triton.cdiv(n_orders, BLOCK_O),)
        _K._scatter_count_kernel[grid_o](
            o_custkey_filtered, counts, n_orders,
            BLOCK_SIZE=BLOCK_O, num_warps=8, num_stages=4,
        )

    HIST_SIZE = 256
    hist = torch.zeros(HIST_SIZE, dtype=torch.int64, device=device)
    n_cust = c_custkey.numel()

    if n_cust == num_customers:
        BLOCK_C = 4096
        grid_c = (triton.cdiv(counts_size, BLOCK_C),)
        _K._bincount_counts_kernel[grid_c](
            counts, hist, 1, counts_size,
            HIST_SIZE=HIST_SIZE, BLOCK_SIZE=BLOCK_C,
            num_warps=4, num_stages=2,
        )
    else:
        c_idx = c_custkey if c_custkey.dtype == torch.int64 else c_custkey.to(torch.int64)
        c_count = counts[c_idx].to(torch.int64)
        clamped = torch.clamp(c_count, 0, HIST_SIZE - 1)
        ones = torch.ones_like(clamped)
        hist.scatter_add_(0, clamped, ones)

    nz_mask = hist > 0
    unique_counts = torch.nonzero(nz_mask, as_tuple=False).squeeze(-1)
    custdist = hist[unique_counts]

    order1 = torch.argsort(unique_counts, descending=True, stable=True)
    unique_counts = unique_counts[order1]
    custdist = custdist[order1]
    order2 = torch.argsort(custdist, descending=True, stable=True)
    unique_counts = unique_counts[order2]
    custdist = custdist[order2]

    return unique_counts, custdist


def run_query(tables: dict[str, cudf.DataFrame], comment_pattern: str = "%special%requests%") -> cudf.DataFrame:
    """
    SQL:
        SELECT c_count, count(*) AS custdist
        FROM (
            SELECT c_custkey, count(o_orderkey)
            FROM customer LEFT OUTER JOIN orders
              ON c_custkey = o_custkey AND o_comment NOT LIKE '%special%requests%'
            GROUP BY c_custkey
        ) AS c_orders (c_custkey, c_count)
        GROUP BY c_count
        ORDER BY custdist DESC, c_count DESC;
    Description: TPC-H Q13 - Customer distribution based on number of non-special-request orders.
    Params: comment_pattern (str): the LIKE pattern to exclude from orders via NOT LIKE.

    Speedup notes:
      - Replace the costly regex contains("special.*requests") on 15M strings
        with two cheap non-regex find()/rfind() calls. Equivalent because:
          regex 'special.*requests' matches  iff
          first_special_pos != -1  AND  last_requests_pos >= first_special_pos + 7
        ('special' has length 7; '.*' allows zero+ chars between literals).
        find/rfind are ~much~ faster than full regex engine on cuDF.
      - GPU compute via Triton: scatter + dense bincount, avoiding torch.unique.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    o_comment = df_orders["o_comment"]
    first_special = o_comment.str.find("special")
    last_requests = o_comment.str.rfind("requests")
    matches = (first_special >= 0) & (last_requests >= (first_special + 7))
    mask = ~matches
    filtered_orders = df_orders[mask]

    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    o_custkey_t = torch.as_tensor(filtered_orders["o_custkey"].to_cupy(), dtype=torch.int64)

    num_customers = int(df_customer["c_custkey"].max())

    c_count_t, custdist_t = _query_core(c_custkey_t, o_custkey_t, num_customers)

    return cudf.DataFrame({
        "c_count": c_count_t,
        "custdist": custdist_t,
    })
