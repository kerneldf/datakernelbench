import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

# ----------------------------------------------------------------------
# CUDA source: fused existence join + group‑by count for TPCH Q4.
# All device code lives in this string and is compiled at import time.
# ----------------------------------------------------------------------
_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cstdint>

#define BLOCK_SIZE 1024

// ------------------------------------------------------------------
// Simple 64‑bit hash (Knuth multiplicative) for orderkey values.
// ------------------------------------------------------------------
static __device__ __forceinline__ uint64_t hash_int64(int64_t key) {
    uint64_t x = static_cast<uint64_t>(key);
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

/*
 * Build a hash table (open‑addressing, linear probing) that contains
 * all l_orderkey values where l_commitdate < l_receiptdate.
 * Empty slot sentinel = 0 (orderkey values are > 0).
 */
extern "C" __global__
void build_hash(const int64_t* __restrict__ l_orderkey,
                const int32_t* __restrict__ l_commit,
                const int32_t* __restrict__ l_receipt,
                const int64_t      n,
                unsigned long long* __restrict__ hash_table,
                const int64_t      mask)               // mask = table_size-1 (power‑of‑2)
{
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // keep only rows where commit < receipt
    if (l_commit[idx] >= l_receipt[idx]) return;

    int64_t key = l_orderkey[idx];
    uint64_t h   = hash_int64(key);
    int64_t pos  = static_cast<int64_t>(h & mask);

    // linear probing with atomicCAS
    while (true) {
        unsigned long long prev = atomicCAS(&hash_table[pos],
                                            0ULL,
                                            static_cast<unsigned long long>(key));
        if (prev == 0ULL || prev == static_cast<unsigned long long>(key)) {
            // inserted (prev==0) or already present
            break;
        }
        pos = (pos + 1) & mask;
    }
}

/*
 * Scan the orders table, apply the date filter, probe the hash table,
 * and atomically increment the per‑priority counters.
 */
extern "C" __global__
void count_orders(const int64_t* __restrict__ o_orderkey,
                  const int32_t* __restrict__ o_orderdate,
                  const int32_t* __restrict__ o_priority,
                  const int64_t      n_orders,
                  const int32_t      date_lo,
                  const int32_t      date_hi,
                  const unsigned long long* __restrict__ hash_table,
                  const int64_t      mask,
                  unsigned long long* __restrict__ counts)   // size = num_priorities
{
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_orders) return;

    int32_t odate = o_orderdate[idx];
    if (odate < date_lo || odate >= date_hi) return;   // date predicate

    int64_t key = o_orderkey[idx];
    uint64_t h   = hash_int64(key);
    int64_t pos  = static_cast<int64_t>(h & mask);
    bool found   = false;

    // probe hash table
    while (true) {
        unsigned long long stored = hash_table[pos];
        if (stored == 0ULL) {
            // empty slot → not present
            break;
        }
        if (stored == static_cast<unsigned long long>(key)) {
            found = true;
            break;
        }
        pos = (pos + 1) & mask;
    }

    if (found) {
        int32_t prio = o_priority[idx];
        // atomicAdd on unsigned long long (counts are small, contention low)
        atomicAdd(&counts[prio], 1ULL);
    }
}

/*
 * Launcher that builds the hash table and then performs the scan.
 * Returns a 1‑D tensor of int64 counts (size = num_priorities).
 */
torch::Tensor q4_launcher(torch::Tensor orderkey,          // int64
                          torch::Tensor orderdate,         // int32
                          torch::Tensor priority,          // int32
                          torch::Tensor line_orderkey,     // int64
                          torch::Tensor line_commit,       // int32
                          torch::Tensor line_receipt,      // int32
                          const int32_t date_lo,
                          const int32_t date_hi,
                          const int32_t num_priorities)
{
    // ----- sanity checks ------------------------------------------------
    TORCH_CHECK(orderkey.is_cuda(),    "orderkey must be a CUDA tensor");
    TORCH_CHECK(orderdate.is_cuda(),   "orderdate must be a CUDA tensor");
    TORCH_CHECK(priority.is_cuda(),    "priority must be a CUDA tensor");
    TORCH_CHECK(line_orderkey.is_cuda(),"line_orderkey must be a CUDA tensor");
    TORCH_CHECK(line_commit.is_cuda(), "line_commit must be a CUDA tensor");
    TORCH_CHECK(line_receipt.is_cuda(),"line_receipt must be a CUDA tensor");

    // ----- ensure contiguous ------------------------------------------------
    orderkey      = orderkey.contiguous();
    orderdate     = orderdate.contiguous();
    priority      = priority.contiguous();
    line_orderkey = line_orderkey.contiguous();
    line_commit   = line_commit.contiguous();
    line_receipt  = line_receipt.contiguous();

    const int64_t n_line   = line_orderkey.size(0);
    // hash table size = next power‑of‑two >= 2 * n_line (load factor ≤ 0.5)
    int64_t table_size = 1;
    while (table_size < n_line * 2) table_size <<= 1;
    int64_t mask = table_size - 1;

    // allocate hash table initialized to 0 (empty sentinel)
    auto options = orderkey.options(); // same device, dtype int64
    auto hash_table = torch::full({table_size},
                                  static_cast<unsigned long long>(0ULL),
                                  options.dtype(torch::kUInt64));

    // allocate per‑priority counters (uint64, later cast to int64)
    auto counts = torch::zeros({num_priorities},
                               options.dtype(torch::kUInt64));

    const int threads = BLOCK_SIZE;
    const int blocks_line = static_cast<int>((n_line + threads - 1) / threads);
    build_hash<<<blocks_line, threads>>>(
        orderkey.data_ptr<int64_t>(),
        line_commit.data_ptr<int32_t>(),
        line_receipt.data_ptr<int32_t>(),
        n_line,
        reinterpret_cast<unsigned long long*>(hash_table.data_ptr<uint64_t>()),
        mask);

    const int64_t n_orders = orderkey.size(0);
    const int blocks_order = static_cast<int>((n_orders + threads - 1) / threads);
    count_orders<<<blocks_order, threads>>>(
        orderkey.data_ptr<int64_t>(),
        orderdate.data_ptr<int32_t>(),
        priority.data_ptr<int32_t>(),
        n_orders,
        date_lo,
        date_hi,
        reinterpret_cast<const unsigned long long*>(hash_table.data_ptr<uint64_t>()),
        mask,
        reinterpret_cast<unsigned long long*>(counts.data_ptr<uint64_t>()));

    // synchronize to surface any launch errors
    cudaDeviceSynchronize();

    // cast counts back to signed int64 for downstream Python code
    return counts.to(torch::kInt64);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q4_launcher", &q4_launcher,
          "TPCH Q4 – fused existence‑join + group‑by count (CUDA)");
}
'''

# ----------------------------------------------------------------------
# Compile the CUDA source at import time.
# ----------------------------------------------------------------------
def _load_cuda():
    """Compile the embedded CUDA source and return the loaded module."""
    tmpdir = tempfile.mkdtemp(prefix="q04_cuda_")
    cu_path = os.path.join(tmpdir, "q04_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)

    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)

    # H100 = sm_90
    return load(
        name="q04_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )

_EXT = _load_cuda()   # compiled extension, cached per process

# ----------------------------------------------------------------------
# Core GPU computation – launches the fused CUDA kernels.
# ----------------------------------------------------------------------
def _query_core(
    o_orderkey: torch.Tensor,
    o_orderdate_days: torch.Tensor,
    o_priority_codes: torch.Tensor,
    l_orderkey: torch.Tensor,
    l_commitdate_days: torch.Tensor,
    l_receiptdate_days: torch.Tensor,
    date_lo_days: int,
    date_hi_days: int,
    num_priorities: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Execute the fused existence‑join + group‑by kernel for TPCH Q4.

    Returns
    -------
    priority_ids : torch.Tensor (int64, device=cuda)
        Priority code values that have a non‑zero count.
    counts : torch.Tensor (int64, device=cuda)
        Corresponding order counts.
    """
    # Launch CUDA kernel; it returns a full counts vector (size = num_priorities)
    counts = _EXT.q4_launcher(
        o_orderkey,
        o_orderdate_days,
        o_priority_codes,
        l_orderkey,
        l_commitdate_days,
        l_receiptdate_days,
        date_lo_days,
        date_hi_days,
        num_priorities,
    )
    # Generate contiguous priority ids and filter out zeros
    priority_ids = torch.arange(num_priorities,
                               device=counts.device,
                               dtype=torch.int64)
    nz = counts > 0
    return priority_ids[nz], counts[nz]

# ----------------------------------------------------------------------
# Public API – matches the reference implementation.
# ----------------------------------------------------------------------
def run_query(
    tables: dict[str, cudf.DataFrame],
    date_lo: str = "1993-07-01",
    date_hi: str = "1993-10-01",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT o_orderpriority,
               count(*) AS order_count
        FROM orders
        WHERE o_orderdate >= CAST('1993-07-01' AS date)
          AND o_orderdate <  CAST('1993-10-01' AS date)
          AND EXISTS (SELECT *
                      FROM lineitem
                      WHERE l_orderkey = o_orderkey
                        AND l_commitdate < l_receiptdate)
        GROUP BY o_orderpriority
        ORDER BY o_orderpriority;

    Description:
        The hot path (filter, semi‑join, group‑by) is executed entirely on
        the GPU in a single fused CUDA launch.  A hash table of qualifying
        lineitem orderkeys is built, then each order row probes that table
        and atomically increments a per‑priority counter.  This eliminates
        the multiple passes (filter → unique → isin → bincount) used by the
        reference plan and reduces global memory traffic, yielding a faster
        execution on H100.

    Params
    ------
        date_lo : str
            Inclusive lower bound for o_orderdate (default '1993-07-01').
        date_hi : str
            Exclusive upper bound for o_orderdate (default '1993-10-01').

    Returns
    -------
    cudf.DataFrame
        Columns: o_orderpriority (object), order_count (int64),
        sorted by o_orderpriority.
    """
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    # Convert date bounds to integer days since epoch
    date_lo_days = int(pd.to_datetime(date_lo).timestamp() // 86400)
    date_hi_days = int(pd.to_datetime(date_hi).timestamp() // 86400)

    # Encode order priority as categorical codes (same as reference)
    priority_cat = df_orders["o_orderpriority"].astype("category")
    priority_codes = priority_cat.cat.codes
    priority_categories = priority_cat.cat.categories.to_pandas().tolist()
    num_priorities = len(priority_categories)

    # Transfer necessary columns to CUDA tensors
    o_orderkey_t = torch.as_tensor(df_orders["o_orderkey"].to_cupy(),
                                   dtype=torch.int64)
    o_orderdate_days_t = torch.as_tensor(
        ((df_orders["o_orderdate"].astype("int64") // 86400)
         .astype("int32")).to_cupy(),
        dtype=torch.int32,
    )
    o_priority_codes_t = torch.as_tensor(priority_codes.to_cupy(),
                                         dtype=torch.int32)

    l_orderkey_t = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(),
                                   dtype=torch.int64)
    l_commitdate_days_t = torch.as_tensor(
        ((df_lineitem["l_commitdate"].astype("int64") // 86400)
         .astype("int32")).to_cupy(),
        dtype=torch.int32,
    )
    l_receiptdate_days_t = torch.as_tensor(
        ((df_lineitem["l_receiptdate"].astype("int64") // 86400)
         .astype("int32")).to_cupy(),
        dtype=torch.int32,
    )

    # GPU computation
    priority_ids_t, counts_t = _query_core(
        o_orderkey_t,
        o_orderdate_days_t,
        o_priority_codes_t,
        l_orderkey_t,
        l_commitdate_days_t,
        l_receiptdate_days_t,
        date_lo_days,
        date_hi_days,
        num_priorities,
    )

    # Map integer codes back to priority strings
    priority_ids_host = priority_ids_t.cpu().tolist()
    priority_strs = [priority_categories[i] for i in priority_ids_host]

    result = cudf.DataFrame({
        "o_orderpriority": cudf.Series(priority_strs, dtype="object"),
        "order_count": counts_t,
    })
    result = result.sort_values("o_orderpriority").reset_index(drop=True)
    return result
