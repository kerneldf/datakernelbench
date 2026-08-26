import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

# ---------------------------------------------------------------------------
# CUDA source: fused filter + direct-address flag array + priority bincount
# Fixes:
#   - atomicOr on uint8 → use unsigned int array, cast index
#   - atomicAdd on int64_t → use unsigned long long (CUDA supports this)
#   - shared memory atomicAdd → use unsigned long long for sh_counts
# ---------------------------------------------------------------------------

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define BLOCK_SIZE 1024

// ---------------------------------------------------------------------------
// Pass 1: scan lineitem, mark orderkeys where commitdate < receiptdate
// key_flags: array of unsigned int, indexed by orderkey (direct address)
// Use atomicOr with unsigned int (CUDA supports int/uint atomicOr natively)
// ---------------------------------------------------------------------------
__global__ void build_qualifying_keys(
    const int64_t* __restrict__ l_orderkey,
    const int32_t* __restrict__ l_commitdate,
    const int32_t* __restrict__ l_receiptdate,
    unsigned int*  __restrict__ key_flags,   // out: 1 if key qualifies
    int64_t n_lineitem
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_lineitem) return;
    if (l_commitdate[idx] < l_receiptdate[idx]) {
        // direct address; orderkeys are 1-based
        atomicOr(&key_flags[l_orderkey[idx]], 1u);
    }
}

// ---------------------------------------------------------------------------
// Pass 2: filter orders by date range, check EXISTS via key_flags,
// accumulate per-priority counts using shared memory (unsigned long long)
// then atomicAdd to global counts once per block per bucket.
// num_priorities is small (5 for TPC-H).
// ---------------------------------------------------------------------------
__global__ void count_orders_by_priority(
    const int64_t*      __restrict__ o_orderkey,
    const int32_t*      __restrict__ o_orderdate,
    const int32_t*      __restrict__ o_priority_code,
    const unsigned int* __restrict__ key_flags,
    int32_t date_lo,
    int32_t date_hi,
    int32_t num_priorities,
    unsigned long long* __restrict__ counts,   // out: [num_priorities]
    int64_t n_orders
) {
    // shared accumulator per priority (max 32 is more than enough for TPC-H)
    extern __shared__ unsigned long long sh_counts[];

    // initialise shared mem to zero
    for (int p = threadIdx.x; p < num_priorities; p += blockDim.x)
        sh_counts[p] = 0ULL;
    __syncthreads();

    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_orders) {
        int32_t od = o_orderdate[idx];
        if (od >= date_lo && od < date_hi) {
            int64_t ok = o_orderkey[idx];
            if (key_flags[ok] != 0u) {
                int32_t pri = o_priority_code[idx];
                atomicAdd(&sh_counts[pri], 1ULL);
            }
        }
    }
    __syncthreads();

    // thread 0 flushes shared to global (small loop, num_priorities ~ 5)
    if (threadIdx.x == 0) {
        for (int p = 0; p < num_priorities; p++) {
            if (sh_counts[p] > 0ULL)
                atomicAdd(&counts[p], sh_counts[p]);
        }
    }
}

// ---------------------------------------------------------------------------
// Launcher: returns counts tensor [num_priorities] on CUDA (int64)
// ---------------------------------------------------------------------------
torch::Tensor q4_launcher(
    torch::Tensor l_orderkey,          // int64
    torch::Tensor l_commitdate,        // int32 epoch days
    torch::Tensor l_receiptdate,       // int32 epoch days
    torch::Tensor o_orderkey,          // int64
    torch::Tensor o_orderdate,         // int32 epoch days
    torch::Tensor o_priority_code,     // int32
    int64_t max_orderkey,
    int32_t date_lo,
    int32_t date_hi,
    int32_t num_priorities
) {
    TORCH_CHECK(l_orderkey.scalar_type()      == torch::kInt64, "l_orderkey must be int64");
    TORCH_CHECK(l_commitdate.scalar_type()    == torch::kInt32, "l_commitdate must be int32");
    TORCH_CHECK(l_receiptdate.scalar_type()   == torch::kInt32, "l_receiptdate must be int32");
    TORCH_CHECK(o_orderkey.scalar_type()      == torch::kInt64, "o_orderkey must be int64");
    TORCH_CHECK(o_orderdate.scalar_type()     == torch::kInt32, "o_orderdate must be int32");
    TORCH_CHECK(o_priority_code.scalar_type() == torch::kInt32, "o_priority_code must be int32");

    l_orderkey      = l_orderkey.contiguous().cuda();
    l_commitdate    = l_commitdate.contiguous().cuda();
    l_receiptdate   = l_receiptdate.contiguous().cuda();
    o_orderkey      = o_orderkey.contiguous().cuda();
    o_orderdate     = o_orderdate.contiguous().cuda();
    o_priority_code = o_priority_code.contiguous().cuda();

    int64_t n_lineitem = l_orderkey.numel();
    int64_t n_orders   = o_orderkey.numel();

    // key_flags: unsigned int array, index = orderkey value (1-based)
    // torch::kInt32 used to store unsigned int (same width, reinterpret)
    auto key_flags_t = torch::zeros({max_orderkey + 1},
        torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
    unsigned int* key_flags_ptr = reinterpret_cast<unsigned int*>(
        key_flags_t.data_ptr<int32_t>());

    // Pass 1: build qualifying keys
    {
        int blocks = (int)((n_lineitem + BLOCK_SIZE - 1) / BLOCK_SIZE);
        build_qualifying_keys<<<blocks, BLOCK_SIZE>>>(
            l_orderkey.data_ptr<int64_t>(),
            l_commitdate.data_ptr<int32_t>(),
            l_receiptdate.data_ptr<int32_t>(),
            key_flags_ptr,
            n_lineitem
        );
    }

    // Output counts: unsigned long long on device, then convert to int64
    auto counts_ull = torch::zeros({(int64_t)num_priorities},
        torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA));
    unsigned long long* counts_ptr = reinterpret_cast<unsigned long long*>(
        counts_ull.data_ptr<int64_t>());

    // Pass 2: count qualifying orders by priority
    {
        int blocks = (int)((n_orders + BLOCK_SIZE - 1) / BLOCK_SIZE);
        int sh_size = (int)(num_priorities * sizeof(unsigned long long));
        count_orders_by_priority<<<blocks, BLOCK_SIZE, sh_size>>>(
            o_orderkey.data_ptr<int64_t>(),
            o_orderdate.data_ptr<int32_t>(),
            o_priority_code.data_ptr<int32_t>(),
            key_flags_ptr,
            date_lo, date_hi, num_priorities,
            counts_ptr,
            n_orders
        );
    }

    return counts_ull;  // int64 tensor [num_priorities]
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q4_launcher", &q4_launcher,
          "TPC-H Q4: fused EXISTS-join + priority bincount (CUDA fused kernel)");
}
'''


def _load_cuda() -> object:
    """Compile the CUDA extension once at import time."""
    tmpdir = tempfile.mkdtemp(prefix="q4_cuda_")
    cu_path = os.path.join(tmpdir, "_q4_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q4_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )


_EXT = _load_cuda()  # compile once at import


# ---------------------------------------------------------------------------
# run_query
# ---------------------------------------------------------------------------

def run_query(
    tables: dict[str, cudf.DataFrame],
    date_lo: str = "1993-07-01",
    date_hi: str = "1993-10-01",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT o_orderpriority, count(*) AS order_count
        FROM orders
        WHERE o_orderdate >= CAST('1993-07-01' AS date)
          AND o_orderdate < CAST('1993-10-01' AS date)
          AND EXISTS (
              SELECT * FROM lineitem
              WHERE l_orderkey = o_orderkey
                AND l_commitdate < l_receiptdate)
        GROUP BY o_orderpriority
        ORDER BY o_orderpriority;

    Description:
        TPC-H Q4 — counts orders per priority in a date range where at least
        one lineitem was shipped late (commitdate < receiptdate).

        Hot-path runs entirely on GPU via two fused CUDA kernel passes:
          Pass 1 (lineitem, ~60 M rows): scans l_commitdate / l_receiptdate;
            marks qualifying orderkeys in a direct-address unsigned-int flag
            array using atomicOr (avoids hash-table overhead).
          Pass 2 (orders, ~15 M rows): filters by date range, checks the flag
            array (EXISTS), and accumulates per-priority counts in per-block
            shared memory (unsigned long long) — one atomicAdd to global
            memory per priority per block, not per thread.
        Both passes are fully coalesced and memory-bandwidth-bound on HBM3.

        cuDF is used only for categorical encoding of o_orderpriority strings
        (tiny metadata operation) and final result assembly.

    Params:
        tables   (dict): must contain 'orders' and 'lineitem' cudf.DataFrames.
        date_lo  (str):  inclusive lower bound for o_orderdate
                         (default '1993-07-01').
        date_hi  (str):  exclusive upper bound for o_orderdate
                         (default '1993-10-01').

    Returns:
        cudf.DataFrame with columns ['o_orderpriority', 'order_count'],
        sorted ascending by o_orderpriority.
    """
    df_orders   = tables["orders"]
    df_lineitem = tables["lineitem"]

    date_lo_days: int = int(pd.to_datetime(date_lo).timestamp() // 86400)
    date_hi_days: int = int(pd.to_datetime(date_hi).timestamp() // 86400)

    # --- categorical encoding for o_orderpriority (cuDF, small metadata) ---
    priority_cat        = df_orders["o_orderpriority"].astype("category")
    priority_codes      = priority_cat.cat.codes       # int-coded cupy array
    priority_categories = priority_cat.cat.categories.to_pandas().tolist()
    num_priorities: int = len(priority_categories)

    # --- convert columns to GPU tensors (int32 epoch-day dates) ---
    # lineitem tensors
    l_orderkey_t: torch.Tensor = torch.as_tensor(
        df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64)
    l_commitdate_t: torch.Tensor = torch.as_tensor(
        (df_lineitem["l_commitdate"].astype("int64") // 86400)
        .astype("int32").to_cupy(), dtype=torch.int32)
    l_receiptdate_t: torch.Tensor = torch.as_tensor(
        (df_lineitem["l_receiptdate"].astype("int64") // 86400)
        .astype("int32").to_cupy(), dtype=torch.int32)

    # orders tensors
    o_orderkey_t: torch.Tensor = torch.as_tensor(
        df_orders["o_orderkey"].to_cupy(), dtype=torch.int64)
    o_orderdate_t: torch.Tensor = torch.as_tensor(
        (df_orders["o_orderdate"].astype("int64") // 86400)
        .astype("int32").to_cupy(), dtype=torch.int32)
    o_priority_codes_t: torch.Tensor = torch.as_tensor(
        priority_codes.to_cupy(), dtype=torch.int32)

    # max orderkey for direct-address flag array
    # TPC-H: orderkeys are 1-based dense; max ~ 6 * |orders|
    max_orderkey: int = int(o_orderkey_t.max().item())

    # --- fused CUDA: pass 1 (build flags) + pass 2 (count by priority) ---
    counts_t: torch.Tensor = _EXT.q4_launcher(
        l_orderkey_t,
        l_commitdate_t,
        l_receiptdate_t,
        o_orderkey_t,
        o_orderdate_t,
        o_priority_codes_t,
        max_orderkey,
        date_lo_days,
        date_hi_days,
        num_priorities,
    )  # shape [num_priorities], int64, on CUDA

    # --- assemble result ---
    counts_host: list = counts_t.cpu().tolist()
    rows_priority: list = []
    rows_count:    list = []
    for code, cnt in enumerate(counts_host):
        if cnt > 0:
            rows_priority.append(priority_categories[code])
            rows_count.append(int(cnt))

    result = cudf.DataFrame({
        "o_orderpriority": cudf.Series(rows_priority, dtype="object"),
        "order_count":     cudf.Series(rows_count,    dtype="int64"),
    })
    result = result.sort_values("o_orderpriority").reset_index(drop=True)
    return result
