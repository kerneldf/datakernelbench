import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

# ---------------------------------------------------------------------------
# CUDA source: fused filter + hash-set build + EXISTS join + bincount
# ---------------------------------------------------------------------------
# Strategy (memory-bound):
#   Pass 1: lineitem scan  — filter commitdate < receiptdate, build a boolean
#            lookup array indexed by l_orderkey (open-addressing hash set).
#   Pass 2: orders scan    — filter by date range, check EXISTS in hash set,
#            atomicAdd per priority bucket.
# Both passes are fused (one kernel each), coalesced, block-shared-memory
# reduce before the single atomicAdd per block (per bucket for pass 2).
# ---------------------------------------------------------------------------

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define BLOCK_SIZE 1024

// ---------------------------------------------------------------------------
// Pass 1: mark orderkeys that have at least one commitdate < receiptdate
// Output: boolean uint8 array indexed by orderkey value (size = max_key+1)
// We use a simple direct-address table (orderkeys are dense 1..max_key).
// ---------------------------------------------------------------------------
__global__ void build_qualifying_keys(
    const int64_t* __restrict__ l_orderkey,
    const int32_t* __restrict__ l_commitdate,
    const int32_t* __restrict__ l_receiptdate,
    uint8_t*       __restrict__ key_flags,   // out: 1 if key qualifies
    int64_t n_lineitem
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_lineitem) return;
    if (l_commitdate[idx] < l_receiptdate[idx]) {
        // direct address; orderkeys are 1-based, array sized max_key+1
        atomicOr(&key_flags[l_orderkey[idx]], (uint8_t)1);
    }
}

// ---------------------------------------------------------------------------
// Pass 2: filter orders by date range, check EXISTS, per-priority count.
// Uses shared-memory per-bucket accumulation then one atomicAdd per bucket.
// num_priorities is expected to be small (5 for TPC-H).
// ---------------------------------------------------------------------------
__global__ void count_orders_by_priority(
    const int64_t* __restrict__ o_orderkey,
    const int32_t* __restrict__ o_orderdate,
    const int32_t* __restrict__ o_priority_code,
    const uint8_t* __restrict__ key_flags,
    int32_t date_lo,
    int32_t date_hi,
    int32_t num_priorities,
    int64_t* __restrict__ counts,   // out: [num_priorities]
    int64_t n_orders
) {
    // shared accumulator per priority (max 32 priorities is more than enough)
    extern __shared__ int64_t sh_counts[];
    // initialise shared mem
    for (int p = threadIdx.x; p < num_priorities; p += blockDim.x)
        sh_counts[p] = 0LL;
    __syncthreads();

    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_orders) {
        int32_t od = o_orderdate[idx];
        if (od >= date_lo && od < date_hi) {
            int64_t ok = o_orderkey[idx];
            if (key_flags[ok]) {
                int32_t pri = o_priority_code[idx];
                atomicAdd(&sh_counts[pri], (int64_t)1);
            }
        }
    }
    __syncthreads();

    // thread 0 flushes shared to global
    if (threadIdx.x == 0) {
        for (int p = 0; p < num_priorities; p++) {
            if (sh_counts[p] > 0)
                atomicAdd(&counts[p], sh_counts[p]);
        }
    }
}

// ---------------------------------------------------------------------------
// Launcher: build key_flags tensor, then count orders
// Returns counts tensor [num_priorities] on CUDA
// ---------------------------------------------------------------------------
torch::Tensor q4_launcher(
    torch::Tensor l_orderkey,         // int64
    torch::Tensor l_commitdate,       // int32 days
    torch::Tensor l_receiptdate,      // int32 days
    torch::Tensor o_orderkey,         // int64
    torch::Tensor o_orderdate,        // int32 days
    torch::Tensor o_priority_code,    // int32
    int64_t max_orderkey,
    int32_t date_lo,
    int32_t date_hi,
    int32_t num_priorities
) {
    TORCH_CHECK(l_orderkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(l_commitdate.scalar_type() == torch::kInt32);
    TORCH_CHECK(l_receiptdate.scalar_type() == torch::kInt32);
    TORCH_CHECK(o_orderkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(o_orderdate.scalar_type() == torch::kInt32);
    TORCH_CHECK(o_priority_code.scalar_type() == torch::kInt32);

    // ensure contiguous CUDA tensors
    l_orderkey     = l_orderkey.contiguous().cuda();
    l_commitdate   = l_commitdate.contiguous().cuda();
    l_receiptdate  = l_receiptdate.contiguous().cuda();
    o_orderkey     = o_orderkey.contiguous().cuda();
    o_orderdate    = o_orderdate.contiguous().cuda();
    o_priority_code= o_priority_code.contiguous().cuda();

    int64_t n_lineitem = l_orderkey.numel();
    int64_t n_orders   = o_orderkey.numel();

    // Boolean flag array: index = orderkey value (1-based, size max_key+1)
    auto key_flags = torch::zeros({max_orderkey + 1},
        torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA));

    // Pass 1: build qualifying keys
    {
        int blocks = (int)((n_lineitem + BLOCK_SIZE - 1) / BLOCK_SIZE);
        build_qualifying_keys<<<blocks, BLOCK_SIZE>>>(
            l_orderkey.data_ptr<int64_t>(),
            l_commitdate.data_ptr<int32_t>(),
            l_receiptdate.data_ptr<int32_t>(),
            key_flags.data_ptr<uint8_t>(),
            n_lineitem
        );
    }

    // Output counts per priority
    auto counts = torch::zeros({(int64_t)num_priorities},
        torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA));

    // Pass 2: count qualifying orders by priority
    {
        int blocks = (int)((n_orders + BLOCK_SIZE - 1) / BLOCK_SIZE);
        int sh_size = (int)(num_priorities * sizeof(int64_t));
        count_orders_by_priority<<<blocks, BLOCK_SIZE, sh_size>>>(
            o_orderkey.data_ptr<int64_t>(),
            o_orderdate.data_ptr<int32_t>(),
            o_priority_code.data_ptr<int32_t>(),
            key_flags.data_ptr<uint8_t>(),
            date_lo, date_hi, num_priorities,
            counts.data_ptr<int64_t>(),
            n_orders
        );
    }

    return counts;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q4_launcher", &q4_launcher,
          "TPC-H Q4: fused EXISTS-join + priority bincount (CUDA)");
}
'''


def _load_cuda():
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

        Hot-path runs entirely on GPU via two fused CUDA passes:
          Pass 1 (lineitem, ~60 M rows): one kernel scans l_commitdate /
            l_receiptdate and marks qualifying orderkeys in a direct-address
            boolean array (zero extra memory for a hash table).
          Pass 2 (orders, ~15 M rows): one kernel filters by date range,
            checks the flag array (EXISTS), and accumulates per-priority
            counts in shared memory — one atomicAdd per priority per block.
        Both passes are coalesced and memory-bandwidth-bound; shared-memory
        reduction avoids per-thread global atomics.

        cuDF is used only for categorical encoding of o_orderpriority strings
        (small metadata) and final result assembly.

    Params:
        tables   (dict): must contain 'orders' and 'lineitem' cudf.DataFrames.
        date_lo  (str):  inclusive lower bound for o_orderdate (default '1993-07-01').
        date_hi  (str):  exclusive upper bound for o_orderdate (default '1993-10-01').
    """
    df_orders   = tables["orders"]
    df_lineitem = tables["lineitem"]

    date_lo_days = int(pd.to_datetime(date_lo).timestamp() // 86400)
    date_hi_days = int(pd.to_datetime(date_hi).timestamp() // 86400)

    # --- categorical encoding for o_orderpriority (cuDF, small metadata) ---
    priority_cat       = df_orders["o_orderpriority"].astype("category")
    priority_codes     = priority_cat.cat.codes          # int16/int8 cupy array
    priority_categories = priority_cat.cat.categories.to_pandas().tolist()
    num_priorities     = len(priority_categories)

    # --- convert columns to GPU tensors ---
    # lineitem
    l_orderkey_t = torch.as_tensor(
        df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64)
    l_commitdate_t = torch.as_tensor(
        (df_lineitem["l_commitdate"].astype("int64") // 86400)
        .astype("int32").to_cupy(), dtype=torch.int32)
    l_receiptdate_t = torch.as_tensor(
        (df_lineitem["l_receiptdate"].astype("int64") // 86400)
        .astype("int32").to_cupy(), dtype=torch.int32)

    # orders
    o_orderkey_t = torch.as_tensor(
        df_orders["o_orderkey"].to_cupy(), dtype=torch.int64)
    o_orderdate_t = torch.as_tensor(
        (df_orders["o_orderdate"].astype("int64") // 86400)
        .astype("int32").to_cupy(), dtype=torch.int32)
    o_priority_codes_t = torch.as_tensor(
        priority_codes.to_cupy(), dtype=torch.int32)

    # max orderkey for direct-address flag array (TPC-H: 1-based, ~6*N_ORDERS)
    max_orderkey = int(o_orderkey_t.max().item())

    # --- fused CUDA: pass 1 (build flags) + pass 2 (count by priority) ---
    counts_t = _EXT.q4_launcher(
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
    # map back: index = category code, value = count
    counts_host = counts_t.cpu().tolist()
    # keep only non-zero (consistent with reference)
    rows_priority = []
    rows_count    = []
    for code, cnt in enumerate(counts_host):
        if cnt > 0:
            rows_priority.append(priority_categories[code])
            rows_count.append(cnt)

    result = cudf.DataFrame({
        "o_orderpriority": cudf.Series(rows_priority, dtype="object"),
        "order_count":     cudf.Series(rows_count,    dtype="int64"),
    })
    result = result.sort_values("o_orderpriority").reset_index(drop=True)
    return result
