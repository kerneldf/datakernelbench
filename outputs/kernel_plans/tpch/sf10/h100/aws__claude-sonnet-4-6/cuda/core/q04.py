import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cstdint>

#define BLOCK_SIZE 1024

// Kernel 1: Mark qualifying orderkeys from lineitem where commitdate < receiptdate
// Uses atomic OR on a uint32 bitmap indexed by orderkey
__global__ void mark_qualifying_orderkeys(
    const int64_t* __restrict__ l_orderkey_ptr,
    const int32_t* __restrict__ l_commitdate_ptr,
    const int32_t* __restrict__ l_receiptdate_ptr,
    unsigned int* __restrict__ bitmap,
    int64_t n_lineitem,
    int64_t max_orderkey
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_lineitem) return;

    if (l_commitdate_ptr[idx] < l_receiptdate_ptr[idx]) {
        int64_t ok = l_orderkey_ptr[idx];
        if (ok >= 0 && ok < max_orderkey) {
            int64_t word_idx = ok / 32;
            unsigned int bit = 1u << (ok % 32);
            atomicOr(&bitmap[word_idx], bit);
        }
    }
}

// Kernel 2: Filter orders by date range AND check existence in bitmap,
// accumulate per-priority counts using unsigned int shared memory,
// then flush to global unsigned long long counts.
__global__ void count_orders_by_priority(
    const int64_t* __restrict__ o_orderkey_ptr,
    const int32_t* __restrict__ o_orderdate_ptr,
    const int32_t* __restrict__ o_priority_ptr,
    const unsigned int* __restrict__ bitmap,
    unsigned long long* __restrict__ counts,
    int64_t n_orders,
    int32_t date_lo,
    int32_t date_hi,
    int32_t num_priorities,
    int64_t max_orderkey
) {
    // shared memory: num_priorities unsigned ints per block
    extern __shared__ unsigned int shared_counts[];

    for (int i = threadIdx.x; i < num_priorities; i += blockDim.x) {
        shared_counts[i] = 0u;
    }
    __syncthreads();

    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n_orders) {
        int32_t od = o_orderdate_ptr[idx];
        if (od >= date_lo && od < date_hi) {
            int64_t ok = o_orderkey_ptr[idx];
            bool exists = false;
            if (ok >= 0 && ok < max_orderkey) {
                int64_t word_idx = ok / 32;
                unsigned int bit = 1u << (ok % 32);
                exists = (bitmap[word_idx] & bit) != 0u;
            }
            if (exists) {
                int32_t prio = o_priority_ptr[idx];
                if (prio >= 0 && prio < num_priorities) {
                    atomicAdd(&shared_counts[prio], 1u);
                }
            }
        }
    }
    __syncthreads();

    // Flush shared unsigned int counts to global unsigned long long counts
    for (int i = threadIdx.x; i < num_priorities; i += blockDim.x) {
        if (shared_counts[i] > 0u) {
            atomicAdd(&counts[i], (unsigned long long)shared_counts[i]);
        }
    }
}

// Main launcher: returns a tensor of shape [num_priorities] with int64 counts
torch::Tensor q4_launcher(
    torch::Tensor o_orderkey,
    torch::Tensor o_orderdate_days,
    torch::Tensor o_priority_codes,
    torch::Tensor l_orderkey,
    torch::Tensor l_commitdate_days,
    torch::Tensor l_receiptdate_days,
    int32_t date_lo,
    int32_t date_hi,
    int32_t num_priorities
) {
    TORCH_CHECK(o_orderkey.is_cuda(), "o_orderkey must be on CUDA");
    o_orderkey = o_orderkey.contiguous();
    o_orderdate_days = o_orderdate_days.contiguous();
    o_priority_codes = o_priority_codes.contiguous();
    l_orderkey = l_orderkey.contiguous();
    l_commitdate_days = l_commitdate_days.contiguous();
    l_receiptdate_days = l_receiptdate_days.contiguous();

    int64_t n_orders = o_orderkey.numel();
    int64_t n_lineitem = l_orderkey.numel();

    // Find max orderkey to size bitmap
    int64_t max_ok_orders = (n_orders > 0) ? o_orderkey.max().item<int64_t>() + 1 : 1;
    int64_t max_ok_lineitem = (n_lineitem > 0) ? l_orderkey.max().item<int64_t>() + 1 : 1;
    int64_t max_orderkey = (max_ok_orders > max_ok_lineitem) ? max_ok_orders : max_ok_lineitem;

    // Bitmap: one bit per orderkey, stored as unsigned int (32 bits each)
    int64_t bitmap_words = (max_orderkey + 31) / 32;
    // Use kInt32 storage for the bitmap (unsigned int = 4 bytes)
    auto bitmap_tensor = torch::zeros(
        {bitmap_words},
        torch::TensorOptions().dtype(torch::kInt32).device(o_orderkey.device())
    );
    unsigned int* bitmap_ptr = reinterpret_cast<unsigned int*>(bitmap_tensor.data_ptr<int32_t>());

    // Kernel 1: mark qualifying lineitem orderkeys
    {
        int blocks = (int)((n_lineitem + BLOCK_SIZE - 1) / BLOCK_SIZE);
        if (blocks > 0) {
            mark_qualifying_orderkeys<<<blocks, BLOCK_SIZE>>>(
                l_orderkey.data_ptr<int64_t>(),
                l_commitdate_days.data_ptr<int32_t>(),
                l_receiptdate_days.data_ptr<int32_t>(),
                bitmap_ptr,
                n_lineitem,
                max_orderkey
            );
        }
    }

    // Global counts as unsigned long long (kInt64 storage, same size)
    auto counts_ull = torch::zeros(
        {num_priorities},
        torch::TensorOptions().dtype(torch::kInt64).device(o_orderkey.device())
    );
    unsigned long long* counts_ptr = reinterpret_cast<unsigned long long*>(counts_ull.data_ptr<int64_t>());

    // Kernel 2: count orders by priority
    {
        int blocks = (int)((n_orders + BLOCK_SIZE - 1) / BLOCK_SIZE);
        if (blocks > 0) {
            size_t shared_mem = (size_t)num_priorities * sizeof(unsigned int);
            count_orders_by_priority<<<blocks, BLOCK_SIZE, shared_mem>>>(
                o_orderkey.data_ptr<int64_t>(),
                o_orderdate_days.data_ptr<int32_t>(),
                o_priority_codes.data_ptr<int32_t>(),
                bitmap_ptr,
                counts_ptr,
                n_orders,
                date_lo,
                date_hi,
                num_priorities,
                max_orderkey
            );
        }
    }

    return counts_ull;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q4_launcher", &q4_launcher, "TPC-H Q4 order count by priority (CUDA fused)");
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
        verbose=False,
    )


_EXT = _load_cuda()


def _query_core(
    o_orderkey: torch.Tensor,
    o_orderdate_days: torch.Tensor,
    o_orderpriority_codes: torch.Tensor,
    l_orderkey: torch.Tensor,
    l_commitdate_days: torch.Tensor,
    l_receiptdate_days: torch.Tensor,
    date_lo_days: int,
    date_hi_days: int,
    num_priorities: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Fused CUDA hot path for TPC-H Q4.

    What runs where:
    - GPU kernel 1 (mark_qualifying_orderkeys): scans lineitem, atomically sets bits
      in a uint32 bitmap for each orderkey where commitdate < receiptdate.
      One coalesced pass, memory-bound.
    - GPU kernel 2 (count_orders_by_priority): scans orders, filters by date range,
      checks bitmap for EXISTS, accumulates per-priority counts in shared memory
      (unsigned int to avoid int64 atomicAdd issues), then flushes to global
      unsigned long long counts via one atomicAdd per priority per block.
    - Host: reconstructs priority_ids tensor from the counts.

    Why faster than reference:
    - Two fused passes instead of: filter + unique + isin + bincount.
    - O(1) bitmap lookup replaces torch.isin (sort/hash-based, O(n log n) or O(n)).
    - No large intermediate tensors (no qualifying_l_orderkey, no unique_keys).
    - Shared-memory per-priority accumulation (unsigned int) reduces global atomic pressure.
    """
    # Ensure correct dtypes
    if o_orderdate_days.dtype != torch.int32:
        o_orderdate_days = o_orderdate_days.to(torch.int32)
    if o_orderpriority_codes.dtype != torch.int32:
        o_orderpriority_codes = o_orderpriority_codes.to(torch.int32)
    if l_commitdate_days.dtype != torch.int32:
        l_commitdate_days = l_commitdate_days.to(torch.int32)
    if l_receiptdate_days.dtype != torch.int32:
        l_receiptdate_days = l_receiptdate_days.to(torch.int32)
    if o_orderkey.dtype != torch.int64:
        o_orderkey = o_orderkey.to(torch.int64)
    if l_orderkey.dtype != torch.int64:
        l_orderkey = l_orderkey.to(torch.int64)

    counts = _EXT.q4_launcher(
        o_orderkey,
        o_orderdate_days,
        o_orderpriority_codes,
        l_orderkey,
        l_commitdate_days,
        l_receiptdate_days,
        int(date_lo_days),
        int(date_hi_days),
        int(num_priorities),
    )  # shape: [num_priorities], dtype: int64

    # Build priority_ids for non-zero counts
    priority_ids = torch.arange(num_priorities, device=counts.device, dtype=torch.int64)
    nz = counts > 0
    return priority_ids[nz], counts[nz]


def run_query(
    tables: dict[str, cudf.DataFrame],
    date_lo: str = "1993-07-01",
    date_hi: str = "1993-10-01",
) -> cudf.DataFrame:
    """
    SQL: SELECT o_orderpriority, count(*) AS order_count FROM orders WHERE o_orderdate >= CAST('1993-07-01' AS date) AND o_orderdate < CAST('1993-10-01' AS date) AND EXISTS (SELECT * FROM lineitem WHERE l_orderkey = o_orderkey AND l_commitdate < l_receiptdate) GROUP BY o_orderpriority ORDER BY o_orderpriority;
    Description: TPC-H Q4 - Counts orders per priority within a date range where at least one lineitem shipped late (commit before receipt).
    Params:
        date_lo (str): inclusive lower bound for o_orderdate.
        date_hi (str): exclusive upper bound for o_orderdate.
    """
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    date_lo_days = int(pd.to_datetime(date_lo).timestamp() // 86400)
    date_hi_days = int(pd.to_datetime(date_hi).timestamp() // 86400)

    # Encode o_orderpriority as categorical for groupby on GPU
    priority_cat = df_orders["o_orderpriority"].astype("category")
    priority_codes = priority_cat.cat.codes  # int codes
    priority_categories = priority_cat.cat.categories.to_pandas().tolist()
    num_priorities = len(priority_categories)

    o_orderkey_t = torch.as_tensor(df_orders["o_orderkey"].to_cupy(), dtype=torch.int64)
    o_orderdate_days_t = torch.as_tensor(
        ((df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    o_priority_codes_t = torch.as_tensor(priority_codes.to_cupy(), dtype=torch.int32)

    l_orderkey_t = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64)
    l_commitdate_days_t = torch.as_tensor(
        ((df_lineitem["l_commitdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    l_receiptdate_days_t = torch.as_tensor(
        ((df_lineitem["l_receiptdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )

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

    # Map codes back to priority strings and sort
    priority_ids_host = priority_ids_t.cpu().tolist()
    priority_strs = [priority_categories[i] for i in priority_ids_host]

    result = cudf.DataFrame({
        "o_orderpriority": cudf.Series(priority_strs, dtype="object"),
        "order_count": counts_t,
    })
    result = result.sort_values("o_orderpriority").reset_index(drop=True)
    return result
