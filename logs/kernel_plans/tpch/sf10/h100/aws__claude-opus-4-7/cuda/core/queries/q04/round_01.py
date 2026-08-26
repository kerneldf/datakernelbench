import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 256

// Kernel 1: For each lineitem row, if commitdate < receiptdate, mark
// the corresponding orderkey as "has late line" in a presence array indexed
// by (orderkey - min_orderkey). Orders keys in TPC-H are dense-ish (sparse
// with stride 4 actually), so we use a bitmap sized by (max - min + 1).
__global__ void mark_late_lines_kernel(
    const int64_t* __restrict__ l_orderkey,
    const int32_t* __restrict__ l_commitdate,
    const int32_t* __restrict__ l_receiptdate,
    uint8_t* __restrict__ presence,  // 1 byte per slot; written with non-atomic store
    int64_t min_key,
    int64_t n_lines
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_lines) return;
    int32_t cd = l_commitdate[idx];
    int32_t rd = l_receiptdate[idx];
    if (cd < rd) {
        int64_t k = l_orderkey[idx] - min_key;
        // Single-byte store; multiple threads may write 1 to same slot, that's fine.
        presence[k] = (uint8_t)1;
    }
}

// Kernel 2: Filter orders by date range, look up presence, and count by priority.
// num_priorities is small (<= 8 for TPC-H), so we use shared-memory histograms.
__global__ void count_orders_kernel(
    const int64_t* __restrict__ o_orderkey,
    const int32_t* __restrict__ o_orderdate,
    const int32_t* __restrict__ o_priority,
    const uint8_t* __restrict__ presence,
    int64_t min_key,
    int64_t presence_size,
    int32_t date_lo,
    int32_t date_hi,
    int32_t num_priorities,
    int64_t* __restrict__ out_counts,
    int64_t n_orders
) {
    extern __shared__ int64_t s_counts[];
    // Init shared histogram
    for (int i = threadIdx.x; i < num_priorities; i += blockDim.x) {
        s_counts[i] = 0;
    }
    __syncthreads();

    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_orders) {
        int32_t od = o_orderdate[idx];
        if (od >= date_lo && od < date_hi) {
            int64_t k = o_orderkey[idx] - min_key;
            if (k >= 0 && k < presence_size && presence[k]) {
                int32_t p = o_priority[idx];
                if (p >= 0 && p < num_priorities) {
                    atomicAdd((unsigned long long*)&s_counts[p], (unsigned long long)1ULL);
                }
            }
        }
    }
    __syncthreads();

    // Flush shared histogram to global
    for (int i = threadIdx.x; i < num_priorities; i += blockDim.x) {
        int64_t v = s_counts[i];
        if (v != 0) {
            atomicAdd((unsigned long long*)&out_counts[i], (unsigned long long)v);
        }
    }
}

torch::Tensor q4_launcher(
    torch::Tensor o_orderkey,
    torch::Tensor o_orderdate,
    torch::Tensor o_priority,
    torch::Tensor l_orderkey,
    torch::Tensor l_commitdate,
    torch::Tensor l_receiptdate,
    int64_t date_lo,
    int64_t date_hi,
    int64_t num_priorities,
    int64_t min_key,
    int64_t max_key
) {
    TORCH_CHECK(o_orderkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(o_orderdate.scalar_type() == torch::kInt32);
    TORCH_CHECK(o_priority.scalar_type() == torch::kInt32);
    TORCH_CHECK(l_orderkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(l_commitdate.scalar_type() == torch::kInt32);
    TORCH_CHECK(l_receiptdate.scalar_type() == torch::kInt32);

    o_orderkey = o_orderkey.contiguous();
    o_orderdate = o_orderdate.contiguous();
    o_priority = o_priority.contiguous();
    l_orderkey = l_orderkey.contiguous();
    l_commitdate = l_commitdate.contiguous();
    l_receiptdate = l_receiptdate.contiguous();

    int64_t n_lines = l_orderkey.numel();
    int64_t n_orders = o_orderkey.numel();
    int64_t presence_size = max_key - min_key + 1;

    auto opts_u8 = torch::TensorOptions().dtype(torch::kUInt8).device(o_orderkey.device());
    auto presence = torch::zeros({presence_size}, opts_u8);

    auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(o_orderkey.device());
    auto out_counts = torch::zeros({num_priorities}, opts_i64);

    // Launch mark kernel
    int blocks_l = (int)((n_lines + BLOCK_SIZE - 1) / BLOCK_SIZE);
    if (blocks_l > 0) {
        mark_late_lines_kernel<<<blocks_l, BLOCK_SIZE>>>(
            l_orderkey.data_ptr<int64_t>(),
            l_commitdate.data_ptr<int32_t>(),
            l_receiptdate.data_ptr<int32_t>(),
            presence.data_ptr<uint8_t>(),
            min_key,
            n_lines
        );
    }

    // Launch count kernel
    int blocks_o = (int)((n_orders + BLOCK_SIZE - 1) / BLOCK_SIZE);
    if (blocks_o > 0) {
        size_t shmem = num_priorities * sizeof(int64_t);
        count_orders_kernel<<<blocks_o, BLOCK_SIZE, shmem>>>(
            o_orderkey.data_ptr<int64_t>(),
            o_orderdate.data_ptr<int32_t>(),
            o_priority.data_ptr<int32_t>(),
            presence.data_ptr<uint8_t>(),
            min_key,
            presence_size,
            (int32_t)date_lo,
            (int32_t)date_hi,
            (int32_t)num_priorities,
            out_counts.data_ptr<int64_t>(),
            n_orders
        );
    }

    return out_counts;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q4_launcher", &q4_launcher, "TPC-H Q4 fused (CUDA)");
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
    Fused TPC-H Q4 hot path on CUDA.
    Pass 1 (mark_late_lines_kernel): for each lineitem row with l_commitdate<l_receiptdate,
        set presence[orderkey - min_key] = 1 (no atomics; idempotent byte stores).
    Pass 2 (count_orders_kernel): filter orders by date, gather presence bit, and
        increment a shared-memory per-priority histogram, with one atomicAdd-per-block
        flush to global. This avoids the reference's torch.unique + isin + bincount
        (multi-kernel + sort + materialized intermediate buffers).
    Memory-bound: replaces ~5+ HBM passes with 2 fused passes; presence bitmap is the
    only intermediate.
    """
    device = o_orderkey.device

    if o_orderkey.numel() == 0:
        priority_ids = torch.arange(num_priorities, device=device, dtype=torch.int64)
        counts = torch.zeros(num_priorities, device=device, dtype=torch.int64)
        nz = counts > 0
        return priority_ids[nz], counts[nz]

    # Compute key range on GPU (cheap reductions)
    min_key = int(torch.min(o_orderkey).item())
    max_key = int(torch.max(o_orderkey).item())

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
        min_key,
        max_key,
    )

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
