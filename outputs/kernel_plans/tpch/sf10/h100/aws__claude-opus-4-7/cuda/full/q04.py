import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 256

// Kernel 1: build a boolean "exists" array indexed by orderkey.
// For each lineitem row where commitdate < receiptdate, mark exists[l_orderkey - min_key] = 1.
// orderkeys in TPC-H orders are sparse (every 4th integer), but we'll allocate a dense bitmap
// over [min_key, max_key]. We use uint8_t to avoid races (idempotent writes).
__global__ void mark_exists_kernel(
    const int64_t* __restrict__ l_orderkey,
    const int32_t* __restrict__ l_commitdate,
    const int32_t* __restrict__ l_receiptdate,
    uint8_t* __restrict__ exists_map,
    int64_t min_key,
    int64_t max_key,
    int64_t n_line
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_line) return;
    int32_t cd = l_commitdate[idx];
    int32_t rd = l_receiptdate[idx];
    if (cd < rd) {
        int64_t k = l_orderkey[idx];
        if (k >= min_key && k <= max_key) {
            exists_map[k - min_key] = 1;
        }
    }
}

// Kernel 2: per orders row, apply date filter + lookup exists_map; if both pass, atomically
// increment counts[priority_code]. Number of priorities is small (5 in TPC-H).
__global__ void count_orders_kernel(
    const int64_t* __restrict__ o_orderkey,
    const int32_t* __restrict__ o_orderdate,
    const int32_t* __restrict__ o_priority,
    const uint8_t* __restrict__ exists_map,
    int64_t* __restrict__ counts,
    int64_t min_key,
    int64_t max_key,
    int32_t date_lo,
    int32_t date_hi,
    int32_t num_priorities,
    int64_t n_orders
) {
    extern __shared__ int64_t s_counts[];
    // init shared counts
    for (int i = threadIdx.x; i < num_priorities; i += blockDim.x) {
        s_counts[i] = 0;
    }
    __syncthreads();

    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_orders) {
        int32_t od = o_orderdate[idx];
        if (od >= date_lo && od < date_hi) {
            int64_t k = o_orderkey[idx];
            if (k >= min_key && k <= max_key) {
                if (exists_map[k - min_key]) {
                    int32_t p = o_priority[idx];
                    if (p >= 0 && p < num_priorities) {
                        atomicAdd((unsigned long long*)&s_counts[p], (unsigned long long)1);
                    }
                }
            }
        }
    }
    __syncthreads();

    // flush shared to global
    for (int i = threadIdx.x; i < num_priorities; i += blockDim.x) {
        int64_t v = s_counts[i];
        if (v != 0) {
            atomicAdd((unsigned long long*)&counts[i], (unsigned long long)v);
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
    int64_t min_key,
    int64_t max_key,
    int32_t date_lo,
    int32_t date_hi,
    int32_t num_priorities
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

    int64_t n_orders = o_orderkey.numel();
    int64_t n_line = l_orderkey.numel();
    int64_t range = max_key - min_key + 1;

    auto u8_opts = torch::TensorOptions().dtype(torch::kUInt8).device(o_orderkey.device());
    auto exists_map = torch::zeros({range}, u8_opts);

    auto i64_opts = torch::TensorOptions().dtype(torch::kInt64).device(o_orderkey.device());
    auto counts = torch::zeros({num_priorities}, i64_opts);

    if (n_line > 0) {
        int blocks = (int)((n_line + BLOCK_SIZE - 1) / BLOCK_SIZE);
        mark_exists_kernel<<<blocks, BLOCK_SIZE>>>(
            l_orderkey.data_ptr<int64_t>(),
            l_commitdate.data_ptr<int32_t>(),
            l_receiptdate.data_ptr<int32_t>(),
            exists_map.data_ptr<uint8_t>(),
            min_key, max_key, n_line
        );
    }

    if (n_orders > 0) {
        int blocks = (int)((n_orders + BLOCK_SIZE - 1) / BLOCK_SIZE);
        size_t shmem = (size_t)num_priorities * sizeof(int64_t);
        count_orders_kernel<<<blocks, BLOCK_SIZE, shmem>>>(
            o_orderkey.data_ptr<int64_t>(),
            o_orderdate.data_ptr<int32_t>(),
            o_priority.data_ptr<int32_t>(),
            exists_map.data_ptr<uint8_t>(),
            counts.data_ptr<int64_t>(),
            min_key, max_key, date_lo, date_hi,
            num_priorities, n_orders
        );
    }

    return counts;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q4_launcher", &q4_launcher, "TPC-H Q4 fused EXISTS+groupby (CUDA)");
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
        extra_cuda_cflags=["-O3", "-arch=sm_90", "--use_fast_math"],
        with_cuda=True,
        build_directory=build_dir,
    )


_EXT = _load_cuda()


def run_query(
    tables: dict[str, cudf.DataFrame],
    date_lo: str = "1993-07-01",
    date_hi: str = "1993-10-01",
) -> cudf.DataFrame:
    """
    SQL: SELECT o_orderpriority, count(*) AS order_count FROM orders
         WHERE o_orderdate >= CAST('1993-07-01' AS date)
           AND o_orderdate < CAST('1993-10-01' AS date)
           AND EXISTS (SELECT * FROM lineitem
                       WHERE l_orderkey = o_orderkey
                         AND l_commitdate < l_receiptdate)
         GROUP BY o_orderpriority ORDER BY o_orderpriority;

    Description: TPC-H Q4 implemented as two fused CUDA kernels.
      cuDF prep: encode o_orderpriority as categorical (small dim, 5 vals); convert
        date columns to int32 epoch days; pull tensors via to_cupy.
      Fused GPU path:
        1) mark_exists_kernel: scan lineitem; for rows with commitdate<receiptdate,
           write 1 into a dense uint8 bitmap indexed by (l_orderkey - min_key).
           This replaces torch.unique + torch.isin (which would otherwise sort 60M
           keys then binary-search 15M keys).
        2) count_orders_kernel: scan orders; apply date filter and exists_map
           lookup; increment per-priority shared counters and flush atomically
           to a 5-element global counts array.
      Both passes are single-pass over the source tables, fully memory-bound and
      coalesced. Final small counts vector is mapped back to priority strings on host.

    Params:
        date_lo (str): inclusive lower bound for o_orderdate.
        date_hi (str): exclusive upper bound for o_orderdate.
    """
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    date_lo_days = int(pd.to_datetime(date_lo).timestamp() // 86400)
    date_hi_days = int(pd.to_datetime(date_hi).timestamp() // 86400)

    # Encode priority as categorical
    priority_cat = df_orders["o_orderpriority"].astype("category")
    priority_codes = priority_cat.cat.codes
    priority_categories = priority_cat.cat.categories.to_pandas().tolist()
    num_priorities = len(priority_categories)

    o_orderkey_t = torch.as_tensor(df_orders["o_orderkey"].to_cupy(), dtype=torch.int64)
    o_orderdate_t = torch.as_tensor(
        ((df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    o_priority_t = torch.as_tensor(priority_codes.to_cupy(), dtype=torch.int32)

    l_orderkey_t = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64)
    l_commitdate_t = torch.as_tensor(
        ((df_lineitem["l_commitdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    l_receiptdate_t = torch.as_tensor(
        ((df_lineitem["l_receiptdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )

    # Compute key range across both orderkey columns (so the bitmap covers all keys
    # in lineitem; out-of-range keys would be silently dropped from the EXISTS check
    # which is correct only if they're not in orders either — so use union range).
    min_o = int(o_orderkey_t.min().item())
    max_o = int(o_orderkey_t.max().item())
    min_l = int(l_orderkey_t.min().item())
    max_l = int(l_orderkey_t.max().item())
    min_key = min(min_o, min_l)
    max_key = max(max_o, max_l)

    counts_t = _EXT.q4_launcher(
        o_orderkey_t,
        o_orderdate_t,
        o_priority_t,
        l_orderkey_t,
        l_commitdate_t,
        l_receiptdate_t,
        min_key,
        max_key,
        date_lo_days,
        date_hi_days,
        num_priorities,
    )

    counts_host = counts_t.cpu().tolist()

    out_priorities = []
    out_counts = []
    for i, c in enumerate(counts_host):
        if c > 0:
            out_priorities.append(priority_categories[i])
            out_counts.append(c)

    # Sort by priority string
    pairs = sorted(zip(out_priorities, out_counts), key=lambda x: x[0])
    sorted_pri = [p for p, _ in pairs]
    sorted_cnt = [c for _, c in pairs]

    result = cudf.DataFrame({
        "o_orderpriority": cudf.Series(sorted_pri, dtype="object"),
        "order_count": cudf.Series(sorted_cnt, dtype="int64"),
    })
    return result
