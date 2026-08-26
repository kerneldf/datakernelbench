import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define BLOCK_SIZE 1024

// Use unsigned long long for atomicAdd (CUDA supports atomicAdd on unsigned long long)
// We accumulate counts as unsigned long long and cast to int64 at the end.

__global__ void q12_kernel_v2(
    const int32_t* __restrict__ commit_days,
    const int32_t* __restrict__ receipt_days,
    const int32_t* __restrict__ ship_days,
    const int32_t* __restrict__ shipmode_code,  // 0=shipmode1(MAIL), 1=shipmode2(SHIP)
    const int32_t* __restrict__ priority_high,  // 1=high priority, 0=low
    int32_t receipt_lo,
    int32_t receipt_hi,
    unsigned long long* __restrict__ out_counts, // [high_0, low_0, high_1, low_1]
    int64_t n_elements
) {
    // 4 shared counters: [high_mail, low_mail, high_ship, low_ship]
    __shared__ unsigned long long block_counts[4];
    if (threadIdx.x < 4) block_counts[threadIdx.x] = 0ULL;
    __syncthreads();

    // Persistent-thread style: each thread handles multiple rows
    int64_t base = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;

    // Per-thread local accumulators to reduce shared-memory atomics
    unsigned long long local_counts[4] = {0ULL, 0ULL, 0ULL, 0ULL};

    for (int64_t idx = base; idx < n_elements; idx += stride) {
        int32_t cd = commit_days[idx];
        int32_t rd = receipt_days[idx];
        int32_t sd = ship_days[idx];

        bool keep = (cd < rd) && (sd < cd) && (rd >= receipt_lo) && (rd < receipt_hi);

        if (keep) {
            int32_t smode = shipmode_code[idx]; // 0 or 1
            int32_t ph    = priority_high[idx]; // 1 or 0
            // bucket layout: smode*2 + (1-ph)
            // high_mail=0, low_mail=1, high_ship=2, low_ship=3
            int bucket = smode * 2 + (1 - ph);
            local_counts[bucket]++;
        }
    }

    // Flush local accumulators to shared memory
    for (int b = 0; b < 4; b++) {
        if (local_counts[b] > 0ULL)
            atomicAdd(&block_counts[b], local_counts[b]);
    }
    __syncthreads();

    // One atomicAdd per block per counter to global memory
    if (threadIdx.x < 4) {
        if (block_counts[threadIdx.x] > 0ULL)
            atomicAdd(&out_counts[threadIdx.x], block_counts[threadIdx.x]);
    }
}

std::vector<int64_t> q12_launcher(
    torch::Tensor commit_days,
    torch::Tensor receipt_days,
    torch::Tensor ship_days,
    torch::Tensor shipmode_code,
    torch::Tensor priority_high,
    int32_t receipt_lo,
    int32_t receipt_hi
) {
    TORCH_CHECK(commit_days.scalar_type()  == torch::kInt32, "commit_days must be int32");
    TORCH_CHECK(receipt_days.scalar_type() == torch::kInt32, "receipt_days must be int32");
    TORCH_CHECK(ship_days.scalar_type()    == torch::kInt32, "ship_days must be int32");
    TORCH_CHECK(shipmode_code.scalar_type()== torch::kInt32, "shipmode_code must be int32");
    TORCH_CHECK(priority_high.scalar_type()== torch::kInt32, "priority_high must be int32");

    commit_days   = commit_days.contiguous();
    receipt_days  = receipt_days.contiguous();
    ship_days     = ship_days.contiguous();
    shipmode_code = shipmode_code.contiguous();
    priority_high = priority_high.contiguous();

    if (!commit_days.is_cuda())   commit_days   = commit_days.cuda();
    if (!receipt_days.is_cuda())  receipt_days  = receipt_days.cuda();
    if (!ship_days.is_cuda())     ship_days     = ship_days.cuda();
    if (!shipmode_code.is_cuda()) shipmode_code = shipmode_code.cuda();
    if (!priority_high.is_cuda()) priority_high = priority_high.cuda();

    int64_t n = commit_days.numel();

    // Allocate output as uint64 (unsigned long long)
    auto out = torch::zeros({4}, torch::TensorOptions()
                                     .dtype(torch::kInt64)
                                     .device(commit_days.device()));

    if (n == 0) {
        auto out_cpu = out.cpu();
        auto acc = out_cpu.accessor<int64_t, 1>();
        return {acc[0], acc[1], acc[2], acc[3]};
    }

    // 132 SMs * 2 blocks/SM for H100; cap to ceil(n/BLOCK_SIZE)
    int num_sms       = 132;
    int blocks_per_sm = 2;
    int64_t num_blocks = (int64_t)num_sms * blocks_per_sm;
    int64_t min_blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    if (num_blocks > min_blocks) num_blocks = min_blocks;
    if (num_blocks < 1) num_blocks = 1;

    q12_kernel_v2<<<(int)num_blocks, BLOCK_SIZE>>>(
        commit_days.data_ptr<int32_t>(),
        receipt_days.data_ptr<int32_t>(),
        ship_days.data_ptr<int32_t>(),
        shipmode_code.data_ptr<int32_t>(),
        priority_high.data_ptr<int32_t>(),
        receipt_lo,
        receipt_hi,
        // reinterpret int64 storage as unsigned long long — same bit width
        reinterpret_cast<unsigned long long*>(out.data_ptr<int64_t>()),
        n
    );

    cudaDeviceSynchronize();

    auto out_cpu = out.cpu();
    auto acc = out_cpu.accessor<int64_t, 1>();
    return {acc[0], acc[1], acc[2], acc[3]};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q12_launcher", &q12_launcher,
          "TPC-H Q12 fused filter+count (CUDA). "
          "Returns [high_mail, low_mail, high_ship, low_ship] as int64.");
}
'''


def _load_cuda_ext():
    """Compile the CUDA extension once at import time."""
    tmpdir = tempfile.mkdtemp(prefix="q12_cuda_")
    cu_path = os.path.join(tmpdir, "_q12_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q12_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


_EXT = _load_cuda_ext()


def run_query(
    tables: dict[str, cudf.DataFrame],
    shipmode1: str = "MAIL",
    shipmode2: str = "SHIP",
    receipt_lo: str = "1994-01-01",
    receipt_hi: str = "1995-01-01",
    priority1: str = "1-URGENT",
    priority2: str = "2-HIGH",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT l_shipmode,
               SUM(CASE WHEN o_orderpriority = '1-URGENT' OR o_orderpriority = '2-HIGH'
                        THEN 1 ELSE 0 END) AS high_line_count,
               SUM(CASE WHEN o_orderpriority <> '1-URGENT' AND o_orderpriority <> '2-HIGH'
                        THEN 1 ELSE 0 END) AS low_line_count
        FROM orders, lineitem
        WHERE o_orderkey = l_orderkey
          AND l_shipmode IN ('MAIL', 'SHIP')
          AND l_commitdate < l_receiptdate
          AND l_shipdate < l_commitdate
          AND l_receiptdate >= '1994-01-01'
          AND l_receiptdate < '1995-01-01'
        GROUP BY l_shipmode
        ORDER BY l_shipmode;

    Description:
        TPC-H Q12 — counts urgent/high vs. lower-priority orders by ship mode.

        Pipeline:
          1. cuDF: pre-filter lineitem on l_shipmode to reduce join size.
          2. cuDF: hash-join with orders (slim: only o_orderkey + o_orderpriority).
          3. cuDF: encode l_shipmode (0/1) and o_orderpriority (0/1) as int32.
          4. CUDA (hot path): single fused persistent-thread kernel.
             - Each thread loops over multiple rows (stride = gridDim*blockDim).
             - Per-thread local int counters for 4 buckets (avoids shared-mem
               atomic pressure in the inner loop).
             - After the loop, one atomicAdd per non-zero local bucket to
               shared-memory block accumulators (unsigned long long to match
               CUDA atomicAdd signature).
             - Thread 0..3 flush block totals to global output (one atomicAdd
               per block per bucket).
          5. Host: copy 4 scalars to CPU, build 2-row cudf.DataFrame.

        Why faster than reference: one fused GPU pass replaces multiple cuDF
        filter+scatter_add rounds; coalesced 1D access; per-thread accumulation
        minimises atomic pressure; 264 persistent blocks saturate all 132 H100 SMs.

    Params:
        tables      : dict with 'orders' and 'lineitem' cudf.DataFrames.
        shipmode1   : first ship mode string (default 'MAIL', encoded as 0).
        shipmode2   : second ship mode string (default 'SHIP', encoded as 1).
        receipt_lo  : lower bound for l_receiptdate (inclusive), ISO date string.
        receipt_hi  : upper bound for l_receiptdate (exclusive), ISO date string.
        priority1   : first high-priority label (default '1-URGENT').
        priority2   : second high-priority label (default '2-HIGH').

    Returns:
        cudf.DataFrame with columns: l_shipmode, high_line_count, low_line_count
        sorted alphabetically by l_shipmode.
    """
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    # Convert date bounds to integer epoch days
    receipt_lo_days: int = int(pd.to_datetime(receipt_lo).timestamp() // 86400)
    receipt_hi_days: int = int(pd.to_datetime(receipt_hi).timestamp() // 86400)

    # ── cuDF: pre-filter lineitem on shipmode to reduce join size ─────────────
    li = df_lineitem[df_lineitem["l_shipmode"].isin([shipmode1, shipmode2])]

    # Only pull the columns we need from orders
    orders_slim = df_orders[["o_orderkey", "o_orderpriority"]]

    # ── cuDF: hash join ───────────────────────────────────────────────────────
    joined = li.merge(orders_slim, left_on="l_orderkey", right_on="o_orderkey", how="inner")

    # ── cuDF: encode categorical columns as int32 ────────────────────────────
    shipmode_code = (joined["l_shipmode"] == shipmode2).astype("int32")
    priority_high = (
        (joined["o_orderpriority"] == priority1) |
        (joined["o_orderpriority"] == priority2)
    ).astype("int32")

    # ── cuDF → GPU tensors (int32 epoch days) ────────────────────────────────
    def _date_to_days_tensor(series: cudf.Series) -> torch.Tensor:
        return torch.as_tensor(
            (series.astype("int64") // 86400).astype("int32").to_cupy()
        )

    commit_t: torch.Tensor  = _date_to_days_tensor(joined["l_commitdate"])
    receipt_t: torch.Tensor = _date_to_days_tensor(joined["l_receiptdate"])
    ship_t: torch.Tensor    = _date_to_days_tensor(joined["l_shipdate"])
    shipmode_t: torch.Tensor = torch.as_tensor(shipmode_code.to_cupy(), dtype=torch.int32)
    priority_t: torch.Tensor = torch.as_tensor(priority_high.to_cupy(), dtype=torch.int32)

    # ── CUDA hot path: fused filter + group count ─────────────────────────────
    # Returns [high_mail, low_mail, high_ship, low_ship]
    counts: list[int] = _EXT.q12_launcher(
        commit_t,
        receipt_t,
        ship_t,
        shipmode_t,
        priority_t,
        receipt_lo_days,
        receipt_hi_days,
    )

    high_0, low_0, high_1, low_1 = counts[0], counts[1], counts[2], counts[3]

    # ── Assemble result ordered alphabetically by l_shipmode ─────────────────
    names     = [shipmode1, shipmode2]
    high_vals = [high_0,    high_1]
    low_vals  = [low_0,     low_1]

    ordered = sorted(range(2), key=lambda i: names[i])

    result = cudf.DataFrame({
        "l_shipmode":      [names[i]      for i in ordered],
        "high_line_count": [high_vals[i]  for i in ordered],
        "low_line_count":  [low_vals[i]   for i in ordered],
    })
    return result
