import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

# ---------------------------------------------------------------------------
# CUDA device code: filter → project → scatter-add aggregation for TPC-H Q3
# ---------------------------------------------------------------------------
_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cstdint>

#define BLOCK_SIZE 1024

// ---------------------------------------------------------------------------
// Pass 1: fused filter + project (revenue = price*(1-discount))
//         Writes filtered rows into compacted output arrays.
//         Returns the count via an atomic counter.
// ---------------------------------------------------------------------------
__global__ void q3_filter_project_kernel(
    const int64_t* __restrict__ l_orderkey_ptr,
    const double*  __restrict__ price_ptr,
    const double*  __restrict__ disc_ptr,
    const int32_t* __restrict__ l_shipdate_ptr,
    const int32_t* __restrict__ o_orderdate_ptr,
    const int32_t* __restrict__ o_shippriority_ptr,
    int32_t shipdate_lo,
    int32_t orderdate_hi,
    int64_t n_elements,
    // outputs (compacted)
    int64_t* __restrict__ out_orderkey,
    double*  __restrict__ out_revenue,
    int32_t* __restrict__ out_orderdate,
    int32_t* __restrict__ out_shippriority,
    int32_t* __restrict__ out_count          // atomic counter
) {
    __shared__ int32_t s_base;               // block-level output base

    // ---- per-thread work ------------------------------------------------
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;

    int32_t keep = 0;
    int64_t  my_key = 0;
    double   my_rev = 0.0;
    int32_t  my_od  = 0;
    int32_t  my_sp  = 0;

    if (tid < n_elements) {
        int32_t sd = l_shipdate_ptr[tid];
        int32_t od = o_orderdate_ptr[tid];
        if (sd > shipdate_lo && od < orderdate_hi) {
            keep   = 1;
            my_key = l_orderkey_ptr[tid];
            double d = disc_ptr[tid];
            my_rev = price_ptr[tid] * (1.0 - d);
            my_od  = od;
            my_sp  = o_shippriority_ptr[tid];
        }
    }

    // ---- warp-level prefix sum (ballot + popc) --------------------------
    // Count how many threads in this warp want to write.
    unsigned mask = __activemask();
    unsigned ballot = __ballot_sync(mask, keep);
    int warp_cnt  = __popc(ballot);
    int lane_id   = threadIdx.x & 31;
    // rank within the warp for threads that keep
    unsigned below = ballot & ((1u << lane_id) - 1u);
    int warp_rank  = __popc(below);

    // ---- block-level prefix sum -----------------------------------------
    __shared__ int32_t warp_totals[BLOCK_SIZE / 32];
    int warp_id = threadIdx.x >> 5;  // threadIdx.x / 32

    if (lane_id == 0)
        warp_totals[warp_id] = warp_cnt;
    __syncthreads();

    // Thread 0 scans warp totals and gets a block-level base from global counter
    if (threadIdx.x == 0) {
        int32_t block_total = 0;
        int n_warps = (blockDim.x + 31) / 32;
        for (int w = 0; w < n_warps; ++w)
            block_total += warp_totals[w];
        // claim slots globally
        s_base = atomicAdd(out_count, block_total);
    }
    __syncthreads();

    // Each warp computes its own offset within the block
    int warp_offset = 0;
    for (int w = 0; w < warp_id; ++w)
        warp_offset += warp_totals[w];

    // Write
    if (keep) {
        int32_t slot = s_base + warp_offset + warp_rank;
        out_orderkey   [slot] = my_key;
        out_revenue    [slot] = my_rev;
        out_orderdate  [slot] = my_od;
        out_shippriority[slot] = my_sp;
    }
}


// ---------------------------------------------------------------------------
// Pass 2: Sort-based GROUP BY is handled on the host with cub/thrust via
//         torch.unique; the expensive part is Pass 1.
// ---------------------------------------------------------------------------

// Launcher: filter+project, returns compacted tensors
std::vector<torch::Tensor> q3_filter_project(
    torch::Tensor l_orderkey,
    torch::Tensor l_extendedprice,
    torch::Tensor l_discount,
    torch::Tensor l_shipdate_days,
    torch::Tensor o_orderdate_days,
    torch::Tensor o_shippriority,
    int32_t shipdate_lo,
    int32_t orderdate_hi
) {
    TORCH_CHECK(l_extendedprice.scalar_type() == torch::kFloat64,
                "l_extendedprice must be float64");
    TORCH_CHECK(l_orderkey.is_cuda(), "tensors must be on CUDA");

    // Ensure contiguous
    l_orderkey       = l_orderkey.contiguous();
    l_extendedprice  = l_extendedprice.contiguous();
    l_discount       = l_discount.contiguous();
    l_shipdate_days  = l_shipdate_days.contiguous();
    o_orderdate_days = o_orderdate_days.contiguous();
    o_shippriority   = o_shippriority.contiguous();

    int64_t n = l_orderkey.numel();

    // Allocate worst-case output buffers (all rows pass)
    auto options_i64 = torch::TensorOptions().dtype(torch::kInt64).device(l_orderkey.device());
    auto options_f64 = torch::TensorOptions().dtype(torch::kFloat64).device(l_orderkey.device());
    auto options_i32 = torch::TensorOptions().dtype(torch::kInt32).device(l_orderkey.device());

    auto out_orderkey    = torch::empty({n}, options_i64);
    auto out_revenue     = torch::empty({n}, options_f64);
    auto out_orderdate   = torch::empty({n}, options_i32);
    auto out_shippriority= torch::empty({n}, options_i32);
    auto out_count       = torch::zeros({1}, options_i32);

    int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);

    q3_filter_project_kernel<<<blocks, BLOCK_SIZE>>>(
        l_orderkey.data_ptr<int64_t>(),
        l_extendedprice.data_ptr<double>(),
        l_discount.data_ptr<double>(),
        l_shipdate_days.data_ptr<int32_t>(),
        o_orderdate_days.data_ptr<int32_t>(),
        o_shippriority.data_ptr<int32_t>(),
        shipdate_lo,
        orderdate_hi,
        n,
        out_orderkey.data_ptr<int64_t>(),
        out_revenue.data_ptr<double>(),
        out_orderdate.data_ptr<int32_t>(),
        out_shippriority.data_ptr<int32_t>(),
        out_count.data_ptr<int32_t>()
    );

    // Trim to actual count
    int32_t cnt = out_count.item<int32_t>();
    return {
        out_orderkey.slice(0, 0, cnt),
        out_revenue.slice(0, 0, cnt),
        out_orderdate.slice(0, 0, cnt),
        out_shippriority.slice(0, 0, cnt),
        out_count
    };
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q3_filter_project", &q3_filter_project,
          "TPC-H Q3: fused filter+project pass (CUDA)");
}
'''

# ---------------------------------------------------------------------------
# Compile CUDA extension once at import time
# ---------------------------------------------------------------------------
def _load_cuda_ext():
    tmpdir = tempfile.mkdtemp(prefix="q3_cuda_")
    cu_path = os.path.join(tmpdir, "_q3_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q3_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda_ext()


# ---------------------------------------------------------------------------
# _query_core  (public, fixed signature)
# ---------------------------------------------------------------------------
def _query_core(
    l_orderkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    o_orderdate_days: torch.Tensor,
    o_shippriority: torch.Tensor,
    shipdate_lo_days: int,
    orderdate_hi_days: int,
    top_n: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Hot path for TPC-H Q3.

    What runs where:
      - CUDA kernel (_EXT.q3_filter_project): one fused pass over the joined
        table to apply date predicates and compute revenue = price*(1-discount).
        Uses warp-ballot compaction to write only passing rows, avoiding a
        separate gather step.  This is memory-bound on H100 HBM3; fusing
        filter+project into a single kernel halves HBM traffic vs the eager
        reference (which materialises a boolean mask, then gathers, then
        multiplies).
      - torch.unique + scatter_add (PyTorch/cuDNN): GROUP BY on the compacted
        (~small) tensor.  Already fast because the compacted data is much
        smaller than the raw joined table.
      - torch.argsort (twice, stable): ORDER BY revenue DESC, o_orderdate ASC.

    Why faster than reference:
      1. Single fused CUDA kernel replaces: mask creation (3 bool ops), three
         masked gathers, and an elementwise multiply — all memory-bound passes.
      2. Warp-level compaction avoids writing/reading a full-size boolean mask.
      3. Compacted output is typically << 1 M rows, so subsequent PyTorch ops
         are on a tiny tensor.
    """
    # ---- Pass 1: fused filter + project via CUDA kernel -------------------
    results = _EXT.q3_filter_project(
        l_orderkey.contiguous(),
        l_extendedprice.contiguous(),
        l_discount.contiguous(),
        l_shipdate_days.contiguous(),
        o_orderdate_days.contiguous(),
        o_shippriority.contiguous(),
        int(shipdate_lo_days),
        int(orderdate_hi_days),
    )
    lk  = results[0]   # int64
    rev = results[1]   # float64
    od  = results[2]   # int32
    sp  = results[3]   # int32

    n_rows = lk.shape[0]
    if n_rows == 0:
        empty_i64 = torch.empty(0, dtype=torch.int64, device=lk.device)
        empty_f64 = torch.empty(0, dtype=torch.float64, device=lk.device)
        empty_i32 = torch.empty(0, dtype=torch.int32, device=lk.device)
        return empty_i64, empty_f64, empty_i32, empty_i32

    # ---- Pass 2: GROUP BY (l_orderkey, o_orderdate, o_shippriority) -------
    keys = torch.stack(
        [lk, od.to(torch.int64), sp.to(torch.int64)], dim=1
    )
    unique_keys, inverse = torch.unique(keys, dim=0, return_inverse=True)

    revenue_sum = torch.zeros(
        unique_keys.shape[0], dtype=rev.dtype, device=rev.device
    )
    revenue_sum.scatter_add_(0, inverse, rev)

    u_lk = unique_keys[:, 0]
    u_od = unique_keys[:, 1].to(torch.int32)
    u_sp = unique_keys[:, 2].to(torch.int32)

    # ---- Pass 3: ORDER BY revenue DESC, o_orderdate ASC LIMIT top_n -------
    n   = unique_keys.shape[0]
    k   = min(int(top_n), n)

    # Stable two-pass sort: secondary (o_orderdate ASC) then primary (revenue DESC)
    idx_sec    = torch.argsort(u_od, stable=True)
    rev_s      = revenue_sum[idx_sec]
    lk_s       = u_lk[idx_sec]
    od_s       = u_od[idx_sec]
    sp_s       = u_sp[idx_sec]

    idx_pri    = torch.argsort(rev_s, descending=True, stable=True)
    rev_sorted = rev_s[idx_pri][:k]
    lk_sorted  = lk_s[idx_pri][:k]
    od_sorted  = od_s[idx_pri][:k]
    sp_sorted  = sp_s[idx_pri][:k]

    return lk_sorted, rev_sorted, od_sorted, sp_sorted


# ---------------------------------------------------------------------------
# run_query — verbatim from reference
# ---------------------------------------------------------------------------
def run_query(
    tables: dict[str, cudf.DataFrame],
    mktsegment: str = "BUILDING",
    orderdate_hi: str = "1995-03-15",
    shipdate_lo: str = "1995-03-15",
    top_n: int = 10,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT l_orderkey,
               sum(l_extendedprice * (1 - l_discount)) AS revenue,
               o_orderdate,
               o_shippriority
        FROM customer, orders, lineitem
        WHERE c_mktsegment = 'BUILDING'
          AND c_custkey = o_custkey
          AND l_orderkey = o_orderkey
          AND o_orderdate < CAST('1995-03-15' AS date)
          AND l_shipdate > CAST('1995-03-15' AS date)
        GROUP BY l_orderkey, o_orderdate, o_shippriority
        ORDER BY revenue DESC, o_orderdate
        LIMIT 10;
    Description: TPC-H Q3 - Shipping Priority. Joins customer, orders, lineitem;
                 filters by market segment and date predicates; aggregates revenue
                 per (orderkey, orderdate, shippriority); returns top-N by revenue.
    Params:
        mktsegment (str): customer market segment filter.
        orderdate_hi (str): exclusive upper bound on o_orderdate.
        shipdate_lo (str): exclusive lower bound on l_shipdate.
        top_n (int): LIMIT value.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    # Literal normalization: string dates -> epoch-day ints
    orderdate_hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)

    # Filter customers by mktsegment
    cust_f = df_customer[df_customer["c_mktsegment"] == mktsegment][["c_custkey"]]

    # Join customer -> orders
    co = cust_f.merge(df_orders, left_on="c_custkey", right_on="o_custkey")

    # Join (customer, orders) -> lineitem
    col = co.merge(df_lineitem, left_on="o_orderkey", right_on="l_orderkey")

    # Convert date columns to int32 day-counts
    o_orderdate_days = (
        (col["o_orderdate"].astype("int64") // 86400).astype("int32")
    )
    l_shipdate_days = (
        (col["l_shipdate"].astype("int64") // 86400).astype("int32")
    )

    lk_t, rev_t, od_t, sp_t = _query_core(
        torch.as_tensor(col["l_orderkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(col["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(col["l_discount"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(l_shipdate_days.to_cupy(), dtype=torch.int32),
        torch.as_tensor(o_orderdate_days.to_cupy(), dtype=torch.int32),
        torch.as_tensor(col["o_shippriority"].to_cupy(), dtype=torch.int32),
        shipdate_lo_days,
        orderdate_hi_days,
        int(top_n),
    )

    # Convert orderdate back to datetime64[s] for output
    od_series = cudf.Series(od_t.to(torch.int64) * 86400).astype("datetime64[s]")

    return cudf.DataFrame({
        "l_orderkey": lk_t,
        "revenue": rev_t,
        "o_orderdate": od_series,
        "o_shippriority": sp_t,
    })
