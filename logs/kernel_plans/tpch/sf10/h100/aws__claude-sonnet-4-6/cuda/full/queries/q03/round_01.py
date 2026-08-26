import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

# ---------------------------------------------------------------------------
# CUDA source: fused filter + revenue projection + scatter aggregation for Q3
# ---------------------------------------------------------------------------
_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define BLOCK_SIZE 512

// ---------------------------------------------------------------------------
// Kernel 1: fused filter + revenue projection
//   Inputs:  joined table columns (post cuDF join)
//   Outputs: compacted arrays of (l_orderkey, o_orderdate_days, o_shippriority, revenue)
//            + count of kept rows
// ---------------------------------------------------------------------------
__global__ void q3_filter_project_kernel(
    const int64_t* __restrict__ l_orderkey_ptr,
    const double*  __restrict__ l_extendedprice_ptr,
    const double*  __restrict__ l_discount_ptr,
    const int32_t* __restrict__ l_shipdate_days_ptr,
    const int32_t* __restrict__ o_orderdate_days_ptr,
    const int32_t* __restrict__ o_shippriority_ptr,
    int32_t shipdate_lo,
    int32_t orderdate_hi,
    int64_t n_elements,
    // outputs (pre-allocated, size = n_elements worst case)
    int64_t* __restrict__ out_orderkey,
    double*  __restrict__ out_revenue,
    int32_t* __restrict__ out_orderdate,
    int32_t* __restrict__ out_shippriority,
    int64_t* __restrict__ out_count   // single element, atomically updated
) {
    // Two-pass approach not needed; we use shared-mem prefix sum for compaction
    // within each block, then a global atomic for the block offset.
    __shared__ int64_t  s_orderkey[BLOCK_SIZE];
    __shared__ double   s_revenue[BLOCK_SIZE];
    __shared__ int32_t  s_orderdate[BLOCK_SIZE];
    __shared__ int32_t  s_shippriority[BLOCK_SIZE];
    __shared__ int32_t  s_keep[BLOCK_SIZE];
    __shared__ int32_t  s_prefix[BLOCK_SIZE];  // exclusive prefix sum
    __shared__ int64_t  s_block_offset;

    int64_t gidx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;

    int keep = 0;
    double revenue = 0.0;
    int64_t orderkey = 0;
    int32_t orderdate = 0;
    int32_t shippriority = 0;

    if (gidx < n_elements) {
        int32_t sd = l_shipdate_days_ptr[gidx];
        int32_t od = o_orderdate_days_ptr[gidx];
        if (sd > shipdate_lo && od < orderdate_hi) {
            keep = 1;
            double price = l_extendedprice_ptr[gidx];
            double disc  = l_discount_ptr[gidx];
            revenue      = price * (1.0 - disc);
            orderkey     = l_orderkey_ptr[gidx];
            orderdate    = od;
            shippriority = o_shippriority_ptr[gidx];
        }
    }

    s_keep[tid] = keep;
    s_orderkey[tid]     = orderkey;
    s_revenue[tid]      = revenue;
    s_orderdate[tid]    = orderdate;
    s_shippriority[tid] = shippriority;
    __syncthreads();

    // Exclusive prefix sum within block (Hillis-Steele)
    s_prefix[tid] = keep;
    __syncthreads();
    for (int stride = 1; stride < BLOCK_SIZE; stride <<= 1) {
        int val = (tid >= stride) ? s_prefix[tid - stride] : 0;
        __syncthreads();
        s_prefix[tid] += val;
        __syncthreads();
    }
    // s_prefix[tid] is now inclusive; convert to exclusive
    int excl = s_prefix[tid] - keep;
    int block_total = s_prefix[BLOCK_SIZE - 1];

    // One atomic per block to claim output slot range
    if (tid == 0) {
        s_block_offset = atomicAdd(out_count, (int64_t)block_total);
    }
    __syncthreads();

    if (keep) {
        int64_t write_pos = s_block_offset + excl;
        out_orderkey[write_pos]     = s_orderkey[tid];
        out_revenue[write_pos]      = s_revenue[tid];
        out_orderdate[write_pos]    = s_orderdate[tid];
        out_shippriority[write_pos] = s_shippriority[tid];
    }
}

// ---------------------------------------------------------------------------
// Launcher: filter + project, returns compacted tensors
// ---------------------------------------------------------------------------
std::vector<torch::Tensor> q3_filter_project_launcher(
    torch::Tensor l_orderkey,
    torch::Tensor l_extendedprice,
    torch::Tensor l_discount,
    torch::Tensor l_shipdate_days,
    torch::Tensor o_orderdate_days,
    torch::Tensor o_shippriority,
    int32_t shipdate_lo,
    int32_t orderdate_hi
) {
    TORCH_CHECK(l_extendedprice.scalar_type() == torch::kFloat64, "extendedprice must be float64");
    TORCH_CHECK(l_discount.scalar_type() == torch::kFloat64, "discount must be float64");

    l_orderkey       = l_orderkey.contiguous().cuda();
    l_extendedprice  = l_extendedprice.contiguous().cuda();
    l_discount       = l_discount.contiguous().cuda();
    l_shipdate_days  = l_shipdate_days.contiguous().cuda();
    o_orderdate_days = o_orderdate_days.contiguous().cuda();
    o_shippriority   = o_shippriority.contiguous().cuda();

    int64_t n = l_orderkey.numel();
    // Pre-allocate worst-case output (actual size <= n)
    auto out_orderkey     = torch::empty({n}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA));
    auto out_revenue      = torch::empty({n}, torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCUDA));
    auto out_orderdate    = torch::empty({n}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
    auto out_shippriority = torch::empty({n}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
    auto out_count        = torch::zeros({1}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA));

    int64_t blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    q3_filter_project_kernel<<<blocks, BLOCK_SIZE>>>(
        l_orderkey.data_ptr<int64_t>(),
        l_extendedprice.data_ptr<double>(),
        l_discount.data_ptr<double>(),
        l_shipdate_days.data_ptr<int32_t>(),
        o_orderdate_days.data_ptr<int32_t>(),
        o_shippriority.data_ptr<int32_t>(),
        shipdate_lo, orderdate_hi, n,
        out_orderkey.data_ptr<int64_t>(),
        out_revenue.data_ptr<double>(),
        out_orderdate.data_ptr<int32_t>(),
        out_shippriority.data_ptr<int32_t>(),
        out_count.data_ptr<int64_t>()
    );
    cudaDeviceSynchronize();

    int64_t cnt = out_count.item<int64_t>();
    // Slice to actual size
    return {
        out_orderkey.slice(0, 0, cnt),
        out_revenue.slice(0, 0, cnt),
        out_orderdate.slice(0, 0, cnt),
        out_shippriority.slice(0, 0, cnt),
        out_count
    };
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q3_filter_project", &q3_filter_project_launcher,
          "TPC-H Q3: fused filter + revenue projection (CUDA)");
}
'''

# ---------------------------------------------------------------------------
# Build the CUDA extension once at import time
# ---------------------------------------------------------------------------
def _load_cuda():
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
        verbose=False,
    )

_EXT = _load_cuda()


# ---------------------------------------------------------------------------
# Core query logic (runs on GPU tensors)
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
    What runs where:
    - CUDA kernel: fused filter (date predicates) + revenue projection in one HBM pass,
      with in-kernel prefix-sum compaction. One atomicAdd per block for output slot.
    - PyTorch (GPU): torch.unique for group-by, scatter_add for aggregation, argsort for top-N.

    Why faster than reference:
    - Single HBM pass for filter+project vs. multiple eager tensor ops.
    - Compacted output avoids downstream work on filtered-out rows.
    - Block-level prefix sum → one atomic per block (not per thread).
    """
    # CUDA kernel: fused filter + project + compaction
    results = _EXT.q3_filter_project(
        l_orderkey, l_extendedprice, l_discount,
        l_shipdate_days, o_orderdate_days, o_shippriority,
        int(shipdate_lo_days), int(orderdate_hi_days)
    )
    lk   = results[0]  # int64
    rev  = results[1]  # float64
    od   = results[2]  # int32
    sp   = results[3]  # int32

    if lk.numel() == 0:
        empty_lk  = torch.empty(0, dtype=torch.int64,  device=lk.device)
        empty_rev = torch.empty(0, dtype=torch.float64, device=lk.device)
        empty_od  = torch.empty(0, dtype=torch.int32,  device=lk.device)
        empty_sp  = torch.empty(0, dtype=torch.int32,  device=lk.device)
        return empty_lk, empty_rev, empty_od, empty_sp

    # GROUP BY (l_orderkey, o_orderdate, o_shippriority) via torch.unique + scatter_add
    keys = torch.stack([lk, od.to(torch.int64), sp.to(torch.int64)], dim=1)
    unique_keys, inverse = torch.unique(keys, dim=0, return_inverse=True)

    revenue_sum = torch.zeros(
        unique_keys.shape[0], dtype=rev.dtype, device=rev.device
    )
    revenue_sum.scatter_add_(0, inverse, rev)

    u_lk = unique_keys[:, 0]
    u_od = unique_keys[:, 1].to(torch.int32)
    u_sp = unique_keys[:, 2].to(torch.int32)

    # ORDER BY revenue DESC, o_orderdate ASC LIMIT top_n
    n = unique_keys.shape[0]
    k = min(top_n, n)

    # Stable two-pass sort: secondary (date ASC) then primary (revenue DESC)
    idx_sec = torch.argsort(u_od, stable=True)
    rev_s = revenue_sum[idx_sec]
    lk_s  = u_lk[idx_sec]
    od_s  = u_od[idx_sec]
    sp_s  = u_sp[idx_sec]

    idx_pri = torch.argsort(rev_s, descending=True, stable=True)
    rev_sorted = rev_s[idx_pri][:k]
    lk_sorted  = lk_s[idx_pri][:k]
    od_sorted  = od_s[idx_pri][:k]
    sp_sorted  = sp_s[idx_pri][:k]

    return lk_sorted, rev_sorted, od_sorted, sp_sorted


# ---------------------------------------------------------------------------
# Public entry point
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

    Description:
        TPC-H Q3 - Shipping Priority.

        Split of work:
        - cuDF (GPU): string filter on c_mktsegment, join customer→orders→lineitem.
          These involve string/hash operations best handled by cuDF.
        - CUDA kernel (GPU, fused): one HBM pass over the joined table performing
          date predicate evaluation (l_shipdate > lo, o_orderdate < hi),
          revenue projection (extendedprice * (1 - discount)), and in-kernel
          prefix-sum compaction to a dense output buffer.
          Block-level shared memory prefix sum → one atomicAdd per block.
        - PyTorch (GPU): torch.unique group-by, scatter_add aggregation, argsort top-N.

        Key speedups vs reference:
        1. One HBM pass for filter+project instead of multiple eager tensor ops.
        2. Compacted output avoids downstream computation on filtered-out rows.
        3. No temporary boolean mask tensor materialized to HBM.

    Params:
        tables (dict): TPC-H tables as cudf.DataFrames.
        mktsegment (str): customer market segment filter.
        orderdate_hi (str): exclusive upper bound on o_orderdate.
        shipdate_lo (str): exclusive lower bound on l_shipdate.
        top_n (int): LIMIT value.
    """
    df_customer = tables["customer"]
    df_orders   = tables["orders"]
    df_lineitem  = tables["lineitem"]

    # Scalar date bounds → epoch-day integers
    orderdate_hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)
    shipdate_lo_days  = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)

    # cuDF: filter customers by mktsegment, join customer→orders→lineitem
    cust_f = df_customer[df_customer["c_mktsegment"] == mktsegment][["c_custkey"]]
    co  = cust_f.merge(df_orders,   left_on="c_custkey",  right_on="o_custkey")
    col = co.merge(df_lineitem, left_on="o_orderkey", right_on="l_orderkey")

    # Convert datetime columns to int32 epoch-day counts
    o_orderdate_days = (col["o_orderdate"].astype("int64") // 86400).astype("int32")
    l_shipdate_days  = (col["l_shipdate"].astype("int64")  // 86400).astype("int32")

    # Tensorize to GPU (zero-copy via cupy)
    lk_t  = torch.as_tensor(col["l_orderkey"].to_cupy(),      dtype=torch.int64)
    ep_t  = torch.as_tensor(col["l_extendedprice"].to_cupy(), dtype=torch.float64)
    disc_t = torch.as_tensor(col["l_discount"].to_cupy(),     dtype=torch.float64)
    sd_t  = torch.as_tensor(l_shipdate_days.to_cupy(),        dtype=torch.int32)
    od_t  = torch.as_tensor(o_orderdate_days.to_cupy(),       dtype=torch.int32)
    sp_t  = torch.as_tensor(col["o_shippriority"].to_cupy(),  dtype=torch.int32)

    lk_sorted, rev_sorted, od_sorted, sp_sorted = _query_core(
        lk_t, ep_t, disc_t, sd_t, od_t, sp_t,
        shipdate_lo_days, orderdate_hi_days, int(top_n),
    )

    # Convert epoch-days back to datetime64[s] for output
    od_series = cudf.Series(od_sorted.to(torch.int64) * 86400).astype("datetime64[s]")

    return cudf.DataFrame({
        "l_orderkey":    lk_sorted,
        "revenue":       rev_sorted,
        "o_orderdate":   od_series,
        "o_shippriority": sp_sorted,
    })
