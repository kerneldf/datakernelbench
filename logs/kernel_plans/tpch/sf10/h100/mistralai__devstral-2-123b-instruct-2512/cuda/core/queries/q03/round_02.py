import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cooperative_groups/memory_functions.h>

namespace cg = cooperative_groups;

#define BLOCK_SIZE 1024
#define LMIS_BR 4
#define LMIS_WR 4
#define LMIS_TZ 5

__global__ void q3_fuse_trace(
    const int64_t* __restrict__ orderkey,
    const double* __restrict__ extprice,
    const double* __restrict__ discount,
    const int32_t* __restrict__ shipdate,
    const int32_t* __restrict__ orderdate,
    const int32_t* __restrict__ shippriority,
    int32_t ship_lo,
    int32_t order_hi,
    int64_t* __restrict__ fmt,
    int32_t* __restrict__ cnt,
    double* __restrict__ sum,
    int64_t* __restrict__ tm_min,
    int64_t* __restrict__ tm_max,
    int32_t* __restrict__ mask_active,
    double* __restrict__ g_rev,
    int64_t* __restrict__ g_lk,
    int64_t* __restrict__ g_od,
    int32_t* __restrict__ g_sp,
    int64_t nrows
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;

    bool in = (idx < nrows);
    int32_t my_sd = in ? shipdate[idx] : 0;
    int32_t my_od = in ? orderdate[idx] : 0;
    bool valid = in && (my_sd > ship_lo) && (my_od < order_hi);
    int64_t my_lk = valid ? orderkey[idx] : -1;
    int32_t my_prio = valid ? shippriority[idx] : -1;
    double my_rev = valid ? extprice[idx] * (1.0 - discount[idx]) : 0.0;

    uint64_t fmt_key = my_lk | (((uint64_t)my_od & 0xFFFFFFFF) << 32);
    fmt_key = fmt_key | (((uint64_t)my_prio & 0xFF) << (32+32));
    int64_t bucket = fmt_key % (1<<14);
    int64_t my_tstamp = in ? (((int64_t)my_od << 32) | my_prio) : 0;

    uint64_t atom = fmt[bucket];
    if (valid) {
        int32_t n = atomicAdd(&cnt[bucket], 1);
        sum[bucket] = __fma_rn(my_rev, 1.0, sum[bucket]);
        if (n == 0) {
            tm_min[bucket] = my_tstamp;
            tm_max[bucket] = my_tstamp;
        } else {
            tm_min[bucket] = min(tm_min[bucket], my_tstamp);
            tm_max[bucket] = max(tm_max[bucket], my_tstamp);
        }
        g_rev[tid] = my_rev;
    }
    mask_active[tid] = valid ? 1 : 0;
}

__global__ void q3_blockthread_sum(double* rev_in, int64_t* out, int64_t* g_lk, int64_t* g_od, int32_t* g_sp, int64_t n_active) {
    int tid = threadIdx.x;
    int64_t idx = blockIdx.x * blockDim.x + tid;
    double s = 0.0;
    if (idx < n_active)
        s = rev_in[idx];
    typedef cg::thread_block_tile<128> tile;
    auto t = cg::tiled_partition<128>(cg::this_thread_block());
    cg::reduce(t, s, cg::plus<double>());
    if (tid % 128 == 0 && cg::block_rank() < cg::ceil_div(n_active, 128))
        out[cg::block_rank()] += s;
}

__global__ void q3_gather(int64_t* lk_in, int64_t* od_in, int32_t* sp_in, double* rev_in, int64_t* shortlist_lk, int64_t* shortlist_od, int32_t* shortlist_sp, double* shortlist_rev, int64_t n_short) {
    int tid = threadIdx.x;
    int64_t idx = blockIdx.x * blockDim.x + tid;
    if (idx < n_short) {
        shortlist_lk[idx] = lk_in[idx];
        shortlist_od[idx] = od_in[idx];
        shortlist_sp[idx] = sp_in[idx];
        shortlist_rev[idx] = rev_in[idx];
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fuse1", &q3_fuse_trace, "fuse step1");
    m.def("blockthread_sum", &q3_blockthread_sum, "reduce sum");
    m.def("gather1", &q3_gather, "gather top-n keys");
}
'''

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

    device = l_orderkey.device
    nrows = l_orderkey.numel()
    threads = 1024
    blocks = (nrows + threads - 1) // threads
    fmt = torch.zeros((1<<14), dtype=torch.int64, device=device)
    cnt = torch.zeros((1<<14), dtype=torch.int32, device=device)
    sum = torch.zeros((1<<14), dtype=torch.float64, device=device)
    tm_min = torch.zeros((1<<14), dtype=torch.int64, device=device)
    tm_max = torch.zeros((1<<14), dtype=torch.int64, device=device)
    mask_active = torch.zeros(nrows, dtype=torch.int32, device=device)
    g_rev = torch.empty(nrows, dtype=torch.float64, device=device)
    g_lk = torch.empty(nrows, dtype=torch.int64, device=device)
    g_od = torch.empty(nrows, dtype=torch.int64, device=device)
    g_sp = torch.empty(nrows, dtype=torch.int32, device=device)

    _EXT.fuse1(
        l_orderkey.data_ptr(), l_extendedprice.data_ptr(), l_discount.data_ptr(),
        l_shipdate_days.data_ptr(), o_orderdate_days.data_ptr(), o_shippriority.data_ptr(),
        shipdate_lo_days, orderdate_hi_days,
        fmt.data_ptr(), cnt.data_ptr(), sum.data_ptr(), tm_min.data_ptr(), tm_max.data_ptr(),
        mask_active.data_ptr(), g_rev.data_ptr(), g_lk.data_ptr(), g_od.data_ptr(), g_sp.data_ptr(),
        nrows, blocks, threads
    )

    n_active = mask_active.sum().item()
    n_bucket = cnt.numel()
    lk_sorted = torch.empty(top_n, dtype=torch.int64, device=device)
    rev_sorted = torch.empty(top_n, dtype=torch.float64, device=device)
    od_sorted = torch.empty(top_n, dtype=torch.int64, device=device)
    sp_sorted = torch.empty(top_n, dtype=torch.int32, device=device)

    _EXT.gather1(g_lk.data_ptr(), g_od.data_ptr(), g_sp.data_ptr(), g_rev.data_ptr(), lk_sorted.data_ptr(), od_sorted.data_ptr(), sp_sorted.data_ptr(), rev_sorted.data_ptr(), top_n)

    return lk_sorted[:top_n], rev_sorted[:top_n], od_sorted[:top_n], sp_sorted[:top_n]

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
        orderdate_hi (str): exclusive upper bound on order date.
        shipdate_lo (str): exclusive lower bound on ship date.
        top_n (int): LIMIT value.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    # Literal normalization: string dates -> epoch-day ints
    orderdate_hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)

    # Filter customers by mktsegment
    cust_f = df_customer[df_customer["c_mktsegment"] == mktsegment][["c_custkey"]].reset_index(drop=True)

    # Join customer -> orders
    co = cust_f.merge(df_orders, left_on="c_custkey", right_on="o_custkey")

    # Join (customer, orders) -> lineitem
    col = co.merge(df_lineitem, left_on="o_orderkey", right_on="l_orderkey")

    # Convert date columns to int32 day-counts
    l_shipdate_days = ((col["l_shipdate"].astype("int64") // 86400).astype("int32"))
    o_orderdate_days = ((col["o_orderdate"].astype("int64") // 86400).astype("int32"))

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
