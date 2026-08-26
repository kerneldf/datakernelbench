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

namespace cg = cooperative_groups;

#define BLOCK_SIZE 1024
#define NBUCK 16384

template<typename scalar_t>
__device__ scalar_t cg_block_sum(scalar_t val) {
    cg::thread_block b = cg::this_thread_block();
    cg::thread_block_tile<32> t = cg::tiled_partition<32>(b);
    val = cg::reduce(t, val, cg::plus<scalar_t>());
    return cg::reduce(b, val, cg::plus<scalar_t>());
}

__device__ int64_t hash_key(int64_t l_orderkey, int32_t orderdate, int32_t shippriority) {
    uint64_t key = l_orderkey;
    key ^= (uint64_t)orderdate << 32;
    key ^= (uint64_t)shippriority << 40;
    return key % NBUCK;
}

__global__ void q3_fuse(
    const int64_t* __restrict__ orderkey,
    const double* __restrict__ extprice,
    const double* __restrict__ discount,
    const int32_t* __restrict__ shipdate,
    const int32_t* __restrict__ orderdate,
    const int32_t* __restrict__ shippriority,
    int32_t ship_lo,
    int32_t order_hi,
    int64_t* __restrict__ keys,
    double* __restrict__ rev,
    int32_t* __restrict__ od_out,
    int32_t* __restrict__ sp_out,
    int32_t* __restrict__ bucket_counts,
    int64_t nrows
) {
    int64_t idx = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    int tid = threadIdx.x;
    if (idx < nrows) {
        int32_t my_sd = shipdate[idx];
        int32_t my_od = orderdate[idx];
        bool keep = (my_sd > ship_lo) && (my_od < order_hi);
        if (keep) {
            int32_t my_prio = shippriority[idx];
            int64_t my_lk = orderkey[idx];
            double my_rev = extprice[idx] * (1.0 - discount[idx]);
            int64_t bucket = hash_key(my_lk, my_od, my_prio);
            int pos = atomicAdd(&bucket_counts[bucket], 1);
            int base = bucket * 61 + pos;
            keys[base] = my_lk;
            rev[base] = my_rev;
            od_out[base] = my_od;
            sp_out[base] = my_prio;
        }
    }
}

__global__ void q3_reduce(
    int64_t* keys,
    double* rev,
    int32_t* od_in,
    int32_t* sp_in,
    double* out_rev,
    int64_t* out_lk,
    int32_t* out_od,
    int32_t* out_sp,
    int32_t* bucket_counts,
    int64_t nbuck
) {
    int bid = blockIdx.x;
    if (bid < nbuck) {
        int count = bucket_counts[bid];
        if (count > 0) {
            int base = bid * 61;
            double sum = 0.0;
            for (int i = threadIdx.x; i < count; i += BLOCK_SIZE) {
                sum += rev[base + i];
            }
            out_rev[bid] = cg_block_sum(sum);
            out_lk[bid] = keys[base];
            out_od[bid] = od_in[base];
            out_sp[bid] = sp_in[base];
        }
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fuse1", &q3_fuse, "fuse step1");
    m.def("reduce2", &q3_reduce, "reduce step2");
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
    nbuck = 16384
    threads = 1024
    blocks = (nrows + threads - 1) // threads
    keys = torch.zeros(nbuck*61, dtype=torch.int64, device=device)
    rev = torch.zeros(nbuck*61, dtype=torch.float64, device=device)
    od = torch.zeros(nbuck*61, dtype=torch.int32, device=device)
    sp = torch.zeros(nbuck*61, dtype=torch.int32, device=device)
    bucket_counts = torch.zeros(nbuck, dtype=torch.int32, device=device)

    _EXT.fuse1(
        l_orderkey, l_extendedprice, l_discount, l_shipdate_days, o_orderdate_days, o_shippriority,
        shipdate_lo_days, orderdate_hi_days, keys.data_ptr(), rev.data_ptr(), od.data_ptr(), sp.data_ptr(), bucket_counts.data_ptr(), nrows
    )

    out_rev = torch.zeros(nbuck, dtype=torch.float64, device=device)
    out_lk = torch.zeros(nbuck, dtype=torch.int64, device=device)
    out_od = torch.zeros(nbuck, dtype=torch.int32, device=device)
    out_sp = torch.zeros(nbuck, dtype=torch.int32, device=device)

    _EXT.reduce2(
        keys.data_ptr(), rev.data_ptr(), od.data_ptr(), sp.data_ptr(),
        out_rev.data_ptr(), out_lk.data_ptr(), out_od.data_ptr(), out_sp.data_ptr(),
        bucket_counts.data_ptr(), nbuck
    )

    valid = out_rev > 0
    top_idx = torch.topk(out_rev, top_n, largest=True)
    return out_lk[top_idx.indices][:top_n], out_rev[top_idx.indices][:top_n], out_od[top_idx.indices][:top_n], out_sp[top_idx.indices][:top_n]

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
