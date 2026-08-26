import os
import tempfile
import torch
import cupy as cp
import cudf
import pandas as pd
from typing import Tuple
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>

#define BLOCK_SIZE 1024
#define NBUCK 16384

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
    if (idx < nrows) {
        bool keep = (shipdate[idx] > ship_lo) && (orderdate[idx] < order_hi);
        if (keep) {
            int32_t my_prio = shippriority[idx];
            int64_t my_lk = orderkey[idx];
            double my_rev = extprice[idx] * (1.0 - discount[idx]);
            int64_t bucket = hash_key(my_lk, orderdate[idx], my_prio);
            int pos = atomicAdd(&bucket_counts[bucket], 1);
            int64_t base = bucket * 61LL + pos;
            keys[base] = my_lk;
            rev[base] = my_rev;
            od_out[base] = orderdate[idx];
            sp_out[base] = my_prio;
        }
    }
}

__global__ void q3_reduce(
    int64_t* keys,
    double* rev,
    int32_t* od_in,
    int32_t* sp_in,
    int32_t* bucket_counts,
    double* out_rev,
    int64_t* out_lk,
    int32_t* out_od,
    int32_t* out_sp,
    int64_t nbuck
) {
    int bid = blockIdx.x;
    if (bid < nbuck) {
        int count = bucket_counts[bid];
        if (count > 0) {
            int64_t base = bid * 61LL;
            double sum = 0.0;
            for (int i = threadIdx.x; i < count; i += BLOCK_SIZE) {
                sum += rev[base + i];
            }
            if (count < 61) {
                for (int i = 0; i < count; i++) {
                    sum += rev[base + i];
                }
            }
            if (threadIdx.x == 0) {
                out_rev[bid] = sum;
                out_lk[bid] = keys[base];
                out_od[bid] = od_in[base];
                out_sp[bid] = sp_in[base];
            }
        }
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fuse1", [](torch::Tensor orderkey,
                      torch::Tensor extprice,
                      torch::Tensor discount,
                      torch::Tensor shipdate,
                      torch::Tensor orderdate,
                      torch::Tensor shippriority,
                      int32_t ship_lo,
                      int32_t order_hi) {
        auto keys = torch::zeros({NBUCK * 61}, orderkey.options().dtype(torch::kInt64));
        auto rev = torch::zeros({NBUCK * 61}, orderkey.options().dtype(torch::kFloat64));
        auto od_out = torch::zeros({NBUCK * 61}, orderdate.options());
        auto sp_out = torch::zeros({NBUCK * 61}, shippriority.options());
        auto bucket_counts = torch::zeros({NBUCK}, shipdate.options());

        dim3 blocks((orderkey.size(0) + BLOCK_SIZE - 1) / BLOCK_SIZE);
        q3_fuse<<<blocks, BLOCK_SIZE>>>(
            orderkey.data_ptr<int64_t>(),
            extprice.data_ptr<double>(),
            discount.data_ptr<double>(),
            shipdate.data_ptr<int32_t>(),
            orderdate.data_ptr<int32_t>(),
            shippriority.data_ptr<int32_t>(),
            ship_lo, order_hi,
            keys.data_ptr<int64_t>(),
            rev.data_ptr<double>(),
            od_out.data_ptr<int32_t>(),
            sp_out.data_ptr<int32_t>(),
            bucket_counts.data_ptr<int32_t>(),
            orderkey.size(0)
        );
        return std::make_tuple(keys, rev, od_out, sp_out, bucket_counts);
    });
    m.def("reduce2", [](torch::Tensor keys,
                       torch::Tensor rev,
                       torch::Tensor od_in,
                       torch::Tensor sp_in,
                       torch::Tensor bucket_counts,
                       int64_t top_n) {
        auto out_rev = torch::zeros({bucket_counts.size(0)}, rev.options());
        auto out_lk = torch::zeros({bucket_counts.size(0)}, keys.options());
        auto out_od = torch::zeros({bucket_counts.size(0)}, od_in.options());
        auto out_sp = torch::zeros({bucket_counts.size(0)}, sp_in.options());

        dim3 blocks(bucket_counts.size(0));
        q3_reduce<<<blocks, BLOCK_SIZE>>>(
            keys.data_ptr<int64_t>(),
            rev.data_ptr<double>(),
            od_in.data_ptr<int32_t>(),
            sp_in.data_ptr<int32_t>(),
            bucket_counts.data_ptr<int32_t>(),
            out_rev.data_ptr<double>(),
            out_lk.data_ptr<int64_t>(),
            out_od.data_ptr<int32_t>(),
            out_sp.data_ptr<int32_t>(),
            bucket_counts.size(0)
        );

        auto values = out_rev;
        auto sorted = values.sort(-1, true);
        auto top_idx = sorted.indices.narrow(0, 0, top_n);
        return torch::stack({
            out_lk.index_select(0, top_idx),
            out_rev.index_select(0, top_idx),
            out_od.index_select(0, top_idx),
            out_sp.index_select(0, top_idx)
        }, 1);
    });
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
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    keys, rev, od, sp, bucket_counts = _EXT.fuse1(
        l_orderkey, l_extendedprice, l_discount,
        l_shipdate_days, o_orderdate_days, o_shippriority,
        shipdate_lo_days, orderdate_hi_days
    )
    result = _EXT.reduce2(keys, rev, od, sp, bucket_counts, top_n)
    return result[:, 0], result[:, 1], result[:, 2], result[:, 3]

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

    orderdate_hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)

    cust_f = df_customer[df_customer["c_mktsegment"] == mktsegment][["c_custkey"]].reset_index(drop=True)
    co = cust_f.merge(df_orders, left_on="c_custkey", right_on="o_custkey")
    col = co.merge(df_lineitem, left_on="o_orderkey", right_on="l_orderkey")

    l_shipdate_days = ((col["l_shipdate"].astype("int64") // 86400).astype("int32"))
    o_orderdate_days = ((col["o_orderdate"].astype("int64") // 86400).astype("int32"))

    lk_t, rev_t, od_t, sp_t = _query_core(
        torch.as_tensor(col["l_orderkey"].to_cupy(), dtype=torch.int64, device='cuda'),
        torch.as_tensor(col["l_extendedprice"].to_cupy(), dtype=torch.float64, device='cuda'),
        torch.as_tensor(col["l_discount"].to_cupy(), dtype=torch.float64, device='cuda'),
        torch.as_tensor(l_shipdate_days.to_cupy(), dtype=torch.int32, device='cuda'),
        torch.as_tensor(o_orderdate_days.to_cupy(), dtype=torch.int32, device='cuda'),
        torch.as_tensor(col["o_shippriority"].to_cupy(), dtype=torch.int32, device='cuda'),
        shipdate_lo_days,
        orderdate_hi_days,
        int(top_n),
    )

    lk_cp = cp.asarray(lk_t.cpu().numpy())
    rev_cp = cp.asarray(rev_t.cpu().numpy())
    od_cp = cp.asarray(od_t.cpu().numpy())
    sp_cp = cp.asarray(sp_t.cpu().numpy())

    return cudf.DataFrame({
        "l_orderkey": lk_cp,
        "revenue": rev_cp,
        "o_orderdate": cudf.Series(od_cp.astype('int64') * 86400).astype("datetime64[s]"),
        "o_shippriority": sp_cp,
    })
