import os
import tempfile
import torch
import cudf
import pandas as pd
from typing import Tuple
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>

#define BLOCK_SIZE 1024
#define NBUCK 16384

__device__ inline int64_t hash_key(int64_t l_orderkey, int32_t orderdate, int32_t shippriority) {
    uint64_t key = l_orderkey;
    key ^= (uint64_t)orderdate << 32;
    key ^= (uint64_t)shippriority << 40;
    return key % NBUCK;
}

__global__ void q3_fuse(
    const torch::PackedTensorAccessor64<int64_t, 1, torch::RestrictPtrTraits> orderkey,
    const torch::PackedTensorAccessor64<double, 1, torch::RestrictPtrTraits> extprice,
    const torch::PackedTensorAccessor64<double, 1, torch::RestrictPtrTraits> discount,
    const torch::PackedTensorAccessor64<int32_t, 1, torch::RestrictPtrTraits> shipdate,
    const torch::PackedTensorAccessor64<int32_t, 1, torch::RestrictPtrTraits> orderdate,
    const torch::PackedTensorAccessor64<int32_t, 1, torch::RestrictPtrTraits> shippriority,
    int32_t ship_lo,
    int32_t order_hi,
    torch::PackedTensorAccessor64<int64_t, 1, torch::RestrictPtrTraits> keys,
    torch::PackedTensorAccessor64<double, 1, torch::RestrictPtrTraits> rev,
    torch::PackedTensorAccessor64<int32_t, 1, torch::RestrictPtrTraits> od_out,
    torch::PackedTensorAccessor64<int32_t, 1, torch::RestrictPtrTraits> sp_out,
    torch::PackedTensorAccessor64<int32_t, 1, torch::RestrictPtrTraits> bucket_counts
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < orderkey.size(0)) {
        bool keep = (shipdate[idx] > ship_lo) && (orderdate[idx] < order_hi);
        if (keep) {
            int64_t my_lk = orderkey[idx];
            int32_t my_od = orderdate[idx];
            int32_t my_prio = shippriority[idx];
            double my_rev = extprice[idx] * (1.0 - discount[idx]);
            int64_t bucket = hash_key(my_lk, my_od, my_prio);
            int pos = atomicAdd(&bucket_counts[bucket], 1);
            int64_t base = bucket * 61LL + pos;
            keys[base] = my_lk;
            rev[base] = my_rev;
            od_out[base] = my_od;
            sp_out[base] = my_prio;
        }
    }
}

__global__ void q3_reduce(
    const torch::PackedTensorAccessor64<int64_t, 1, torch::RestrictPtrTraits> keys,
    const torch::PackedTensorAccessor64<double, 1, torch::RestrictPtrTraits> rev,
    const torch::PackedTensorAccessor64<int32_t, 1, torch::RestrictPtrTraits> od_in,
    const torch::PackedTensorAccessor64<int32_t, 1, torch::RestrictPtrTraits> sp_in,
    const torch::PackedTensorAccessor64<int32_t, 1, torch::RestrictPtrTraits> bucket_counts,
    torch::PackedTensorAccessor64<double, 1, torch::RestrictPtrTraits> out_rev,
    torch::PackedTensorAccessor64<int64_t, 1, torch::RestrictPtrTraits> out_lk,
    torch::PackedTensorAccessor64<int32_t, 1, torch::RestrictPtrTraits> out_od,
    torch::PackedTensorAccessor64<int32_t, 1, torch::RestrictPtrTraits> out_sp
) {
    int bid = blockIdx.x;
    if (bid < bucket_counts.size(0)) {
        int count = bucket_counts[bid];
        if (count > 0) {
            int64_t base = bid * 61LL;
            double sum = 0.0;
            for (int i = threadIdx.x; i < count; i += BLOCK_SIZE) {
                sum += rev[base + i];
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

std::vector<torch::Tensor> q3_fuse_launcher(
    const torch::Tensor& orderkey,
    const torch::Tensor& extprice,
    const torch::Tensor& discount,
    const torch::Tensor& shipdate,
    const torch::Tensor& orderdate,
    const torch::Tensor& shippriority,
    int32_t ship_lo,
    int32_t order_hi
) {
    auto keys = torch::zeros({NBUCK * 61}, orderkey.options().dtype(torch::kInt64));
    auto rev = torch::zeros({NBUCK * 61}, orderkey.options().dtype(torch::kFloat64));
    auto od_out = torch::zeros({NBUCK * 61}, orderdate.options());
    auto sp_out = torch::zeros({NBUCK * 61}, shippriority.options());
    auto bucket_counts = torch::zeros({NBUCK}, shipdate.options());

    dim3 blocks((orderkey.size(0) + BLOCK_SIZE - 1) / BLOCK_SIZE);
    q3_fuse<<<blocks, BLOCK_SIZE>>>(
        orderkey.packed_accessor64<int64_t, 1, torch::RestrictPtrTraits>(),
        extprice.packed_accessor64<double, 1, torch::RestrictPtrTraits>(),
        discount.packed_accessor64<double, 1, torch::RestrictPtrTraits>(),
        shipdate.packed_accessor64<int32_t, 1, torch::RestrictPtrTraits>(),
        orderdate.packed_accessor64<int32_t, 1, torch::RestrictPtrTraits>(),
        shippriority.packed_accessor64<int32_t, 1, torch::RestrictPtrTraits>(),
        ship_lo, order_hi,
        keys.packed_accessor64<int64_t, 1, torch::RestrictPtrTraits>(),
        rev.packed_accessor64<double, 1, torch::RestrictPtrTraits>(),
        od_out.packed_accessor64<int32_t, 1, torch::RestrictPtrTraits>(),
        sp_out.packed_accessor64<int32_t, 1, torch::RestrictPtrTraits>(),
        bucket_counts.packed_accessor64<int32_t, 1, torch::RestrictPtrTraits>()
    );
    return {keys, rev, od_out, sp_out, bucket_counts};
}

torch::Tensor q3_reduce_launcher(
    const torch::Tensor& keys,
    const torch::Tensor& rev,
    const torch::Tensor& od_in,
    const torch::Tensor& sp_in,
    const torch::Tensor& bucket_counts,
    int64_t top_n
) {
    auto out_rev = torch::zeros({bucket_counts.size(0)}, rev.options());
    auto out_lk = torch::zeros({bucket_counts.size(0)}, keys.options());
    auto out_od = torch::zeros({bucket_counts.size(0)}, od_in.options());
    auto out_sp = torch::zeros({bucket_counts.size(0)}, sp_in.options());

    dim3 blocks(bucket_counts.size(0));
    q3_reduce<<<blocks, BLOCK_SIZE>>>(
        keys.packed_accessor64<int64_t, 1, torch::RestrictPtrTraits>(),
        rev.packed_accessor64<double, 1, torch::RestrictPtrTraits>(),
        od_in.packed_accessor64<int32_t, 1, torch::RestrictPtrTraits>(),
        sp_in.packed_accessor64<int32_t, 1, torch::RestrictPtrTraits>(),
        bucket_counts.packed_accessor64<int32_t, 1, torch::RestrictPtrTraits>(),
        out_rev.packed_accessor64<double, 1, torch::RestrictPtrTraits>(),
        out_lk.packed_accessor64<int64_t, 1, torch::RestrictPtrTraits>(),
        out_od.packed_accessor64<int32_t, 1, torch::RestrictPtrTraits>(),
        out_sp.packed_accessor64<int32_t, 1, torch::RestrictPtrTraits>()
    );

    auto idx = std::get<1>(out_rev.sort(-1, true));
    auto top_idx = idx.slice(0, 0, top_n);
    return torch::stack({out_lk.gather(0, top_idx), out_rev.gather(0, top_idx),
                         out_od.gather(0, top_idx), out_sp.gather(0, top_idx)}, 1);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fuse1", &q3_fuse_launcher, "fuse step1");
    m.def("reduce2", &q3_reduce_launcher, "reduce step2");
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
        name="q3_cuda_ext_v3",
        sources=[cu_path],
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=["-O3", "-arch=sm_90", "-std=c++17"],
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
    results = _EXT.fuse1(l_orderkey, l_extendedprice, l_discount,
                         l_shipdate_days, o_orderdate_days, o_shippriority,
                         shipdate_lo_days, orderdate_hi_days)
    out_tensor = _EXT.reduce2(results[0], results[1], results[2], results[3],
                              results[4], top_n)
    return out_tensor[:, 0], out_tensor[:, 1], out_tensor[:, 2], out_tensor[:, 3]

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

    od_series = cudf.Series(od_t.to(torch.int64) * 86400).astype("datetime64[s]")
    return cudf.DataFrame({
        "l_orderkey": lk_t,
        "revenue": rev_t,
        "o_orderdate": od_series,
        "o_shippriority": sp_t,
    })
