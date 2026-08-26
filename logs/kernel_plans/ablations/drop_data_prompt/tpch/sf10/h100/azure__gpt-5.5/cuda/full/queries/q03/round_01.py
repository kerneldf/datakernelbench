import os
import tempfile
from typing import Any

import cudf
import pandas as pd
import torch
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <vector>

#define BLOCK_SIZE 1024
#define EMPTY_KEY (-1LL)

__device__ __forceinline__ uint64_t q3_hash_i64(int64_t x) {
    uint64_t z = static_cast<uint64_t>(x);
    z ^= z >> 33;
    z *= 0xff51afd7ed558ccdULL;
    z ^= z >> 33;
    z *= 0xc4ceb9fe1a85ec53ULL;
    z ^= z >> 33;
    return z;
}

__global__ void q3_hash_aggregate_kernel(
    const int64_t* __restrict__ orderkey,
    const double* __restrict__ extendedprice,
    const double* __restrict__ discount,
    const int32_t* __restrict__ shipdate_days,
    const int32_t* __restrict__ orderdate_days,
    const int32_t* __restrict__ shippriority,
    int64_t n,
    int32_t shipdate_lo_days,
    int32_t orderdate_hi_days,
    int64_t* __restrict__ ht_keys,
    double* __restrict__ ht_revenue,
    int32_t* __restrict__ ht_orderdate,
    int32_t* __restrict__ ht_shippriority,
    int64_t ht_mask
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }

    int32_t sd = shipdate_days[idx];
    int32_t od = orderdate_days[idx];

    if (!((sd > shipdate_lo_days) && (od < orderdate_hi_days))) {
        return;
    }

    int64_t key = orderkey[idx];
    double rev = extendedprice[idx] * (1.0 - discount[idx]);
    int32_t sp = shippriority[idx];

    uint64_t key_u = static_cast<uint64_t>(key);
    uint64_t empty_u = static_cast<uint64_t>(EMPTY_KEY);
    int64_t slot = static_cast<int64_t>(q3_hash_i64(key) & static_cast<uint64_t>(ht_mask));

    while (true) {
        unsigned long long int old = atomicCAS(
            reinterpret_cast<unsigned long long int*>(&ht_keys[slot]),
            static_cast<unsigned long long int>(empty_u),
            static_cast<unsigned long long int>(key_u)
        );

        if (old == static_cast<unsigned long long int>(empty_u)) {
            ht_orderdate[slot] = od;
            ht_shippriority[slot] = sp;
            atomicAdd(&ht_revenue[slot], rev);
            break;
        }

        if (old == static_cast<unsigned long long int>(key_u)) {
            atomicAdd(&ht_revenue[slot], rev);
            break;
        }

        slot = (slot + 1) & ht_mask;
    }
}

__global__ void q3_compact_kernel(
    const int64_t* __restrict__ ht_keys,
    const double* __restrict__ ht_revenue,
    const int32_t* __restrict__ ht_orderdate,
    const int32_t* __restrict__ ht_shippriority,
    int64_t ht_size,
    int64_t* __restrict__ out_keys,
    double* __restrict__ out_revenue,
    int32_t* __restrict__ out_orderdate,
    int32_t* __restrict__ out_shippriority,
    unsigned long long int* __restrict__ out_count
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= ht_size) {
        return;
    }

    int64_t key = ht_keys[idx];
    if (key != EMPTY_KEY) {
        unsigned long long int pos = atomicAdd(out_count, 1ULL);
        out_keys[pos] = key;
        out_revenue[pos] = ht_revenue[idx];
        out_orderdate[pos] = ht_orderdate[idx];
        out_shippriority[pos] = ht_shippriority[idx];
    }
}

std::vector<torch::Tensor> q3_agg_launcher(
    torch::Tensor orderkey,
    torch::Tensor extendedprice,
    torch::Tensor discount,
    torch::Tensor shipdate_days,
    torch::Tensor orderdate_days,
    torch::Tensor shippriority,
    int32_t shipdate_lo_days,
    int32_t orderdate_hi_days
) {
    TORCH_CHECK(orderkey.is_cuda(), "orderkey must be a CUDA tensor");
    TORCH_CHECK(extendedprice.is_cuda(), "extendedprice must be a CUDA tensor");
    TORCH_CHECK(discount.is_cuda(), "discount must be a CUDA tensor");
    TORCH_CHECK(shipdate_days.is_cuda(), "shipdate_days must be a CUDA tensor");
    TORCH_CHECK(orderdate_days.is_cuda(), "orderdate_days must be a CUDA tensor");
    TORCH_CHECK(shippriority.is_cuda(), "shippriority must be a CUDA tensor");

    TORCH_CHECK(orderkey.scalar_type() == torch::kInt64, "orderkey must be int64");
    TORCH_CHECK(extendedprice.scalar_type() == torch::kFloat64, "extendedprice must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(shipdate_days.scalar_type() == torch::kInt32, "shipdate_days must be int32");
    TORCH_CHECK(orderdate_days.scalar_type() == torch::kInt32, "orderdate_days must be int32");
    TORCH_CHECK(shippriority.scalar_type() == torch::kInt32, "shippriority must be int32");

    orderkey = orderkey.contiguous();
    extendedprice = extendedprice.contiguous();
    discount = discount.contiguous();
    shipdate_days = shipdate_days.contiguous();
    orderdate_days = orderdate_days.contiguous();
    shippriority = shippriority.contiguous();

    int64_t n = orderkey.numel();
    TORCH_CHECK(extendedprice.numel() == n, "extendedprice length mismatch");
    TORCH_CHECK(discount.numel() == n, "discount length mismatch");
    TORCH_CHECK(shipdate_days.numel() == n, "shipdate_days length mismatch");
    TORCH_CHECK(orderdate_days.numel() == n, "orderdate_days length mismatch");
    TORCH_CHECK(shippriority.numel() == n, "shippriority length mismatch");

    auto key_options = orderkey.options().dtype(torch::kInt64);
    auto rev_options = extendedprice.options().dtype(torch::kFloat64);
    auto i32_options = shipdate_days.options().dtype(torch::kInt32);

    auto out_keys = torch::empty({n}, key_options);
    auto out_revenue = torch::empty({n}, rev_options);
    auto out_orderdate = torch::empty({n}, i32_options);
    auto out_shippriority = torch::empty({n}, i32_options);
    auto out_count = torch::zeros({1}, key_options);

    if (n == 0) {
        return {out_keys, out_revenue, out_orderdate, out_shippriority, out_count};
    }

    int64_t ht_size = 1;
    while (ht_size < n * 2) {
        ht_size <<= 1;
    }
    int64_t ht_mask = ht_size - 1;

    auto ht_keys = torch::full({ht_size}, EMPTY_KEY, key_options);
    auto ht_revenue = torch::zeros({ht_size}, rev_options);
    auto ht_orderdate = torch::empty({ht_size}, i32_options);
    auto ht_shippriority = torch::empty({ht_size}, i32_options);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    int blocks = static_cast<int>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    q3_hash_aggregate_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
        orderkey.data_ptr<int64_t>(),
        extendedprice.data_ptr<double>(),
        discount.data_ptr<double>(),
        shipdate_days.data_ptr<int32_t>(),
        orderdate_days.data_ptr<int32_t>(),
        shippriority.data_ptr<int32_t>(),
        n,
        shipdate_lo_days,
        orderdate_hi_days,
        ht_keys.data_ptr<int64_t>(),
        ht_revenue.data_ptr<double>(),
        ht_orderdate.data_ptr<int32_t>(),
        ht_shippriority.data_ptr<int32_t>(),
        ht_mask
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    int compact_blocks = static_cast<int>((ht_size + BLOCK_SIZE - 1) / BLOCK_SIZE);
    q3_compact_kernel<<<compact_blocks, BLOCK_SIZE, 0, stream>>>(
        ht_keys.data_ptr<int64_t>(),
        ht_revenue.data_ptr<double>(),
        ht_orderdate.data_ptr<int32_t>(),
        ht_shippriority.data_ptr<int32_t>(),
        ht_size,
        out_keys.data_ptr<int64_t>(),
        out_revenue.data_ptr<double>(),
        out_orderdate.data_ptr<int32_t>(),
        out_shippriority.data_ptr<int32_t>(),
        reinterpret_cast<unsigned long long int*>(out_count.data_ptr<int64_t>())
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {out_keys, out_revenue, out_orderdate, out_shippriority, out_count};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q3_agg_launcher", &q3_agg_launcher, "TPC-H Q3 filtered revenue hash aggregation (CUDA)");
}
'''


def _load_cuda() -> Any:
    """Compile the CUDA extension from the embedded .cu source on disk.

    The hot aggregation kernels run in handwritten CUDA.  Python/cuDF remains
    responsible for table preparation and joins, while this extension performs
    the memory-bound row filter, revenue projection, and hash aggregation in a
    fused GPU pass to avoid Torch mask materialization, unique, and scatter
    temporaries.
    """
    tmpdir = tempfile.mkdtemp(prefix="q3_cuda_")
    cu_path = os.path.join(tmpdir, "_q3_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q3_cuda_ext_h100",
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
    """Run the post-join Q3 hot path on the GPU.

    Handwritten CUDA fuses the date predicates, revenue projection, and
    aggregation by order key into one hash-table pass over the joined rows.
    A compacted group table is then sorted with GPU tensor operations for the
    SQL ORDER BY/LIMIT.  This is faster than the reference eager Torch path
    because it avoids boolean-mask copies, a multi-column torch.unique, and a
    scatter_add over inverse indices.
    """
    grouped = _EXT.q3_agg_launcher(
        l_orderkey,
        l_extendedprice,
        l_discount,
        l_shipdate_days,
        o_orderdate_days,
        o_shippriority,
        int(shipdate_lo_days),
        int(orderdate_hi_days),
    )

    keys_full: torch.Tensor = grouped[0]
    rev_full: torch.Tensor = grouped[1]
    od_full: torch.Tensor = grouped[2]
    sp_full: torch.Tensor = grouped[3]
    count_t: torch.Tensor = grouped[4]

    n_groups = int(count_t.item())
    keys = keys_full[:n_groups]
    revenue = rev_full[:n_groups]
    orderdate = od_full[:n_groups]
    shippriority = sp_full[:n_groups]

    if n_groups == 0 or top_n <= 0:
        return keys[:0], revenue[:0], orderdate[:0], shippriority[:0]

    k = min(int(top_n), n_groups)

    idx_sec = torch.argsort(orderdate, stable=True)
    rev_s = revenue[idx_sec]
    keys_s = keys[idx_sec]
    od_s = orderdate[idx_sec]
    sp_s = shippriority[idx_sec]

    idx_pri = torch.argsort(rev_s, descending=True, stable=True)[:k]
    return keys_s[idx_pri], rev_s[idx_pri], od_s[idx_pri], sp_s[idx_pri]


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
        TPC-H Q3 - Shipping Priority.  cuDF handles string filtering and the
        customer/orders/lineitem joins, including an early orders date filter
        that is semantically equivalent and reduces joined rows.  The hot
        post-join scan runs in handwritten CUDA: one fused memory-coalesced
        pass applies the remaining date predicate, computes revenue in float64,
        inserts each order into an open-addressed GPU hash table, and atomically
        accumulates revenue.  This avoids the reference Torch mask, stack,
        unique(dim=0), and scatter_add temporaries.

    Params:
        tables (dict[str, cudf.DataFrame]): Input TPC-H tables keyed by
            "customer", "orders", and "lineitem".
        mktsegment (str): Customer market segment filter.
        orderdate_hi (str): Exclusive upper bound on o_orderdate.
        shipdate_lo (str): Exclusive lower bound on l_shipdate.
        top_n (int): LIMIT value.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    orderdate_hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)

    cust_f = df_customer[df_customer["c_mktsegment"] == mktsegment][["c_custkey"]]

    orderdate_days_all = (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")
    orders_mask = orderdate_days_all < orderdate_hi_days
    orders_f = df_orders.loc[
        orders_mask,
        ["o_orderkey", "o_custkey", "o_orderdate", "o_shippriority"],
    ].copy()
    orders_f["_o_orderdate_days"] = orderdate_days_all[orders_mask]

    co = cust_f.merge(orders_f, left_on="c_custkey", right_on="o_custkey")

    line_cols = df_lineitem[["l_orderkey", "l_extendedprice", "l_discount", "l_shipdate"]]
    joined = co.merge(line_cols, left_on="o_orderkey", right_on="l_orderkey")

    l_shipdate_days = (joined["l_shipdate"].astype("int64") // 86400).astype("int32")

    lk_t, rev_t, od_t, sp_t = _query_core(
        torch.as_tensor(joined["l_orderkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(joined["l_discount"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(l_shipdate_days.to_cupy(), dtype=torch.int32),
        torch.as_tensor(joined["_o_orderdate_days"].to_cupy(), dtype=torch.int32),
        torch.as_tensor(joined["o_shippriority"].to_cupy(), dtype=torch.int32),
        shipdate_lo_days,
        orderdate_hi_days,
        int(top_n),
    )

    od_series = cudf.Series(od_t.to(torch.int64) * 86400).astype("datetime64[s]")

    return cudf.DataFrame(
        {
            "l_orderkey": lk_t,
            "revenue": rev_t,
            "o_orderdate": od_series,
            "o_shippriority": sp_t,
        }
    )
