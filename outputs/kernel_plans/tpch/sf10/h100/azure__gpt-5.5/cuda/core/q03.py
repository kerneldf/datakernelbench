import os
import tempfile
from typing import Any

import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include <thrust/reduce.h>
#include <thrust/transform.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <pybind11/stl.h>
#include <cstdint>
#include <vector>

#define BLOCK_SIZE 256

struct Q3Key {
    int64_t lk;
    int32_t od;
    int32_t sp;
    int32_t pad;
};

struct Q3KeyLess {
    __host__ __device__ bool operator()(const Q3Key& a, const Q3Key& b) const {
        if (a.lk < b.lk) return true;
        if (a.lk > b.lk) return false;
        if (a.od < b.od) return true;
        if (a.od > b.od) return false;
        return a.sp < b.sp;
    }
};

struct Q3KeyEqual {
    __host__ __device__ bool operator()(const Q3Key& a, const Q3Key& b) const {
        return (a.lk == b.lk) && (a.od == b.od) && (a.sp == b.sp);
    }
};

struct Q3Top {
    double rev;
    int64_t lk;
    int32_t od;
    int32_t sp;
};

struct Q3TopLess {
    __host__ __device__ bool operator()(const Q3Top& a, const Q3Top& b) const {
        if (a.rev > b.rev) return true;
        if (a.rev < b.rev) return false;
        if (a.od < b.od) return true;
        if (a.od > b.od) return false;
        if (a.lk < b.lk) return true;
        if (a.lk > b.lk) return false;
        return a.sp < b.sp;
    }
};

struct MakeTop {
    const Q3Key* keys;
    const double* revs;

    __host__ __device__ Q3Top operator()(int64_t i) const {
        Q3Top out;
        Q3Key k = keys[i];
        out.rev = revs[i];
        out.lk = k.lk;
        out.od = k.od;
        out.sp = k.sp;
        return out;
    }
};

__global__ void q3_filter_project_kernel(
    const int64_t* __restrict__ l_orderkey,
    const double* __restrict__ l_extendedprice,
    const double* __restrict__ l_discount,
    const int32_t* __restrict__ l_shipdate_days,
    const int32_t* __restrict__ o_orderdate_days,
    const int32_t* __restrict__ o_shippriority,
    int32_t shipdate_lo_days,
    int32_t orderdate_hi_days,
    Q3Key* __restrict__ out_keys,
    double* __restrict__ out_revenue,
    unsigned long long* __restrict__ out_count,
    int64_t n
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }

    int32_t sd = l_shipdate_days[idx];
    int32_t od = o_orderdate_days[idx];

    if ((sd > shipdate_lo_days) && (od < orderdate_hi_days)) {
        unsigned long long pos = atomicAdd(out_count, 1ULL);

        Q3Key k;
        k.lk = l_orderkey[idx];
        k.od = od;
        k.sp = o_shippriority[idx];
        k.pad = 0;

        double price = l_extendedprice[idx];
        double disc = l_discount[idx];

        out_keys[pos] = k;
        out_revenue[pos] = price * (1.0 - disc);
    }
}

__global__ void q3_write_top_kernel(
    const Q3Top* __restrict__ top,
    int64_t* __restrict__ out_lk,
    double* __restrict__ out_rev,
    int32_t* __restrict__ out_od,
    int32_t* __restrict__ out_sp,
    int64_t k
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < k) {
        Q3Top t = top[idx];
        out_lk[idx] = t.lk;
        out_rev[idx] = t.rev;
        out_od[idx] = t.od;
        out_sp[idx] = t.sp;
    }
}

std::vector<torch::Tensor> q3_launcher(
    torch::Tensor l_orderkey,
    torch::Tensor l_extendedprice,
    torch::Tensor l_discount,
    torch::Tensor l_shipdate_days,
    torch::Tensor o_orderdate_days,
    torch::Tensor o_shippriority,
    int64_t shipdate_lo_days,
    int64_t orderdate_hi_days,
    int64_t top_n
) {
    TORCH_CHECK(l_orderkey.is_cuda(), "l_orderkey must be CUDA");
    TORCH_CHECK(l_extendedprice.is_cuda(), "l_extendedprice must be CUDA");
    TORCH_CHECK(l_discount.is_cuda(), "l_discount must be CUDA");
    TORCH_CHECK(l_shipdate_days.is_cuda(), "l_shipdate_days must be CUDA");
    TORCH_CHECK(o_orderdate_days.is_cuda(), "o_orderdate_days must be CUDA");
    TORCH_CHECK(o_shippriority.is_cuda(), "o_shippriority must be CUDA");

    TORCH_CHECK(l_orderkey.scalar_type() == torch::kInt64, "l_orderkey must be int64");
    TORCH_CHECK(l_extendedprice.scalar_type() == torch::kFloat64, "l_extendedprice must be float64");
    TORCH_CHECK(l_discount.scalar_type() == torch::kFloat64, "l_discount must be float64");
    TORCH_CHECK(l_shipdate_days.scalar_type() == torch::kInt32, "l_shipdate_days must be int32");
    TORCH_CHECK(o_orderdate_days.scalar_type() == torch::kInt32, "o_orderdate_days must be int32");
    TORCH_CHECK(o_shippriority.scalar_type() == torch::kInt32, "o_shippriority must be int32");

    TORCH_CHECK(l_orderkey.dim() == 1, "inputs must be 1D");
    int64_t n = l_orderkey.numel();
    TORCH_CHECK(l_extendedprice.numel() == n, "size mismatch");
    TORCH_CHECK(l_discount.numel() == n, "size mismatch");
    TORCH_CHECK(l_shipdate_days.numel() == n, "size mismatch");
    TORCH_CHECK(o_orderdate_days.numel() == n, "size mismatch");
    TORCH_CHECK(o_shippriority.numel() == n, "size mismatch");

    c10::cuda::CUDAGuard device_guard(l_orderkey.device());

    l_orderkey = l_orderkey.contiguous();
    l_extendedprice = l_extendedprice.contiguous();
    l_discount = l_discount.contiguous();
    l_shipdate_days = l_shipdate_days.contiguous();
    o_orderdate_days = o_orderdate_days.contiguous();
    o_shippriority = o_shippriority.contiguous();

    auto key_opts = l_orderkey.options().dtype(torch::kInt64);
    auto rev_opts = l_extendedprice.options().dtype(torch::kFloat64);
    auto date_opts = l_shipdate_days.options().dtype(torch::kInt32);

    if (n == 0 || top_n <= 0) {
        return {
            torch::empty({0}, key_opts),
            torch::empty({0}, rev_opts),
            torch::empty({0}, date_opts),
            torch::empty({0}, date_opts)
        };
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    thrust::device_vector<Q3Key> keys_tmp(static_cast<size_t>(n));
    thrust::device_vector<double> rev_tmp(static_cast<size_t>(n));

    auto counter = torch::zeros({1}, l_orderkey.options().dtype(torch::kInt64));

    int blocks = static_cast<int>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    q3_filter_project_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
        l_orderkey.data_ptr<int64_t>(),
        l_extendedprice.data_ptr<double>(),
        l_discount.data_ptr<double>(),
        l_shipdate_days.data_ptr<int32_t>(),
        o_orderdate_days.data_ptr<int32_t>(),
        o_shippriority.data_ptr<int32_t>(),
        static_cast<int32_t>(shipdate_lo_days),
        static_cast<int32_t>(orderdate_hi_days),
        thrust::raw_pointer_cast(keys_tmp.data()),
        thrust::raw_pointer_cast(rev_tmp.data()),
        reinterpret_cast<unsigned long long*>(counter.data_ptr<int64_t>()),
        n
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    int64_t m = 0;
    cudaMemcpyAsync(&m, counter.data_ptr<int64_t>(), sizeof(int64_t), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    if (m == 0) {
        return {
            torch::empty({0}, key_opts),
            torch::empty({0}, rev_opts),
            torch::empty({0}, date_opts),
            torch::empty({0}, date_opts)
        };
    }

    auto exec = thrust::cuda::par.on(stream);

    thrust::sort_by_key(
        exec,
        keys_tmp.begin(),
        keys_tmp.begin() + m,
        rev_tmp.begin(),
        Q3KeyLess()
    );

    thrust::device_vector<Q3Key> unique_keys(static_cast<size_t>(m));
    thrust::device_vector<double> unique_revs(static_cast<size_t>(m));

    auto reduce_end = thrust::reduce_by_key(
        exec,
        keys_tmp.begin(),
        keys_tmp.begin() + m,
        rev_tmp.begin(),
        unique_keys.begin(),
        unique_revs.begin(),
        Q3KeyEqual(),
        thrust::plus<double>()
    );

    int64_t g = static_cast<int64_t>(reduce_end.first - unique_keys.begin());
    int64_t k = top_n < g ? top_n : g;

    thrust::device_vector<Q3Top> top(static_cast<size_t>(g));
    thrust::transform(
        exec,
        thrust::make_counting_iterator<int64_t>(0),
        thrust::make_counting_iterator<int64_t>(g),
        top.begin(),
        MakeTop{thrust::raw_pointer_cast(unique_keys.data()), thrust::raw_pointer_cast(unique_revs.data())}
    );

    thrust::sort(
        exec,
        top.begin(),
        top.end(),
        Q3TopLess()
    );

    auto out_lk = torch::empty({k}, key_opts);
    auto out_rev = torch::empty({k}, rev_opts);
    auto out_od = torch::empty({k}, date_opts);
    auto out_sp = torch::empty({k}, date_opts);

    int write_blocks = static_cast<int>((k + BLOCK_SIZE - 1) / BLOCK_SIZE);
    q3_write_top_kernel<<<write_blocks, BLOCK_SIZE, 0, stream>>>(
        thrust::raw_pointer_cast(top.data()),
        out_lk.data_ptr<int64_t>(),
        out_rev.data_ptr<double>(),
        out_od.data_ptr<int32_t>(),
        out_sp.data_ptr<int32_t>(),
        k
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    cudaStreamSynchronize(stream);

    return {out_lk, out_rev, out_od, out_sp};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q3_launcher", &q3_launcher, "TPC-H Q3 fused filter/project/group/topN CUDA launcher");
}
'''


def _load_cuda() -> Any:
    """Compile the CUDA extension once at module import.

    The device code runs the tensor hot path on GPU: a fused filter/project
    kernel, followed by Thrust GPU sort/reduce and GPU top-N ordering. This is
    faster than eager Torch for this memory-heavy core because it avoids mask
    materialization, 2-D key stacking, scatter_add temporaries, and Python-level
    kernel orchestration in the aggregation path.
    """
    tmpdir = tempfile.mkdtemp(prefix="q3_cuda_")
    cu_path = os.path.join(tmpdir, "_q3_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q3_cuda_ext_core_fixed",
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
    """Run the numeric Q3 hot path on GPU via handwritten CUDA.

    The CUDA extension fuses date filtering and revenue projection into one
    coalesced GPU pass, compacting only rows that satisfy both predicates.
    Grouping runs on GPU by sorting compacted composite keys
    ``(l_orderkey, o_orderdate, o_shippriority)`` and reducing adjacent revenues.
    Final ordering is also on GPU, returning tensors with the same layout and
    dtypes as the reference.
    """
    lk_t, rev_t, od_t, sp_t = _EXT.q3_launcher(
        l_orderkey,
        l_extendedprice,
        l_discount,
        l_shipdate_days,
        o_orderdate_days,
        o_shippriority,
        int(shipdate_lo_days),
        int(orderdate_hi_days),
        int(top_n),
    )
    return lk_t, rev_t, od_t, sp_t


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
