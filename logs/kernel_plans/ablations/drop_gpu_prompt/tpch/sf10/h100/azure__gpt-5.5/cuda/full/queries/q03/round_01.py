import os
import tempfile
from typing import Optional

import cudf
import pandas as pd
import torch
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

#define AGG_BLOCK_SIZE 256
#define TOP_BLOCK_SIZE 128
#define TOPK 10
#define ITEMS_PER_THREAD 8
#define ITEMS_PER_BLOCK (TOP_BLOCK_SIZE * ITEMS_PER_THREAD)

__device__ __forceinline__ bool q3_better(
    const double rev_a,
    const int32_t date_a,
    const int64_t key_a,
    const int32_t sp_a,
    const unsigned char valid_a,
    const double rev_b,
    const int32_t date_b,
    const int64_t key_b,
    const int32_t sp_b,
    const unsigned char valid_b
) {
    if (!valid_a) return false;
    if (!valid_b) return true;
    if (rev_a > rev_b) return true;
    if (rev_a < rev_b) return false;
    if (date_a < date_b) return true;
    if (date_a > date_b) return false;
    if (key_a < key_b) return true;
    if (key_a > key_b) return false;
    return sp_a < sp_b;
}

__device__ __forceinline__ void q3_insert_top(
    const double rev,
    const int32_t date,
    const int64_t key,
    const int32_t sp,
    const unsigned char cand_valid,
    double local_rev[TOPK],
    int32_t local_date[TOPK],
    int64_t local_key[TOPK],
    int32_t local_sp[TOPK],
    unsigned char local_valid[TOPK]
) {
    if (!cand_valid) return;

    int pos = -1;
    #pragma unroll
    for (int i = 0; i < TOPK; ++i) {
        if (q3_better(
                rev, date, key, sp, 1,
                local_rev[i], local_date[i], local_key[i], local_sp[i], local_valid[i]
            )) {
            pos = i;
            break;
        }
    }

    if (pos >= 0) {
        #pragma unroll
        for (int j = TOPK - 1; j > 0; --j) {
            if (j > pos) {
                local_rev[j] = local_rev[j - 1];
                local_date[j] = local_date[j - 1];
                local_key[j] = local_key[j - 1];
                local_sp[j] = local_sp[j - 1];
                local_valid[j] = local_valid[j - 1];
            }
        }
        local_rev[pos] = rev;
        local_date[pos] = date;
        local_key[pos] = key;
        local_sp[pos] = sp;
        local_valid[pos] = 1;
    }
}

__global__ void q3_dense_aggregate_kernel(
    const int64_t* __restrict__ l_orderkey,
    const double* __restrict__ l_extendedprice,
    const double* __restrict__ l_discount,
    const int32_t* __restrict__ l_shipdate_days,
    double* __restrict__ revenue_by_key,
    int32_t* __restrict__ count_by_key,
    const int32_t shipdate_lo_days,
    const int64_t n_rows,
    const int64_t n_keys
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    bool keep = false;
    int64_t key = -1;
    double my_rev = 0.0;

    if (idx < n_rows) {
        const int32_t ship_day = l_shipdate_days[idx];
        key = l_orderkey[idx];
        keep = (ship_day > shipdate_lo_days) && (key >= 0) && (key < n_keys);

        if (keep) {
            const double price = l_extendedprice[idx];
            const double disc = l_discount[idx];
            my_rev = price * (1.0 - disc);
        }
    }

    /*
      Warp-combine adjacent/equal orderkeys before global atomics.  TPC-H lineitem
      is typically clustered by orderkey, so this turns several per-lineitem
      atomics into one atomicAdd per warp/key group while preserving fp64 revenue.
    */
    const unsigned active = __ballot_sync(0xffffffffu, keep);
    if (keep) {
        const int lane = threadIdx.x & 31;
        const unsigned same = __match_any_sync(active, static_cast<unsigned long long>(key));
        const int leader = __ffs(same) - 1;

        if (lane == leader) {
            double sum_rev = 0.0;
            int sum_count = 0;
            unsigned m = same;
            while (m != 0u) {
                const int src_lane = __ffs(m) - 1;
                sum_rev += __shfl_sync(same, my_rev, src_lane);
                sum_count += 1;
                m &= (m - 1u);
            }
            atomicAdd(revenue_by_key + key, sum_rev);
            atomicAdd(count_by_key + key, sum_count);
        }
    }
}

__global__ void q3_top_stage1_kernel(
    const int64_t* __restrict__ eligible_orderkey,
    const int32_t* __restrict__ orderdate_days,
    const int32_t* __restrict__ shippriority,
    const double* __restrict__ revenue_by_key,
    const int32_t* __restrict__ count_by_key,
    const int64_t n_orders,
    const int64_t n_keys,
    double* __restrict__ cand_rev,
    int64_t* __restrict__ cand_key,
    int32_t* __restrict__ cand_date,
    int32_t* __restrict__ cand_sp,
    int32_t* __restrict__ cand_valid
) {
    __shared__ double s_rev[TOP_BLOCK_SIZE * TOPK];
    __shared__ int64_t s_key[TOP_BLOCK_SIZE * TOPK];
    __shared__ int32_t s_date[TOP_BLOCK_SIZE * TOPK];
    __shared__ int32_t s_sp[TOP_BLOCK_SIZE * TOPK];
    __shared__ unsigned char s_valid[TOP_BLOCK_SIZE * TOPK];

    double local_rev[TOPK];
    int64_t local_key[TOPK];
    int32_t local_date[TOPK];
    int32_t local_sp[TOPK];
    unsigned char local_valid[TOPK];

    #pragma unroll
    for (int i = 0; i < TOPK; ++i) {
        local_rev[i] = 0.0;
        local_key[i] = 0;
        local_date[i] = 0;
        local_sp[i] = 0;
        local_valid[i] = 0;
    }

    const int tid = threadIdx.x;
    const int64_t block_start = static_cast<int64_t>(blockIdx.x) * ITEMS_PER_BLOCK;

    #pragma unroll
    for (int item = 0; item < ITEMS_PER_THREAD; ++item) {
        const int64_t idx = block_start + static_cast<int64_t>(item) * blockDim.x + tid;
        if (idx < n_orders) {
            const int64_t key = eligible_orderkey[idx];
            if (key >= 0 && key < n_keys && count_by_key[key] > 0) {
                const double rev = revenue_by_key[key];
                const int32_t dt = orderdate_days[idx];
                const int32_t sp = shippriority[idx];
                q3_insert_top(
                    rev, dt, key, sp, 1,
                    local_rev, local_date, local_key, local_sp, local_valid
                );
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < TOPK; ++i) {
        const int off = tid * TOPK + i;
        s_rev[off] = local_rev[i];
        s_key[off] = local_key[i];
        s_date[off] = local_date[i];
        s_sp[off] = local_sp[i];
        s_valid[off] = local_valid[i];
    }
    __syncthreads();

    if (tid == 0) {
        double best_rev[TOPK];
        int64_t best_key[TOPK];
        int32_t best_date[TOPK];
        int32_t best_sp[TOPK];
        unsigned char best_valid[TOPK];

        #pragma unroll
        for (int i = 0; i < TOPK; ++i) {
            best_rev[i] = 0.0;
            best_key[i] = 0;
            best_date[i] = 0;
            best_sp[i] = 0;
            best_valid[i] = 0;
        }

        for (int off = 0; off < TOP_BLOCK_SIZE * TOPK; ++off) {
            q3_insert_top(
                s_rev[off], s_date[off], s_key[off], s_sp[off], s_valid[off],
                best_rev, best_date, best_key, best_sp, best_valid
            );
        }

        const int64_t out_base = static_cast<int64_t>(blockIdx.x) * TOPK;
        #pragma unroll
        for (int i = 0; i < TOPK; ++i) {
            cand_rev[out_base + i] = best_rev[i];
            cand_key[out_base + i] = best_key[i];
            cand_date[out_base + i] = best_date[i];
            cand_sp[out_base + i] = best_sp[i];
            cand_valid[out_base + i] = static_cast<int32_t>(best_valid[i]);
        }
    }
}

__global__ void q3_top_stage2_kernel(
    const double* __restrict__ cand_rev,
    const int64_t* __restrict__ cand_key,
    const int32_t* __restrict__ cand_date,
    const int32_t* __restrict__ cand_sp,
    const int32_t* __restrict__ cand_valid,
    const int64_t n_candidates,
    const int32_t requested_top_n,
    int64_t* __restrict__ out_key,
    double* __restrict__ out_rev,
    int32_t* __restrict__ out_date,
    int32_t* __restrict__ out_sp,
    int32_t* __restrict__ out_count
) {
    __shared__ double s_rev[TOP_BLOCK_SIZE * TOPK];
    __shared__ int64_t s_key[TOP_BLOCK_SIZE * TOPK];
    __shared__ int32_t s_date[TOP_BLOCK_SIZE * TOPK];
    __shared__ int32_t s_sp[TOP_BLOCK_SIZE * TOPK];
    __shared__ unsigned char s_valid[TOP_BLOCK_SIZE * TOPK];

    double local_rev[TOPK];
    int64_t local_key[TOPK];
    int32_t local_date[TOPK];
    int32_t local_sp[TOPK];
    unsigned char local_valid[TOPK];

    #pragma unroll
    for (int i = 0; i < TOPK; ++i) {
        local_rev[i] = 0.0;
        local_key[i] = 0;
        local_date[i] = 0;
        local_sp[i] = 0;
        local_valid[i] = 0;
    }

    const int tid = threadIdx.x;
    for (int64_t idx = tid; idx < n_candidates; idx += blockDim.x) {
        if (cand_valid[idx] != 0) {
            q3_insert_top(
                cand_rev[idx], cand_date[idx], cand_key[idx], cand_sp[idx], 1,
                local_rev, local_date, local_key, local_sp, local_valid
            );
        }
    }

    #pragma unroll
    for (int i = 0; i < TOPK; ++i) {
        const int off = tid * TOPK + i;
        s_rev[off] = local_rev[i];
        s_key[off] = local_key[i];
        s_date[off] = local_date[i];
        s_sp[off] = local_sp[i];
        s_valid[off] = local_valid[i];
    }
    __syncthreads();

    if (tid == 0) {
        double best_rev[TOPK];
        int64_t best_key[TOPK];
        int32_t best_date[TOPK];
        int32_t best_sp[TOPK];
        unsigned char best_valid[TOPK];

        #pragma unroll
        for (int i = 0; i < TOPK; ++i) {
            best_rev[i] = 0.0;
            best_key[i] = 0;
            best_date[i] = 0;
            best_sp[i] = 0;
            best_valid[i] = 0;
        }

        for (int off = 0; off < TOP_BLOCK_SIZE * TOPK; ++off) {
            q3_insert_top(
                s_rev[off], s_date[off], s_key[off], s_sp[off], s_valid[off],
                best_rev, best_date, best_key, best_sp, best_valid
            );
        }

        const int limit = requested_top_n < TOPK ? requested_top_n : TOPK;
        int produced = 0;
        for (int i = 0; i < limit; ++i) {
            if (best_valid[i]) {
                out_key[i] = best_key[i];
                out_rev[i] = best_rev[i];
                out_date[i] = best_date[i];
                out_sp[i] = best_sp[i];
                produced += 1;
            }
        }
        *out_count = produced;
    }
}

void q3_aggregate_launcher(
    torch::Tensor l_orderkey,
    torch::Tensor l_extendedprice,
    torch::Tensor l_discount,
    torch::Tensor l_shipdate_days,
    torch::Tensor revenue_by_key,
    torch::Tensor count_by_key,
    int32_t shipdate_lo_days
) {
    TORCH_CHECK(l_orderkey.scalar_type() == torch::kInt64, "l_orderkey must be int64");
    TORCH_CHECK(l_extendedprice.scalar_type() == torch::kFloat64, "l_extendedprice must be float64");
    TORCH_CHECK(l_discount.scalar_type() == torch::kFloat64, "l_discount must be float64");
    TORCH_CHECK(l_shipdate_days.scalar_type() == torch::kInt32, "l_shipdate_days must be int32");
    TORCH_CHECK(revenue_by_key.scalar_type() == torch::kFloat64, "revenue_by_key must be float64");
    TORCH_CHECK(count_by_key.scalar_type() == torch::kInt32, "count_by_key must be int32");

    if (!l_orderkey.is_cuda()) l_orderkey = l_orderkey.cuda();
    if (!l_extendedprice.is_cuda()) l_extendedprice = l_extendedprice.cuda();
    if (!l_discount.is_cuda()) l_discount = l_discount.cuda();
    if (!l_shipdate_days.is_cuda()) l_shipdate_days = l_shipdate_days.cuda();
    if (!revenue_by_key.is_cuda()) revenue_by_key = revenue_by_key.cuda();
    if (!count_by_key.is_cuda()) count_by_key = count_by_key.cuda();

    l_orderkey = l_orderkey.contiguous();
    l_extendedprice = l_extendedprice.contiguous();
    l_discount = l_discount.contiguous();
    l_shipdate_days = l_shipdate_days.contiguous();
    revenue_by_key = revenue_by_key.contiguous();
    count_by_key = count_by_key.contiguous();

    const int64_t n_rows = l_orderkey.numel();
    const int64_t n_keys = revenue_by_key.numel();
    if (n_rows == 0 || n_keys == 0) return;

    const int blocks = static_cast<int>((n_rows + AGG_BLOCK_SIZE - 1) / AGG_BLOCK_SIZE);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    q3_dense_aggregate_kernel<<<blocks, AGG_BLOCK_SIZE, 0, stream>>>(
        l_orderkey.data_ptr<int64_t>(),
        l_extendedprice.data_ptr<double>(),
        l_discount.data_ptr<double>(),
        l_shipdate_days.data_ptr<int32_t>(),
        revenue_by_key.data_ptr<double>(),
        count_by_key.data_ptr<int32_t>(),
        shipdate_lo_days,
        n_rows,
        n_keys
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::vector<torch::Tensor> q3_top10_launcher(
    torch::Tensor eligible_orderkey,
    torch::Tensor orderdate_days,
    torch::Tensor shippriority,
    torch::Tensor revenue_by_key,
    torch::Tensor count_by_key,
    int64_t top_n
) {
    TORCH_CHECK(top_n >= 0 && top_n <= TOPK, "CUDA top path supports 0 <= top_n <= 10");
    TORCH_CHECK(eligible_orderkey.scalar_type() == torch::kInt64, "eligible_orderkey must be int64");
    TORCH_CHECK(orderdate_days.scalar_type() == torch::kInt32, "orderdate_days must be int32");
    TORCH_CHECK(shippriority.scalar_type() == torch::kInt32, "shippriority must be int32");
    TORCH_CHECK(revenue_by_key.scalar_type() == torch::kFloat64, "revenue_by_key must be float64");
    TORCH_CHECK(count_by_key.scalar_type() == torch::kInt32, "count_by_key must be int32");

    if (!eligible_orderkey.is_cuda()) eligible_orderkey = eligible_orderkey.cuda();
    if (!orderdate_days.is_cuda()) orderdate_days = orderdate_days.cuda();
    if (!shippriority.is_cuda()) shippriority = shippriority.cuda();
    if (!revenue_by_key.is_cuda()) revenue_by_key = revenue_by_key.cuda();
    if (!count_by_key.is_cuda()) count_by_key = count_by_key.cuda();

    eligible_orderkey = eligible_orderkey.contiguous();
    orderdate_days = orderdate_days.contiguous();
    shippriority = shippriority.contiguous();
    revenue_by_key = revenue_by_key.contiguous();
    count_by_key = count_by_key.contiguous();

    auto key_opts = eligible_orderkey.options().dtype(torch::kInt64);
    auto rev_opts = revenue_by_key.options().dtype(torch::kFloat64);
    auto i32_opts = orderdate_days.options().dtype(torch::kInt32);

    auto out_key = torch::empty({TOPK}, key_opts);
    auto out_rev = torch::empty({TOPK}, rev_opts);
    auto out_date = torch::empty({TOPK}, i32_opts);
    auto out_sp = torch::empty({TOPK}, i32_opts);
    auto out_count = torch::zeros({1}, i32_opts);

    const int64_t n_orders = eligible_orderkey.numel();
    const int64_t n_keys = revenue_by_key.numel();

    if (n_orders == 0 || n_keys == 0 || top_n == 0) {
        return {out_key, out_rev, out_date, out_sp, out_count};
    }

    const int64_t n_blocks64 = (n_orders + ITEMS_PER_BLOCK - 1) / ITEMS_PER_BLOCK;
    const int n_blocks = static_cast<int>(n_blocks64);
    const int64_t n_candidates = n_blocks64 * TOPK;

    auto cand_key = torch::empty({n_candidates}, key_opts);
    auto cand_rev = torch::empty({n_candidates}, rev_opts);
    auto cand_date = torch::empty({n_candidates}, i32_opts);
    auto cand_sp = torch::empty({n_candidates}, i32_opts);
    auto cand_valid = torch::empty({n_candidates}, i32_opts);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    q3_top_stage1_kernel<<<n_blocks, TOP_BLOCK_SIZE, 0, stream>>>(
        eligible_orderkey.data_ptr<int64_t>(),
        orderdate_days.data_ptr<int32_t>(),
        shippriority.data_ptr<int32_t>(),
        revenue_by_key.data_ptr<double>(),
        count_by_key.data_ptr<int32_t>(),
        n_orders,
        n_keys,
        cand_rev.data_ptr<double>(),
        cand_key.data_ptr<int64_t>(),
        cand_date.data_ptr<int32_t>(),
        cand_sp.data_ptr<int32_t>(),
        cand_valid.data_ptr<int32_t>()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    q3_top_stage2_kernel<<<1, TOP_BLOCK_SIZE, 0, stream>>>(
        cand_rev.data_ptr<double>(),
        cand_key.data_ptr<int64_t>(),
        cand_date.data_ptr<int32_t>(),
        cand_sp.data_ptr<int32_t>(),
        cand_valid.data_ptr<int32_t>(),
        n_candidates,
        static_cast<int32_t>(top_n),
        out_key.data_ptr<int64_t>(),
        out_rev.data_ptr<double>(),
        out_date.data_ptr<int32_t>(),
        out_sp.data_ptr<int32_t>(),
        out_count.data_ptr<int32_t>()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {out_key, out_rev, out_date, out_sp, out_count};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q3_aggregate_launcher", &q3_aggregate_launcher, "TPC-H Q3 dense revenue aggregation (CUDA)");
    m.def("q3_top10_launcher", &q3_top10_launcher, "TPC-H Q3 top-10 over eligible orders (CUDA)");
}
'''


def _load_cuda() -> object:
    """Compile the CUDA extension from the embedded .cu source on disk.

    The hot path kernels live in CUDA/C++ and are JIT-compiled by PyTorch's
    extension loader.  The source is written to a temporary real file because
    nvcc requires a filesystem path.
    """
    tmpdir = tempfile.mkdtemp(prefix="q3_cuda_")
    cu_path = os.path.join(tmpdir, "_q3_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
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


def _empty_result() -> cudf.DataFrame:
    """Create an empty result frame with the SQL output schema on the host/cuDF side."""
    return cudf.DataFrame(
        {
            "l_orderkey": cudf.Series([], dtype="int64"),
            "revenue": cudf.Series([], dtype="float64"),
            "o_orderdate": cudf.Series([], dtype="datetime64[s]"),
            "o_shippriority": cudf.Series([], dtype="int32"),
        }
    )


def _run_query_cudf_fallback(
    tables: dict[str, cudf.DataFrame],
    mktsegment: str,
    orderdate_hi_days: int,
    shipdate_lo_days: int,
    top_n: int,
) -> cudf.DataFrame:
    """cuDF fallback for non-standard LIMIT values.

    This path remains semantically equivalent for top_n values larger than the
    fixed CUDA top-k kernel.  cuDF performs joins/groupby/sort; it is used only
    outside the default TPC-H Q3 LIMIT 10 hot path.
    """
    if top_n <= 0:
        return _empty_result()

    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    cust_f = df_customer[df_customer["c_mktsegment"] == mktsegment][["c_custkey"]]

    o_days = (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")
    orders_f = df_orders.loc[
        o_days < orderdate_hi_days,
        ["o_orderkey", "o_custkey", "o_orderdate", "o_shippriority"],
    ]
    co = cust_f.merge(orders_f, left_on="c_custkey", right_on="o_custkey")
    if len(co) == 0:
        return _empty_result()

    l_days = (df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")
    li = df_lineitem.loc[
        l_days > shipdate_lo_days,
        ["l_orderkey", "l_extendedprice", "l_discount"],
    ].copy()
    if len(li) == 0:
        return _empty_result()

    li["revenue"] = li["l_extendedprice"] * (1.0 - li["l_discount"])
    li_g = li.groupby("l_orderkey", as_index=False).agg({"revenue": "sum"})

    joined = co.merge(li_g, left_on="o_orderkey", right_on="l_orderkey")
    if len(joined) == 0:
        return _empty_result()

    joined = joined.sort_values(
        ["revenue", "o_orderdate", "l_orderkey", "o_shippriority"],
        ascending=[False, True, True, True],
    ).head(top_n)

    return cudf.DataFrame(
        {
            "l_orderkey": joined["l_orderkey"].astype("int64"),
            "revenue": joined["revenue"].astype("float64"),
            "o_orderdate": joined["o_orderdate"].astype("datetime64[s]"),
            "o_shippriority": joined["o_shippriority"].astype("int32"),
        }
    ).reset_index(drop=True)


def _query_core(
    l_orderkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    eligible_orderkey: torch.Tensor,
    eligible_orderdate_days: torch.Tensor,
    eligible_shippriority: torch.Tensor,
    shipdate_lo_days: int,
    top_n: int,
    max_orderkey: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the bulk Q3 hot path in hand-written CUDA.

    CUDA does two GPU-side phases:
      1. Scan all lineitem rows once, applying l_shipdate > bound and computing
         revenue in registers.  A dense orderkey-indexed fp64 revenue array and
         int32 match-count array replace a variable groupby for this TPC-H key.
      2. Scan customer/date-eligible orders and reduce to the top 10 by
         revenue DESC, orderdate ASC in CUDA.

    This avoids the reference Torch mask materialization, stacked composite
    keys, torch.unique, scatter_add, and full tensor sorts for the common
    LIMIT 10 case.
    """
    if top_n <= 0 or eligible_orderkey.numel() == 0 or l_orderkey.numel() == 0:
        device = l_orderkey.device if l_orderkey.is_cuda else torch.device("cuda")
        k = 0
        return (
            torch.empty((k,), dtype=torch.int64, device=device),
            torch.empty((k,), dtype=torch.float64, device=device),
            torch.empty((k,), dtype=torch.int32, device=device),
            torch.empty((k,), dtype=torch.int32, device=device),
        )

    n_keys = int(max_orderkey) + 1
    revenue_by_key = torch.zeros((n_keys,), dtype=torch.float64, device=l_orderkey.device)
    count_by_key = torch.zeros((n_keys,), dtype=torch.int32, device=l_orderkey.device)

    _EXT.q3_aggregate_launcher(
        l_orderkey,
        l_extendedprice,
        l_discount,
        l_shipdate_days,
        revenue_by_key,
        count_by_key,
        int(shipdate_lo_days),
    )

    out_key, out_rev, out_date, out_sp, out_count = _EXT.q3_top10_launcher(
        eligible_orderkey,
        eligible_orderdate_days,
        eligible_shippriority,
        revenue_by_key,
        count_by_key,
        int(top_n),
    )

    k = int(out_count.cpu().item())
    return out_key[:k], out_rev[:k], out_date[:k], out_sp[:k]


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
        TPC-H Q3 - Shipping Priority.  cuDF handles the string market-segment
        filter and the much smaller customer->orders join with the order-date
        predicate pushed before the join.  The large lineitem scan, revenue
        projection, per-order aggregation, and LIMIT-10 selection run in
        hand-written CUDA.  The CUDA path is faster for the default query
        because it performs one coalesced lineitem pass, conditionally loads
        price/discount only for rows passing the shipdate predicate, aggregates
        into dense orderkey-indexed GPU arrays, and reduces only eligible
        orders to a tiny top-k result instead of materializing Torch masks,
        composite unique keys, scatter buffers, and full sorts.

    Params:
        tables (dict[str, cudf.DataFrame]): Input TPC-H tables keyed by name.
        mktsegment (str): Customer market segment filter.
        orderdate_hi (str): Exclusive upper bound on o_orderdate.
        shipdate_lo (str): Exclusive lower bound on l_shipdate.
        top_n (int): LIMIT value.  The optimized CUDA top-k path supports
            top_n <= 10; larger limits use a cuDF fallback for correctness.
    """
    if top_n <= 0:
        return _empty_result()

    orderdate_hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)

    if int(top_n) > 10:
        return _run_query_cudf_fallback(
            tables,
            mktsegment,
            orderdate_hi_days,
            shipdate_lo_days,
            int(top_n),
        )

    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    cust_f = df_customer[df_customer["c_mktsegment"] == mktsegment][["c_custkey"]]
    if len(cust_f) == 0:
        return _empty_result()

    o_days_all = (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")
    orders_f = df_orders.loc[
        o_days_all < orderdate_hi_days,
        ["o_orderkey", "o_custkey", "o_orderdate", "o_shippriority"],
    ]
    if len(orders_f) == 0:
        return _empty_result()

    co = cust_f.merge(orders_f, left_on="c_custkey", right_on="o_custkey")
    if len(co) == 0:
        return _empty_result()

    if len(df_lineitem) == 0:
        return _empty_result()

    max_orderkey = int(df_orders["o_orderkey"].max())

    l_shipdate_days = (df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")
    eligible_orderdate_days = (co["o_orderdate"].astype("int64") // 86400).astype("int32")

    l_orderkey_t = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64)
    l_extendedprice_t = torch.as_tensor(
        df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64
    )
    l_discount_t = torch.as_tensor(df_lineitem["l_discount"].to_cupy(), dtype=torch.float64)
    l_shipdate_days_t = torch.as_tensor(l_shipdate_days.to_cupy(), dtype=torch.int32)

    eligible_orderkey_t = torch.as_tensor(co["o_orderkey"].to_cupy(), dtype=torch.int64)
    eligible_orderdate_days_t = torch.as_tensor(
        eligible_orderdate_days.to_cupy(), dtype=torch.int32
    )
    eligible_shippriority_t = torch.as_tensor(
        co["o_shippriority"].to_cupy(), dtype=torch.int32
    )

    lk_t, rev_t, od_t, sp_t = _query_core(
        l_orderkey_t,
        l_extendedprice_t,
        l_discount_t,
        l_shipdate_days_t,
        eligible_orderkey_t,
        eligible_orderdate_days_t,
        eligible_shippriority_t,
        shipdate_lo_days,
        int(top_n),
        max_orderkey,
    )

    if lk_t.numel() == 0:
        return _empty_result()

    od_series = cudf.Series(od_t.to(torch.int64) * 86400).astype("datetime64[s]")

    return cudf.DataFrame(
        {
            "l_orderkey": lk_t,
            "revenue": rev_t,
            "o_orderdate": od_series,
            "o_shippriority": sp_t,
        }
    )
