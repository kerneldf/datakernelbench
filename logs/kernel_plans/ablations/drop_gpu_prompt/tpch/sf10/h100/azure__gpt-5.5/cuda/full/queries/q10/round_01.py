import os
import tempfile
from types import ModuleType

import cudf
import pandas as pd
import torch
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cstdint>
#include <cuda_runtime.h>

#define BLOCK_SIZE 256
#define HASH_SIZE 1024

__device__ __forceinline__ unsigned long long q10_mix64(unsigned long long x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

__global__ void q10_aggregate_kernel(
    const int64_t* __restrict__ custkey_ptr,
    const double* __restrict__ price_ptr,
    const double* __restrict__ discount_ptr,
    double* __restrict__ out_ptr,
    int64_t n_rows,
    int64_t n_buckets
) {
    __shared__ unsigned long long sh_keys[HASH_SIZE];
    __shared__ double sh_vals[HASH_SIZE];

    const unsigned long long EMPTY_KEY = 0x8000000000000000ULL;
    const int tid = threadIdx.x;

    for (int i = tid; i < HASH_SIZE; i += blockDim.x) {
        sh_keys[i] = EMPTY_KEY;
        sh_vals[i] = 0.0;
    }
    __syncthreads();

    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;
    if (idx < n_rows) {
        const int64_t key_s = custkey_ptr[idx];
        if (key_s >= 0 && key_s < n_buckets) {
            const double revenue = price_ptr[idx] * (1.0 - discount_ptr[idx]);
            const unsigned long long key = static_cast<unsigned long long>(key_s);
            unsigned int slot = static_cast<unsigned int>(q10_mix64(key)) & (HASH_SIZE - 1);

            while (true) {
                unsigned long long old = atomicCAS(&sh_keys[slot], EMPTY_KEY, key);
                if (old == EMPTY_KEY || old == key) {
                    atomicAdd(&sh_vals[slot], revenue);
                    break;
                }
                slot = (slot + 1) & (HASH_SIZE - 1);
            }
        }
    }

    __syncthreads();

    for (int i = tid; i < HASH_SIZE; i += blockDim.x) {
        const unsigned long long key = sh_keys[i];
        if (key != EMPTY_KEY) {
            const int64_t key_s = static_cast<int64_t>(key);
            if (key_s >= 0 && key_s < n_buckets) {
                atomicAdd(out_ptr + key_s, sh_vals[i]);
            }
        }
    }
}

torch::Tensor q10_aggregate_launcher(
    torch::Tensor custkey,
    torch::Tensor price,
    torch::Tensor discount,
    int64_t n_buckets
) {
    TORCH_CHECK(custkey.is_cuda(), "custkey must be a CUDA tensor");
    TORCH_CHECK(price.is_cuda(), "price must be a CUDA tensor");
    TORCH_CHECK(discount.is_cuda(), "discount must be a CUDA tensor");
    TORCH_CHECK(custkey.scalar_type() == torch::kInt64, "custkey must be int64");
    TORCH_CHECK(price.scalar_type() == torch::kFloat64, "price must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(custkey.numel() == price.numel(), "custkey and price length mismatch");
    TORCH_CHECK(custkey.numel() == discount.numel(), "custkey and discount length mismatch");
    TORCH_CHECK(n_buckets >= 0, "n_buckets must be non-negative");

    custkey = custkey.contiguous();
    price = price.contiguous();
    discount = discount.contiguous();

    auto out = torch::zeros({n_buckets}, price.options().dtype(torch::kFloat64));
    const int64_t n_rows = price.numel();
    if (n_rows == 0 || n_buckets == 0) {
        return out;
    }

    const int blocks = static_cast<int>((n_rows + BLOCK_SIZE - 1) / BLOCK_SIZE);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    q10_aggregate_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
        custkey.data_ptr<int64_t>(),
        price.data_ptr<double>(),
        discount.data_ptr<double>(),
        out.data_ptr<double>(),
        n_rows,
        n_buckets
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q10_aggregate_launcher", &q10_aggregate_launcher, "TPC-H Q10 dense customer revenue aggregation (CUDA)");
}
'''


def _load_cuda() -> ModuleType:
    """Compile the CUDA extension from the in-module source string.

    Runs on the host at import time.  The hot aggregation kernel is compiled by
    NVCC for H100/sm_90 and later called from Python with CUDA tensors.
    """
    tmpdir = tempfile.mkdtemp(prefix="q10_cuda_")
    cu_path = os.path.join(tmpdir, "_q10_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q10_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


_EXT: ModuleType = _load_cuda()


def _aggregate_revenue_cuda(
    c_custkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    n_buckets: int,
) -> torch.Tensor:
    """Aggregate joined line revenue into a dense customer-key vector on GPU.

    The CUDA kernel performs the memory-bound projection
    ``extendedprice * (1 - discount)`` and aggregation in one pass over the
    compact join result.  A per-block shared-memory hash table combines rows for
    the same customer before flushing to global memory, reducing global atomic
    traffic versus a naive per-row atomic approach.
    """
    if not c_custkey.is_cuda:
        c_custkey = c_custkey.cuda()
    if not l_extendedprice.is_cuda:
        l_extendedprice = l_extendedprice.cuda()
    if not l_discount.is_cuda:
        l_discount = l_discount.cuda()

    if c_custkey.dtype != torch.int64:
        c_custkey = c_custkey.to(dtype=torch.int64)
    if l_extendedprice.dtype != torch.float64:
        l_extendedprice = l_extendedprice.to(dtype=torch.float64)
    if l_discount.dtype != torch.float64:
        l_discount = l_discount.to(dtype=torch.float64)

    return _EXT.q10_aggregate_launcher(
        c_custkey,
        l_extendedprice,
        l_discount,
        int(n_buckets),
    )


def _query_core(
    c_custkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compatibility core: CUDA dense aggregation, then compact positive groups.

    Runs the revenue aggregation in the handwritten CUDA extension and uses
    PyTorch only to compact the dense result to ``(unique_keys, revenue)``.
    This replaces the reference eager ``torch.unique`` + ``scatter_add`` groupby
    with a fused CUDA projection/aggregation pass.
    """
    if c_custkey.numel() == 0:
        device = l_extendedprice.device if l_extendedprice.is_cuda else torch.device("cuda")
        return (
            torch.empty((0,), dtype=torch.int64, device=device),
            torch.empty((0,), dtype=torch.float64, device=device),
        )

    if not c_custkey.is_cuda:
        c_custkey = c_custkey.cuda()
    n_buckets = int(torch.max(c_custkey).item()) + 1
    revenue_by_key = _aggregate_revenue_cuda(
        c_custkey,
        l_extendedprice,
        l_discount,
        n_buckets,
    )
    keys = torch.nonzero(revenue_by_key > 0.0, as_tuple=False).flatten().to(torch.int64)
    return keys, revenue_by_key[keys]


def run_query(
    tables: dict[str, cudf.DataFrame],
    orderdate_lo: str = "1993-10-01",
    orderdate_hi: str = "1994-01-01",
    returnflag_val: str = "R",
    top_n: int = 20,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT c_custkey, c_name,
               sum(l_extendedprice * (1 - l_discount)) AS revenue,
               c_acctbal, n_name, c_address, c_phone, c_comment
        FROM customer, orders, lineitem, nation
        WHERE c_custkey = o_custkey
          AND l_orderkey = o_orderkey
          AND o_orderdate >= CAST('1993-10-01' AS date)
          AND o_orderdate < CAST('1994-01-01' AS date)
          AND l_returnflag = 'R'
          AND c_nationkey = n_nationkey
        GROUP BY c_custkey, c_name, c_acctbal, c_phone,
                 n_name, c_address, c_comment
        ORDER BY revenue DESC
        LIMIT 20;

    Description:
        TPC-H Q10 returned-item reporting. cuDF performs the relational work
        that is well suited to its hash join/string engine: date and returnflag
        filters, the lineitem-orders join, and the small final customer/nation
        lookups for descriptive string columns.  The large numeric hot path is
        rewritten: instead of joining every qualifying row to customer before
        grouping and then using eager Torch ``unique``/``scatter_add``, this
        plan joins only lineitem to filtered orders, then runs one handwritten
        CUDA aggregation pass over the compact join result.  The CUDA kernel
        fuses revenue projection with customer-key aggregation and uses a
        shared-memory per-block hash table to cut global atomic traffic.  Only
        the top customer keys are joined back to customer/nation, avoiding a
        large unnecessary customer join before aggregation.

    Params:
        tables (dict[str, cudf.DataFrame]): TPC-H input tables.
        orderdate_lo (str): inclusive lower bound for o_orderdate.
        orderdate_hi (str): exclusive upper bound for o_orderdate.
        returnflag_val (str): lineitem return flag filter.
        top_n (int): number of top customers to return.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]
    df_nation = tables["nation"]

    lo_days = int(pd.to_datetime(orderdate_lo).timestamp() // 86400)
    hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)

    o_days = (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")
    orders_f = df_orders[(o_days >= lo_days) & (o_days < hi_days)][
        ["o_orderkey", "o_custkey"]
    ]

    lineitem_f = df_lineitem[df_lineitem["l_returnflag"] == returnflag_val][
        ["l_orderkey", "l_extendedprice", "l_discount"]
    ]

    joined = lineitem_f.merge(
        orders_f,
        left_on="l_orderkey",
        right_on="o_orderkey",
        how="inner",
    )

    n_buckets = int(df_customer["c_custkey"].max()) + 1

    revenue_by_key = _aggregate_revenue_cuda(
        torch.as_tensor(joined["o_custkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(joined["l_discount"].to_cupy(), dtype=torch.float64),
        n_buckets,
    )

    positive_keys = torch.nonzero(revenue_by_key > 0.0, as_tuple=False).flatten().to(torch.int64)
    positive_revenue = revenue_by_key[positive_keys]

    k = min(int(top_n), positive_revenue.shape[0])
    top_rev, top_pos = torch.topk(positive_revenue, k)
    top_keys = positive_keys[top_pos].to(torch.int64)

    agg_df = cudf.DataFrame(
        {
            "c_custkey": top_keys,
            "revenue": top_rev,
        }
    )

    cust_cols = df_customer[
        [
            "c_custkey",
            "c_name",
            "c_acctbal",
            "c_phone",
            "c_address",
            "c_comment",
            "c_nationkey",
        ]
    ]
    agg_df = agg_df.merge(cust_cols, on="c_custkey", how="inner")

    agg_df = agg_df.merge(
        df_nation[["n_nationkey", "n_name"]],
        left_on="c_nationkey",
        right_on="n_nationkey",
        how="inner",
    )

    agg_df = agg_df.sort_values("revenue", ascending=False).head(int(top_n))

    result = cudf.DataFrame(
        {
            "c_custkey": agg_df["c_custkey"].reset_index(drop=True),
            "c_name": agg_df["c_name"].reset_index(drop=True),
            "revenue": agg_df["revenue"].reset_index(drop=True),
            "c_acctbal": agg_df["c_acctbal"].reset_index(drop=True),
            "n_name": agg_df["n_name"].reset_index(drop=True),
            "c_address": agg_df["c_address"].reset_index(drop=True),
            "c_phone": agg_df["c_phone"].reset_index(drop=True),
            "c_comment": agg_df["c_comment"].reset_index(drop=True),
        }
    )
    return result
