import os
import tempfile
import torch
import cudf
from typing import Tuple
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 256

// Kernel 1: compute sum and count of c_acctbal where in_mask & c_acctbal > 0
__global__ void q22_avg_kernel(
    const double* __restrict__ acctbal,
    const bool* __restrict__ in_mask,
    double* __restrict__ out_sum,
    int64_t* __restrict__ out_count,
    int64_t n
) {
    __shared__ double s_sum[BLOCK_SIZE];
    __shared__ int64_t s_cnt[BLOCK_SIZE];
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    double v = 0.0;
    int64_t c = 0;
    if (idx < n) {
        bool m = in_mask[idx];
        double a = acctbal[idx];
        if (m && a > 0.0) {
            v = a;
            c = 1;
        }
    }
    s_sum[threadIdx.x] = v;
    s_cnt[threadIdx.x] = c;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
            s_cnt[threadIdx.x] += s_cnt[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        atomicAdd(out_sum, s_sum[0]);
        atomicAdd((unsigned long long*)out_count, (unsigned long long)s_cnt[0]);
    }
}

// Binary search on sorted array; returns true if key found
__device__ __forceinline__ bool binsearch(const int64_t* __restrict__ arr, int64_t n, int64_t key) {
    int64_t lo = 0, hi = n;
    while (lo < hi) {
        int64_t mid = (lo + hi) >> 1;
        int64_t v = arr[mid];
        if (v < key) lo = mid + 1;
        else hi = mid;
    }
    if (lo < n && arr[lo] == key) return true;
    return false;
}

// Kernel 2: fused outer filter + group-by aggregation.
// For each customer: if in_mask && acctbal > avg && NOT EXISTS in orders,
// atomic-add into per-group buffers indexed by cntrycode.
// We allocate buffers sized to (max_cntrycode + 1) which is small (<=99).
__global__ void q22_group_kernel(
    const int64_t* __restrict__ custkey,
    const double* __restrict__ acctbal,
    const int32_t* __restrict__ cntrycode,
    const bool* __restrict__ in_mask,
    const int64_t* __restrict__ sorted_okeys,
    int64_t n_okeys,
    double avg_val,
    int64_t* __restrict__ group_count,
    double* __restrict__ group_sum,
    int32_t n_groups,
    int64_t n
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    bool m = in_mask[idx];
    if (!m) return;
    double a = acctbal[idx];
    if (!(a > avg_val)) return;
    int64_t ck = custkey[idx];
    bool has_order = binsearch(sorted_okeys, n_okeys, ck);
    if (has_order) return;
    int32_t code = cntrycode[idx];
    if (code < 0 || code >= n_groups) return;
    atomicAdd((unsigned long long*)&group_count[code], (unsigned long long)1);
    atomicAdd(&group_sum[code], a);
}

std::vector<torch::Tensor> q22_avg(
    torch::Tensor acctbal,
    torch::Tensor in_mask
) {
    TORCH_CHECK(acctbal.scalar_type() == torch::kFloat64);
    TORCH_CHECK(in_mask.scalar_type() == torch::kBool);
    acctbal = acctbal.contiguous();
    in_mask = in_mask.contiguous();
    int64_t n = acctbal.numel();
    auto opts_d = torch::TensorOptions().dtype(torch::kFloat64).device(acctbal.device());
    auto opts_i = torch::TensorOptions().dtype(torch::kInt64).device(acctbal.device());
    auto out_sum = torch::zeros({1}, opts_d);
    auto out_count = torch::zeros({1}, opts_i);
    int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    if (blocks > 0) {
        q22_avg_kernel<<<blocks, BLOCK_SIZE>>>(
            acctbal.data_ptr<double>(),
            in_mask.data_ptr<bool>(),
            out_sum.data_ptr<double>(),
            out_count.data_ptr<int64_t>(),
            n
        );
    }
    return {out_sum, out_count};
}

std::vector<torch::Tensor> q22_group(
    torch::Tensor custkey,
    torch::Tensor acctbal,
    torch::Tensor cntrycode,
    torch::Tensor in_mask,
    torch::Tensor sorted_okeys,
    double avg_val,
    int64_t n_groups
) {
    TORCH_CHECK(custkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(acctbal.scalar_type() == torch::kFloat64);
    TORCH_CHECK(cntrycode.scalar_type() == torch::kInt32);
    TORCH_CHECK(in_mask.scalar_type() == torch::kBool);
    TORCH_CHECK(sorted_okeys.scalar_type() == torch::kInt64);
    custkey = custkey.contiguous();
    acctbal = acctbal.contiguous();
    cntrycode = cntrycode.contiguous();
    in_mask = in_mask.contiguous();
    sorted_okeys = sorted_okeys.contiguous();

    int64_t n = custkey.numel();
    int64_t nk = sorted_okeys.numel();

    auto opts_d = torch::TensorOptions().dtype(torch::kFloat64).device(custkey.device());
    auto opts_i = torch::TensorOptions().dtype(torch::kInt64).device(custkey.device());
    auto group_count = torch::zeros({n_groups}, opts_i);
    auto group_sum = torch::zeros({n_groups}, opts_d);

    int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    if (blocks > 0) {
        q22_group_kernel<<<blocks, BLOCK_SIZE>>>(
            custkey.data_ptr<int64_t>(),
            acctbal.data_ptr<double>(),
            cntrycode.data_ptr<int32_t>(),
            in_mask.data_ptr<bool>(),
            sorted_okeys.data_ptr<int64_t>(),
            nk,
            avg_val,
            group_count.data_ptr<int64_t>(),
            group_sum.data_ptr<double>(),
            (int32_t)n_groups,
            n
        );
    }
    return {group_count, group_sum};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q22_avg", &q22_avg, "Q22 avg sum/count");
    m.def("q22_group", &q22_group, "Q22 fused outer filter + group-by");
}
'''


def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q22_cuda_")
    cu_path = os.path.join(tmpdir, "_q22_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q22_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )


_EXT = _load_cuda()


def _query_core(
    c_custkey: torch.Tensor,
    c_acctbal: torch.Tensor,
    cntrycode: torch.Tensor,
    in_cntrycode_mask: torch.Tensor,
    o_custkey_unique: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    CUDA hot path for TPC-H Q22.

    What runs where:
      - cuDF (in run_query): substring + isin + unique on orders.
      - CUDA kernel 1 (q22_avg): one fused pass to compute sum & count of
        acctbal where (in_mask & acctbal>0) using shared-memory reduction.
      - Torch sort: one sort of unique o_custkey (small relative to outer scan).
      - CUDA kernel 2 (q22_group): single fused pass that filters
        (in_mask & acctbal>avg & NOT EXISTS via binary search) and
        atomically aggregates count & sum into small per-cntrycode buffers
        (size <= 100). Avoids materializing intermediate masks/tensors.

    Why faster: replaces multi-step torch ops (boolean mask materialization,
    searchsorted-to-tensor, unique+scatter_add) with two memory-bound CUDA
    passes that fuse filter+aggregate; group buffer is tiny so atomics are cheap.
    """
    device = c_acctbal.device
    # Step 1: avg
    out_sum, out_count = _EXT.q22_avg(c_acctbal, in_cntrycode_mask)
    cnt = out_count.item()
    if cnt == 0:
        avg_val = 0.0
    else:
        avg_val = float(out_sum.item()) / float(cnt)

    # Step 2: sort unique orders custkeys
    sorted_okeys, _ = torch.sort(o_custkey_unique)
    sorted_okeys = sorted_okeys.contiguous()

    # Step 3: determine group buffer size (cntrycodes are small ints, e.g. 0..99)
    if cntrycode.numel() > 0:
        n_groups = int(cntrycode.max().item()) + 1
        if n_groups < 1:
            n_groups = 1
        # safety cap
        if n_groups > 1024:
            n_groups = 1024
    else:
        n_groups = 1

    group_count, group_sum = _EXT.q22_group(
        c_custkey, c_acctbal, cntrycode, in_cntrycode_mask,
        sorted_okeys, float(avg_val), int(n_groups),
    )

    # Step 4: extract non-empty groups, ordered by cntrycode (already ordered since indexed by code)
    nonempty = group_count > 0
    codes_all = torch.arange(n_groups, dtype=torch.int32, device=device)
    out_codes = codes_all[nonempty]
    out_numcust = group_count[nonempty]
    out_totbal = group_sum[nonempty]
    return out_codes, out_numcust, out_totbal


def run_query(
    tables: dict[str, cudf.DataFrame],
    cntrycodes: tuple[str, ...] = ('13', '31', '23', '29', '30', '18', '17'),
) -> cudf.DataFrame:
    """
    SQL: SELECT cntrycode, count(*) AS numcust, sum(c_acctbal) AS totacctbal
         FROM (SELECT substring(c_phone FROM 1 FOR 2) AS cntrycode, c_acctbal
               FROM customer
               WHERE substring(c_phone FROM 1 FOR 2) IN (...)
                 AND c_acctbal > (SELECT avg(c_acctbal) FROM customer
                                  WHERE c_acctbal > 0.00
                                    AND substring(c_phone FROM 1 FOR 2) IN (...))
                 AND NOT EXISTS (SELECT * FROM orders WHERE o_custkey = c_custkey)
              ) AS custsale
         GROUP BY cntrycode ORDER BY cntrycode;
    Description: TPC-H Q22 - Global sales opportunity query. Identifies customers in
                 target country codes with above-average balances who have placed no orders,
                 grouped and aggregated by country code.
    Params: cntrycodes (tuple[str,...]): target 2-digit country codes.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    cntry_series = df_customer["c_phone"].str.slice(0, 2).astype("int32")

    codes_int = [int(c) for c in cntrycodes]
    in_mask_series = cntry_series.isin(codes_int)

    o_custkey_unique_series = df_orders["o_custkey"].unique()

    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    c_acctbal_t = torch.as_tensor(df_customer["c_acctbal"].to_cupy(), dtype=torch.float64)
    cntrycode_t = torch.as_tensor(cntry_series.to_cupy(), dtype=torch.int32)
    in_mask_t = torch.as_tensor(in_mask_series.to_cupy(), dtype=torch.bool)
    o_custkey_t = torch.as_tensor(o_custkey_unique_series.to_cupy(), dtype=torch.int64)

    codes_t, numcust_t, totacctbal_t = _query_core(
        c_custkey_t, c_acctbal_t, cntrycode_t, in_mask_t, o_custkey_t
    )

    codes_cudf = cudf.Series(codes_t).astype("int32").astype("str").str.zfill(2)

    return cudf.DataFrame({
        "cntrycode": codes_cudf,
        "numcust": cudf.Series(numcust_t),
        "totacctbal": cudf.Series(totacctbal_t),
    })
