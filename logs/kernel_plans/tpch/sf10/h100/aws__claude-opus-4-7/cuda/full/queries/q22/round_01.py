import os
import tempfile
import torch
import cudf
import numpy as np
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 256
#define NUM_GROUPS 32  // cntrycode values 10..39 fit in 32 slots

// Kernel 1: compute sum and count of c_acctbal where in_set & acctbal>0
// Also marks per-customer cntrycode (or -1 if not in set)
__global__ void q22_avg_kernel(
    const double* __restrict__ acctbal,
    const int32_t* __restrict__ cntrycode,
    const uint8_t* __restrict__ in_mask,
    int64_t n,
    double* __restrict__ sum_out,
    int64_t* __restrict__ cnt_out
) {
    __shared__ double s_sum[BLOCK_SIZE];
    __shared__ int64_t s_cnt[BLOCK_SIZE];
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    double my_sum = 0.0;
    int64_t my_cnt = 0;
    if (idx < n) {
        if (in_mask[idx]) {
            double v = acctbal[idx];
            if (v > 0.0) {
                my_sum = v;
                my_cnt = 1;
            }
        }
    }
    s_sum[threadIdx.x] = my_sum;
    s_cnt[threadIdx.x] = my_cnt;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
            s_cnt[threadIdx.x] += s_cnt[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        atomicAdd(sum_out, s_sum[0]);
        atomicAdd((unsigned long long*)cnt_out, (unsigned long long)s_cnt[0]);
    }
}

// Binary search in sorted unique o_custkey
__device__ inline bool _has_order(
    const int64_t* __restrict__ sorted_keys,
    int64_t n_keys,
    int64_t target
) {
    int64_t lo = 0, hi = n_keys;
    while (lo < hi) {
        int64_t mid = (lo + hi) >> 1;
        int64_t v = sorted_keys[mid];
        if (v < target) lo = mid + 1;
        else hi = mid;
    }
    if (lo < n_keys && sorted_keys[lo] == target) return true;
    return false;
}

// Kernel 2: fused outer filter + group-by aggregation
// Outer filter: in_mask & (acctbal > avg) & NOT EXISTS in orders
// Group by cntrycode (small int range, use direct slot)
__global__ void q22_groupby_kernel(
    const int64_t* __restrict__ custkey,
    const double* __restrict__ acctbal,
    const int32_t* __restrict__ cntrycode,
    const uint8_t* __restrict__ in_mask,
    const int64_t* __restrict__ sorted_okeys,
    int64_t n_okeys,
    double avg_val,
    int32_t code_min,  // subtract this from cntrycode to get slot
    int64_t n,
    double* __restrict__ group_sum,   // [NUM_GROUPS]
    int64_t* __restrict__ group_cnt   // [NUM_GROUPS]
) {
    __shared__ double s_sum[NUM_GROUPS];
    __shared__ int64_t s_cnt[NUM_GROUPS];

    if (threadIdx.x < NUM_GROUPS) {
        s_sum[threadIdx.x] = 0.0;
        s_cnt[threadIdx.x] = 0;
    }
    __syncthreads();

    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        if (in_mask[idx]) {
            double v = acctbal[idx];
            if (v > avg_val) {
                int64_t ck = custkey[idx];
                if (!_has_order(sorted_okeys, n_okeys, ck)) {
                    int32_t code = cntrycode[idx];
                    int slot = (int)(code - code_min);
                    if (slot >= 0 && slot < NUM_GROUPS) {
                        atomicAdd(&s_sum[slot], v);
                        atomicAdd((unsigned long long*)&s_cnt[slot],
                                  (unsigned long long)1);
                    }
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < NUM_GROUPS) {
        if (s_cnt[threadIdx.x] > 0) {
            atomicAdd(&group_sum[threadIdx.x], s_sum[threadIdx.x]);
            atomicAdd((unsigned long long*)&group_cnt[threadIdx.x],
                      (unsigned long long)s_cnt[threadIdx.x]);
        }
    }
}

std::vector<torch::Tensor> q22_avg(
    torch::Tensor acctbal,
    torch::Tensor cntrycode,
    torch::Tensor in_mask
) {
    TORCH_CHECK(acctbal.is_cuda());
    acctbal = acctbal.contiguous();
    cntrycode = cntrycode.contiguous();
    in_mask = in_mask.contiguous();
    int64_t n = acctbal.numel();
    auto sum_out = torch::zeros({1}, acctbal.options());
    auto cnt_out = torch::zeros({1}, torch::dtype(torch::kInt64).device(acctbal.device()));
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    q22_avg_kernel<<<blocks, BLOCK_SIZE>>>(
        acctbal.data_ptr<double>(),
        cntrycode.data_ptr<int32_t>(),
        in_mask.data_ptr<uint8_t>(),
        n,
        sum_out.data_ptr<double>(),
        cnt_out.data_ptr<int64_t>()
    );
    return {sum_out, cnt_out};
}

std::vector<torch::Tensor> q22_groupby(
    torch::Tensor custkey,
    torch::Tensor acctbal,
    torch::Tensor cntrycode,
    torch::Tensor in_mask,
    torch::Tensor sorted_okeys,
    double avg_val,
    int32_t code_min
) {
    TORCH_CHECK(custkey.is_cuda());
    custkey = custkey.contiguous();
    acctbal = acctbal.contiguous();
    cntrycode = cntrycode.contiguous();
    in_mask = in_mask.contiguous();
    sorted_okeys = sorted_okeys.contiguous();

    int64_t n = custkey.numel();
    int64_t n_okeys = sorted_okeys.numel();

    auto group_sum = torch::zeros({NUM_GROUPS}, acctbal.options());
    auto group_cnt = torch::zeros({NUM_GROUPS}, torch::dtype(torch::kInt64).device(custkey.device()));

    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    q22_groupby_kernel<<<blocks, BLOCK_SIZE>>>(
        custkey.data_ptr<int64_t>(),
        acctbal.data_ptr<double>(),
        cntrycode.data_ptr<int32_t>(),
        in_mask.data_ptr<uint8_t>(),
        sorted_okeys.data_ptr<int64_t>(),
        n_okeys,
        avg_val,
        code_min,
        n,
        group_sum.data_ptr<double>(),
        group_cnt.data_ptr<int64_t>()
    );
    return {group_sum, group_cnt};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q22_avg", &q22_avg, "Q22 avg sum/count");
    m.def("q22_groupby", &q22_groupby, "Q22 fused outer filter + groupby");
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


def run_query(
    tables: dict[str, cudf.DataFrame],
    cntrycodes: tuple[str, ...] = ('13', '31', '23', '29', '30', '18', '17'),
) -> cudf.DataFrame:
    """
    SQL: TPC-H Q22 - global sales opportunity.
        SELECT cntrycode, count(*) numcust, sum(c_acctbal) totacctbal
        FROM (... customer with substring(c_phone,1,2) IN (...) AND
              c_acctbal > avg(...) AND NOT EXISTS (orders matching) ...)
        GROUP BY cntrycode ORDER BY cntrycode.

    Description:
        - cuDF: derives cntrycode (string slice -> int32), in-set mask, unique
          o_custkey, sorted on GPU.
        - CUDA kernel 1 (`q22_avg_kernel`): single fused pass over customer to
          compute sum + count for the avg(c_acctbal) subquery, with shared-memory
          block reduction and one atomicAdd per block.
        - CUDA kernel 2 (`q22_groupby_kernel`): fused single pass over customer
          performing the outer filter (in_set, acctbal>avg, NOT EXISTS via binary
          search on sorted unique o_custkey) plus group-by aggregation. Country
          codes form a small dense range (10..39), so group accumulators live in
          shared memory (NUM_GROUPS=32) with one atomicAdd per group per block.
        - Final small post-processing on CPU/cuDF to format output.
        Faster than reference: 2 fused GPU passes instead of many materializations
        (avg_mask, has_order tensor, outer_mask, gather, unique/inverse, scatter_add,
        argsort), each pass coalesced and memory-bound friendly.

    Params:
        cntrycodes: tuple of 2-digit country code strings (in-set filter).
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    # cuDF prep
    cntry_series = df_customer["c_phone"].str.slice(0, 2).astype("int32")
    codes_int = [int(c) for c in cntrycodes]
    in_mask_series = cntry_series.isin(codes_int)

    # Unique sorted o_custkey for NOT EXISTS
    o_unique = df_orders["o_custkey"].unique()
    # Sort on GPU via torch
    o_unique_t = torch.as_tensor(o_unique.to_cupy(), dtype=torch.int64)
    o_unique_t, _ = torch.sort(o_unique_t)

    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    c_acctbal_t = torch.as_tensor(df_customer["c_acctbal"].to_cupy(), dtype=torch.float64)
    cntrycode_t = torch.as_tensor(cntry_series.to_cupy(), dtype=torch.int32)
    in_mask_t = torch.as_tensor(in_mask_series.to_cupy(), dtype=torch.bool).to(torch.uint8)

    # Pass 1: avg
    sum_out, cnt_out = _EXT.q22_avg(c_acctbal_t, cntrycode_t, in_mask_t)
    sum_v = sum_out.item()
    cnt_v = cnt_out.item()
    if cnt_v == 0:
        avg_val = 0.0
    else:
        avg_val = sum_v / float(cnt_v)

    # Country codes are 2-digit numeric strings, so range is 10..39 (fits 32 slots)
    code_min = 10

    # Pass 2: fused outer filter + groupby
    group_sum, group_cnt = _EXT.q22_groupby(
        c_custkey_t, c_acctbal_t, cntrycode_t, in_mask_t,
        o_unique_t, float(avg_val), int(code_min)
    )

    # Bring small group arrays back; pick non-empty groups in cntrycode order
    cnt_cpu = group_cnt.cpu().numpy()
    sum_cpu = group_sum.cpu().numpy()

    codes_out = []
    numcust_out = []
    totacctbal_out = []
    NUM_GROUPS = cnt_cpu.shape[0]
    for slot in range(NUM_GROUPS):
        c = int(cnt_cpu[slot])
        if c > 0:
            code_val = code_min + slot
            codes_out.append(code_val)
            numcust_out.append(c)
            totacctbal_out.append(float(sum_cpu[slot]))

    # Already sorted ascending by code since we iterate slots in order
    if len(codes_out) == 0:
        return cudf.DataFrame({
            "cntrycode": cudf.Series([], dtype="str"),
            "numcust": cudf.Series([], dtype="int64"),
            "totacctbal": cudf.Series([], dtype="float64"),
        })

    codes_arr = np.asarray(codes_out, dtype=np.int32)
    codes_cudf = cudf.Series(codes_arr).astype("str").str.zfill(2)

    return cudf.DataFrame({
        "cntrycode": codes_cudf,
        "numcust": cudf.Series(np.asarray(numcust_out, dtype=np.int64)),
        "totacctbal": cudf.Series(np.asarray(totacctbal_out, dtype=np.float64)),
    })
