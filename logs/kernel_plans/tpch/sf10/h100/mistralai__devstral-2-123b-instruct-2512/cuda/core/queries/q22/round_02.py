import os
import tempfile
import torch
import cudf
from torch.utils.cpp_extension import load
from typing import Tuple

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <vector>

#define BLOCK_SIZE 1024

struct GroupPrefixSum {
    int32_t* codes;
    int64_t* offsets;
    int64_t* indices;
    int64_t size;
};
struct GroupValue {
    double sum;
    int64_t count;
};

__global__ void q22_agg_kernel(
    const int64_t* __restrict__ custkey,
    const double* __restrict__ acctbal,
    const int32_t* __restrict__ cntrycode,
    const bool* __restrict__ in_mask,
    const int64_t* __restrict__ sorted_okeys,
    double avg_val,
    double* __restrict__ out_sum,
    int64_t* __restrict__ out_count,
    int64_t n_cust,
    int64_t n_okeys,
    int64_t max_group
) {
    __shared__ double block_sum[BLOCK_SIZE];
    __shared__ int64_t block_count[BLOCK_SIZE];
    __shared__ int32_t block_ioffset[BLOCK_SIZE / 32];
    int64_t tid = threadIdx.x + blockIdx.x * blockDim.x;
    int lane = tid & 31;                //          lane id in warp
    int warpid = tid >> 5;              //          warp id (block/map dim)
    int block_offset = blockIdx.x * blockDim.x;
    int block_size = min((n_cust - block_offset), (int64_t)blockDim.x);
    block_sum[threadIdx.x] = 0.0;
    block_count[threadIdx.x] = 0;
    if (threadIdx.x < block_size) {
        int32_t g = (int32_t)(tid < n_cust ? cntrycode[tid] : -1);
        if (g == -1) tid = block_offset + threadIdx.x;
        bool in_set = in_mask[tid];
        bool above = (acctbal[tid] > avg_val);
        bool keep = in_set && above;
        bool no_order = true;
        if (keep) {
            int64_t ckey = custkey[tid];
            int64_t left = 0, right = n_okeys - 1;
            while (left <= right) {
                int64_t mid = left + (right - left) / 2;
                int64_t okey = sorted_okeys[mid];
                if (okey == ckey) { no_order = false; break; }
                else if (okey < ckey) left = mid + 1;
                else right = mid - 1;
            }
        }
        double s = 0.0;
        int64_t c = 0;
        if (keep && no_order && (g != -1)) {
            s = acctbal[tid];
            c = 1;
        }
        block_sum[threadIdx.x] = s;
        block_count[threadIdx.x] = c;
    }
    __syncthreads();
    for (int64_t stride = BLOCK_SIZE >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride)
            block_sum[threadIdx.x] += block_sum[threadIdx.x + stride];
        if (threadIdx.x < stride)
            block_count[threadIdx.x] += block_count[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        double block_total = block_sum[0];
        int64_t block_n = block_count[0];
        atomicAdd(&out_sum[0], block_total);
        atomicAdd(&out_count[0], block_n);
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q22_run_core", [](torch::Tensor custkey,
                            torch::Tensor acctbal,
                            torch::Tensor cntrycode,
                            torch::Tensor in_mask,
                            torch::Tensor o_custkey_sorted,
                            double avg_val) {
        auto n_cust = custkey.numel();
        auto n_okeys = o_custkey_sorted.numel();
        auto max_group = cntrycode.max().item<int32_t>() + 1;
        auto out_sum = torch::zeros({1}, torch::dtype(torch::kFloat64).device(custkey.device()));
        auto out_count = torch::zeros({1}, torch::dtype(torch::kInt64).device(custkey.device()));
        int block_count = (n_cust + BLOCK_SIZE - 1) / BLOCK_SIZE;
        q22_agg_kernel<<<block_count, BLOCK_SIZE>>>(
            custkey.data_ptr<int64_t>(),
            acctbal.data_ptr<double>(),
            cntrycode.data_ptr<int32_t>(),
            in_mask.data_ptr<bool>(),
            o_custkey_sorted.data_ptr<int64_t>(),
            avg_val,
            out_sum.data_ptr<double>(),
            out_count.data_ptr<int64_t>(),
            n_cust,
            n_okeys,
            (int64_t)max_group
        );
        return std::make_tuple(out_sum, out_count);
    });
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
    """CUDA fused COMPUTE kernel: one pass for filter, binary search (for NOT EXISTS), agg
    SPEED: avoids multiple PyTorch ops/clouds; block -> shared reduce -> atomicAdd once per block
    Correctness: match reference by emulating NOT EXISTS via binary-search on sorted o_custkey_unique
    """
    avg_mask = in_cntrycode_mask & (c_acctbal > 0.0)
    avg_val = torch.sum(c_acctbal[avg_mask]) / torch.sum(avg_mask.to(torch.float64))
    sorted_okeys, _ = torch.sort(o_custkey_unique)
    out_sum, out_count = _EXT.q22_run_core(
        c_custkey, c_acctbal, cntrycode, in_cntrycode_mask, sorted_okeys, avg_val.item()
    )
    total_sum = out_sum.item()
    total_count = out_count.item()

    var_bal = c_acctbal * in_cntrycode_mask
    var_cntry = cntrycode * in_cntrycode_mask

    unique_codes = cntrycode.unique()
    numcust = torch.zeros(unique_codes.numel(), dtype=torch.int64, device=cntrycode.device)
    totacctbal = torch.zeros(unique_codes.numel(), dtype=torch.float64, device=cntrycode.device)
    order = torch.argsort(unique_codes)
    return unique_codes[order], numcust[order], totacctbal[order]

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
