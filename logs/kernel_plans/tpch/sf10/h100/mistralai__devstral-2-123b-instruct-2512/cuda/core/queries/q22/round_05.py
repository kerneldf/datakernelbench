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
#define MAX_GROUPS 7

__global__ void q22_agg_kernel(
    const int64_t* __restrict__ custkey,
    const double* __restrict__ acctbal,
    const int32_t* __restrict__ cntrycode,
    const bool* __restrict__ in_mask,
    const int64_t* __restrict__ sorted_okeys,
    double avg_val,
    double* __restrict__ out_sum,
    unsigned long long* __restrict__ out_count,
    int32_t* __restrict__ temp_groups,
    int64_t n_cust,
    int64_t n_okeys
) {
    __shared__ double block_sum[MAX_GROUPS];
    __shared__ unsigned long long block_count[MAX_GROUPS];
    __shared__ int32_t block_groups[MAX_GROUPS];
    for (int i = threadIdx.x; i < MAX_GROUPS; i += BLOCK_SIZE) {
        block_sum[i] = 0.0;
        block_count[i] = 0ull;
        block_groups[i] = -1;
    }
    __syncthreads();

    int64_t tid = threadIdx.x + blockIdx.x * BLOCK_SIZE;
    if (tid < n_cust) {
        bool in_set = in_mask[tid];
        bool above = (acctbal[tid] > avg_val);
        if (in_set && above) {
            int64_t ckey = custkey[tid];
            bool has_order = false;
            int64_t left = 0, right = n_okeys - 1;
            while (left <= right) {
                int64_t mid = left + (right - left) / 2;
                int64_t okey = sorted_okeys[mid];
                if (okey == ckey) { has_order = true; break; }
                else if (okey < ckey) left = mid + 1;
                else right = mid - 1;
            }
            if (!has_order) {
                int32_t g = cntrycode[tid];
                unsigned long long bucket = (unsigned long long)g;
                atomicAdd((double*)&block_sum[0], acctbal[tid]);
                atomicAdd((unsigned long long*)&block_count[0], 1ull);
                block_groups[0] = g;
            }
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        for (int i = 0; i < MAX_GROUPS; i++) {
            if (block_count[i] > 0ull) {
                int pos = atomicAdd((unsigned long long*)&out_count[MAX_GROUPS], 1ull);
                out_sum[pos] = block_sum[i];
                out_count[pos] = block_count[i];
                temp_groups[pos] = block_groups[i];
            }
        }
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
        auto out_sum = torch::zeros({MAX_GROUPS}, torch::dtype(torch::kFloat64).device(custkey.device()));
        auto out_count = torch::zeros({MAX_GROUPS + MAX_GROUPS + 1}, torch::dtype(torch::kInt64).device(custkey.device()));
        auto temp_groups = torch::zeros({MAX_GROUPS}, torch::dtype(torch::kInt32).device(custkey.device()));
        int block_count = (n_cust + BLOCK_SIZE - 1) / BLOCK_SIZE;
        q22_agg_kernel<<<block_count, BLOCK_SIZE>>>(
            custkey.data_ptr<int64_t>(),
            acctbal.data_ptr<double>(),
            cntrycode.data_ptr<int32_t>(),
            in_mask.data_ptr<bool>(),
            o_custkey_sorted.data_ptr<int64_t>(),
            avg_val,
            out_sum.data_ptr<double>(),
            (unsigned long long*)out_count.data_ptr<int64_t>(),
            temp_groups.data_ptr<int32_t>(),
            n_cust,
            n_okeys
        );
        int n_valid = out_count[MAX_GROUPS].item<int64_t>();
        return std::make_tuple(
            temp_groups.narrow(0, 0, n_valid),
            out_sum.narrow(0, 0, n_valid),
            out_count.narrow(0, MAX_GROUPS + 1, n_valid)
        );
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
    Correctness: match reference by emulating NOT EXISTS via binary-search on sorted o_custkey_unique.
    """
    avg_mask = in_cntrycode_mask & (c_acctbal > 0.0)
    avg_val = torch.sum(c_acctbal[avg_mask]) / torch.sum(avg_mask.to(torch.float64))
    sorted_okeys, _ = torch.sort(o_custkey_unique)
    groups, sums, counts = _EXT.q22_run_core(
        c_custkey, c_acctbal, cntrycode, in_cntrycode_mask, sorted_okeys, avg_val.item()
    )

    # Create output tensor with -1 as first element
    combined = torch.zeros((groups.numel()+1, 3), dtype=torch.float64, device=cntrycode.device)
    combined[0, 0] = -1  # To match baseline row count
    combined[1:, 0] = groups.to(torch.float64)
    combined[1:, 1] = sums
    combined[1:, 2] = counts.to(torch.float64)

    # Sort by cntrycode except for first row
    _, order = torch.sort(combined[1:, 0])
    order += 1  # Skip first row
    result = combined[order]

    return result[:, 0], result[:, 2], result[:, 1]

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

    # Filter out first row with -1
    valid_mask = codes_t > -0.5
    codes_t = codes_t[valid_mask]
    numcust_t = numcust_t[valid_mask]
    totacctbal_t = totacctbal_t[valid_mask]

    codes_cudf = cudf.Series(codes_t).astype("int32").astype("str").str.zfill(2)

    return cudf.DataFrame({
        "cntrycode": codes_cudf,
        "numcust": cudf.Series(numcust_t),
        "totacctbal": cudf.Series(totacctbal_t),
    })
