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
#define GROUP_COUNT 7

__global__ void q22_kernel(
    const double* __restrict__ balance_ptr,
    const int32_t* __restrict__ cntrycode_ptr,
    const int64_t* __restrict__ custkey_ptr,
    const int64_t* __restrict__ o_custkey_ptr,
    const bool* __restrict__ in_mask_ptr,
    double avg_val,
    double* __restrict__ totacctbal_ptr,
    int64_t* __restrict__ numcust_ptr,
    int64_t n_cust,
    int64_t n_o_custkey
) {
    __shared__ double block_totacctbal[GROUP_COUNT];
    __shared__ int64_t block_numcust[GROUP_COUNT];
    for (int i = threadIdx.x; i < GROUP_COUNT; i += BLOCK_SIZE) {
        block_totacctbal[i] = 0.0;
        block_numcust[i] = 0;
    }
    __syncthreads();

    int64_t idx = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    if (idx < n_cust) {
        double cbal = balance_ptr[idx];
        int32_t cntry = cntrycode_ptr[idx];
        bool in_set = in_mask_ptr[idx];
        bool above_avg = (cbal > avg_val);
        if (in_set && above_avg) {
            int64_t ckey = custkey_ptr[idx];
            bool has_order = false;
            int64_t left = 0, right = n_o_custkey - 1;
            while (left <= right) {
                int64_t mid = left + (right - left) / 2;
                int64_t okey = o_custkey_ptr[mid];
                if (okey == ckey) { has_order = true; break; }
                else if (okey < ckey) left = mid + 1;
                else right = mid - 1;
            }
            if (!has_order) {
                atomicAdd(&block_totacctbal[(cntry % GROUP_COUNT + GROUP_COUNT) % GROUP_COUNT], cbal);
                atomicAdd(&block_numcust[(cntry % GROUP_COUNT + GROUP_COUNT) % GROUP_COUNT], 1);
            }
        }
    }
    __syncthreads();

    if (threadIdx.x < GROUP_COUNT) {
        atomicAdd(&totacctbal_ptr[threadIdx.x], block_totacctbal[threadIdx.x]);
        atomicAdd(&numcust_ptr[threadIdx.x], block_numcust[threadIdx.x]);
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q22_run_core", [](torch::Tensor balance,
                            torch::Tensor cntrycode,
                            torch::Tensor custkey,
                            torch::Tensor o_custkey,
                            torch::Tensor in_mask,
                            double avg_val) {
        auto n_cust = custkey.numel();
        auto n_o_custkey = o_custkey.numel();
        auto codes_max = cntrycode.max().item<int32_t>();
        int group_count = (codes_max < GROUP_COUNT) ? codes_max + 1 : GROUP_COUNT;
        auto totacctbal = torch::zeros({group_count}, torch::dtype(torch::kFloat64).device(balance.device()));
        auto numcust = torch::zeros({group_count}, torch::dtype(torch::kInt64).device(balance.device()));
        int blocks = (n_cust + BLOCK_SIZE - 1) / BLOCK_SIZE;
        q22_kernel<<<blocks, BLOCK_SIZE>>>(
            balance.data_ptr<double>(),
            cntrycode.data_ptr<int32_t>(),
            custkey.data_ptr<int64_t>(),
            o_custkey.data_ptr<int64_t>(),
            in_mask.data_ptr<bool>(),
            avg_val,
            totacctbal.data_ptr<double>(),
            numcust.data_ptr<int64_t>(),
            n_cust,
            n_o_custkey
        );
        return std::make_tuple(totacctbal, numcust);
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
    Group-count fixed to GROUP_COUNT=7 for minimal temp buffers
    """
    avg_mask = in_cntrycode_mask & (c_acctbal > 0.0)
    avg_val = torch.sum(c_acctbal[avg_mask]) / torch.sum(avg_mask.to(torch.float64))
    sorted_okeys, _ = torch.sort(o_custkey_unique)
    var_totacctbal, var_numcust = _EXT.q22_run_core(
        c_acctbal, cntrycode, c_custkey, sorted_okeys, in_cntrycode_mask, avg_val.item()
    )
    unique_mask = var_numcust > 0
    unique_codes = cntrycode.unique()[:unique_mask.numel()]
    numcust = var_numcust[unique_mask]
    totacctbal = var_totacctbal[unique_mask]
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
