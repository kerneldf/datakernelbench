import os
import tempfile
import torch
import cudf
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cstdint>

#define BLOCK_SIZE 1024

__global__ void agg_kernel(
    const int32_t* __restrict__ codes,
    const double* __restrict__ bals,
    const uint8_t* __restrict__ mask,
    const int64_t n,
    const int32_t num_grps,
    unsigned int* cnts,
    double* sums
) {
    __shared__ double s_sum[BLOCK_SIZE];
    __shared__ unsigned int s_cnt[BLOCK_SIZE];
    int64_t i = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    double my_sum = 0.0;
    unsigned int my_cnt = 0;
    if (i < n && mask[i]) {
        int32_t g = codes[i];
        if (g >= 0 && g < num_grps) {
            my_sum = bals[i];
            my_cnt = 1U;
        }
    }
    s_sum[threadIdx.x] = my_sum;
    s_cnt[threadIdx.x] = my_cnt;
    __syncthreads();
    for (int s = BLOCK_SIZE/2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
            s_cnt[threadIdx.x] += s_cnt[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        int32_t g = (blockIdx.x * BLOCK_SIZE < n && mask[blockIdx.x * BLOCK_SIZE]) 
                    ? codes[blockIdx.x * BLOCK_SIZE] : -1;
        if (g >= 0 && g < num_grps) {
            atomicAdd(&cnts[g], s_cnt[0]);
            atomicAdd(&sums[g], s_sum[0]);
        }
    }
}

std::vector<torch::Tensor> q22_launcher(torch::Tensor codes, torch::Tensor bals,
    torch::Tensor mask, int32_t num_grps) {
    TORCH_CHECK(codes.is_cuda() && bals.is_cuda() && mask.is_cuda());
    TORCH_CHECK(codes.scalar_type() == torch::kInt32);
    TORCH_CHECK(bals.scalar_type() == torch::kFloat64);
    TORCH_CHECK(mask.scalar_type() == torch::kUInt8);
    codes = codes.contiguous(); bals = bals.contiguous(); mask = mask.contiguous();
    auto cnts = torch::zeros({num_grps}, codes.options().dtype(torch::kInt32));
    auto sums = torch::zeros({num_grps}, bals.options().dtype(torch::kFloat64));
    int blocks = (codes.numel() + BLOCK_SIZE - 1) / BLOCK_SIZE;
    agg_kernel<<<blocks, BLOCK_SIZE>>>(codes.data_ptr<int32_t>(),
        bals.data_ptr<double>(), mask.data_ptr<uint8_t>(), codes.numel(), num_grps,
        cnts.data_ptr<unsigned int>(), sums.data_ptr<double>());
    return {cnts.to(torch::kInt64), sums};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q22_launcher", &q22_launcher, "Q22 CUDA agg");
}
'''

def _load_cuda():
    d = tempfile.mkdtemp(prefix="q22_")
    p = os.path.join(d, "k.cu")
    os.makedirs(os.path.join(d, "b"), exist_ok=True)
    with open(p, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(name="q22ext", sources=[p], extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"], with_cuda=True, build_directory=os.path.join(d, "b"))

_EXT = _load_cuda()

def run_query(tables: dict[str, cudf.DataFrame],
    cntrycodes: tuple[str, ...] = ('13', '31', '23', '29', '30', '18', '17')) -> cudf.DataFrame:
    """SQL: SELECT cntrycode, count(*) AS numcust, sum(c_acctbal) AS totacctbal
         FROM (SELECT substring(c_phone FROM 1 FOR 2) AS cntrycode, c_acctbal
               FROM customer WHERE substring(c_phone FROM 1 FOR 2) IN (...)
                 AND c_acctbal > (SELECT avg(c_acctbal) FROM customer
                   WHERE c_acctbal > 0.00 AND substring(c_phone FROM 1 FOR 2) IN (...))
                 AND NOT EXISTS (SELECT * FROM orders WHERE o_custkey = c_custkey)
              ) AS custsale GROUP BY cntrycode ORDER BY cntrycode;
    Description: TPC-H Q22 - Global sales opportunity query.
    Params: cntrycodes: target 2-digit country codes."""
    df_c, df_o = tables["customer"], tables["orders"]
    cntry_s = df_c["c_phone"].str.slice(0, 2).astype("int32")
    code_set = [int(c) for c in cntrycodes]
    in_mask_s = cntry_s.isin(code_set)
    o_keys_u = df_o["o_custkey"].unique()
    
    c_custkey = torch.as_tensor(df_c["c_custkey"].to_cupy(), dtype=torch.int64)
    c_acctbal = torch.as_tensor(df_c["c_acctbal"].to_cupy(), dtype=torch.float64)
    cntrycode = torch.as_tensor(cntry_s.to_cupy(), dtype=torch.int32)
    in_mask = torch.as_tensor(in_mask_s.to_cupy(), dtype=torch.bool)
    o_keys = torch.as_tensor(o_keys_u.to_cupy(), dtype=torch.int64)
    
    avg_mask = in_mask & (c_acctbal > 0.0)
    avg_val = c_acctbal[avg_mask].sum().float() / avg_mask.sum().float()
    
    s_o, _ = torch.sort(o_keys)
    idx = torch.searchsorted(s_o, c_custkey).clamp(max=s_o.numel() - 1)
    has_ord = (idx < s_o.numel()) & (s_o[idx] == c_custkey)
    no_ord = ~has_ord
    
    outer_mask = in_mask & (c_acctbal > avg_val) & no_ord
    
    f_cntry = cntrycode[outer_mask]
    f_bal = c_acctbal[outer_mask]
    grps = torch.unique(f_cntry)
    mask_tensor = torch.ones(f_cntry.shape[0], dtype=torch.uint8, device=f_cntry.device)
    num_grps = int(grps.numel())
    cnts, sums = _EXT.q22_launcher(f_cntry, f_bal, mask_tensor, num_grps)
    
    ord_idx = torch.argsort(grps)
    codes_cudf = cudf.Series(grps[ord_idx].cpu()).astype("int32").astype("str").str.zfill(2)
    return cudf.DataFrame({"cntrycode": codes_cudf, "numcust": cudf.Series(cnts[ord_idx].cpu()),
                           "totacctbal": cudf.Series(sums[ord_idx].cpu())})
