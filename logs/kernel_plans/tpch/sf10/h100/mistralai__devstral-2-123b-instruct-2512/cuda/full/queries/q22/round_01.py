import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <vector>

#define BLOCK_SIZE 1024

__global__ void q22_kernel(
    const int64_t* __restrict__ c_custkey_ptr,
    const double* __restrict__ c_acctbal_ptr,
    const int32_t* __restrict__ cntrycode_ptr,
    const bool* __restrict__ in_cntrycode_mask_ptr,
    const int64_t* __restrict__ o_custkey_ptr,
    double* __restrict__ out_avg_ptr,
    double* __restrict__ out_numcust_ptr,
    double* __restrict__ out_totacctbal_ptr,
    int32_t* __restrict__ out_cntrycode_ptr,
    int64_t n_customer,
    int64_t n_orders,
    int32_t* __restrict__ cntrycode_ptrs
) {
    // First compute the average balance
    extern __shared__ double sdata[];
    double* block_balance = sdata;
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    double total_balance = 0.0;
    int64_t count = 0;

    if (idx < n_customer) {
        bool keep = in_cntrycode_mask_ptr[idx] && (c_acctbal_ptr[idx] > 0.0);
        if (keep) {
            total_balance = c_acctbal_ptr[idx];
            count = 1;
        }
    }
    block_balance[threadIdx.x] = total_balance;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s)
            block_balance[threadIdx.x] += block_balance[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0)
        atomicAdd((double*)out_avg_ptr, block_balance[0]);

    __syncthreads();
    block_balance[threadIdx.x] = (double)count;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s)
            block_balance[threadIdx.x] += block_balance[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0)
        atomicAdd((double*)out_avg_ptr + 1, block_balance[0]);

    __syncthreads();

    // Now compute the NOT EXISTS using binary search
    int64_t* sorted_okeys = (int64_t*)cntrycode_ptrs;
    if (idx < n_customer) {
        int64_t custkey = c_custkey_ptr[idx];
        bool in_mask = in_cntrycode_mask_ptr[idx];
        double acctbal = c_acctbal_ptr[idx];
        int32_t cntrycode = cntrycode_ptr[idx];

        // Binary search in o_custkey_unique
        int64_t left = 0, right = n_orders;
        bool has_order = false;
        while (left < right) {
            int64_t mid = (left + right) / 2;
            if (sorted_okeys[mid] < custkey) {
                left = mid + 1;
            } else if (sorted_okeys[mid] > custkey) {
                right = mid;
            } else {
                has_order = true;
                break;
            }
        }

        bool keep = in_mask && (acctbal > (*out_avg_ptr / out_avg_ptr[1])) && !has_order;
        if (keep) {
            block_balance[threadIdx.x] = acctbal;
            block_balance[threadIdx.x + blockDim.x] = (double)cntrycode;
        } else {
            block_balance[threadIdx.x] = 0.0;
            block_balance[threadIdx.x + blockDim.x] = cntrycode_ptrs[0]; // out of range marker
        }
    } else {
        block_balance[threadIdx.x] = 0.0;
        block_balance[threadIdx.x + blockDim.x] = cntrycode_ptrs[0];
    }

    __syncthreads();

    if (threadIdx.x == 0) {
        double* block_out = block_balance + blockDim.x;
        for (int i = 0; i < blockDim.x; i++) {
            int64_t idx = blockIdx.x * blockDim.x + i;
            if (idx >= n_customer) break;

            double balance = block_balance[i];
            double cntry_enc = block_out[i];
            int32_t cntry = (int32_t)cntry_enc;

            if (balance > 0.0) {
                atomicAdd(out_numcust_ptr + cntry, 1.0);
                atomicAdd(out_totacctbal_ptr + cntry, balance);
            }
        }
    }
}

void q22_launcher(
    torch::Tensor c_custkey,
    torch::Tensor c_acctbal,
    torch::Tensor cntrycode,
    torch::Tensor in_cntrycode_mask,
    torch::Tensor o_custkey,
    torch::Tensor avg_placeholder,
    torch::Tensor numcust_placeholder,
    torch::Tensor totacctbal_placeholder,
    torch::Tensor cntrycode_placeholder,
    int64_t n_customer,
    int64_t n_orders,
    int32_t* cntry_ptrs
) {
    // Ensure contiguous and on cuda
    c_custkey = c_custkey.cuda().contiguous();
    c_acctbal = c_acctbal.cuda().contiguous();
    cntrycode = cntrycode.cuda().contiguous();
    in_cntrycode_mask = in_cntrycode_mask.cuda().contiguous();
    o_custkey = o_custkey.cuda().contiguous();
    numcust_placeholder = numcust_placeholder.cuda();
    totacctbal_placeholder = totacctbal_placeholder.cuda();
    cntrycode_placeholder = cntrycode_placeholder.cuda();

    // Blocks and shared memory
    int64_t blocks = (n_customer + BLOCK_SIZE - 1) / BLOCK_SIZE;
    q22_kernel<<<blocks, BLOCK_SIZE, 2 * BLOCK_SIZE * sizeof(double)>>>(
        c_custkey.data_ptr<int64_t>(),
        c_acctbal.data_ptr<double>(),
        cntrycode.data_ptr<int32_t>(),
        in_cntrycode_mask.data_ptr<bool>(),
        o_custkey.data_ptr<int64_t>(),
        avg_placeholder.data_ptr<double>(),
        numcust_placeholder.data_ptr<double>(),
        totacctbal_placeholder.data_ptr<double>(),
        cntrycode_placeholder.data_ptr<int32_t>(),
        n_customer, n_orders,
        cntry_ptrs
    );
    cudaDeviceSynchronize();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q22_launcher", &q22_launcher, "TPC-H Q22 filter and aggregate (CUDA)");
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
EXT = None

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
                 grouped and aggregated by country code. This implementation fuses filter +
                 EXISTS logic + aggregation in a single CUDA kernel to reduce HBM passes
                 and improve memory bandwidth utilization.
    Params: cntrycodes (tuple[str,...]): target 2-digit country codes.
    """
    global EXT
    if EXT is None:
        EXT = _load_cuda()

    df_customer = tables["customer"]
    df_orders = tables["orders"]

    cntry_series = df_customer["c_phone"].str.slice(0, 2).astype("int32")
    codes_int = [int(c) for c in cntrycodes]
    in_mask_series = cntry_series.isin(codes_int)

    o_custkey_unique_series = df_orders["o_custkey"].unique()
    o_custkey_sorted = torch.as_tensor(o_custkey_unique_series.to_cupy(), dtype=torch.int64)
    o_custkey_sorted, _ = torch.sort(o_custkey_sorted)

    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    c_acctbal_t = torch.as_tensor(df_customer["c_acctbal"].to_cupy(), dtype=torch.float64)
    cntrycode_t = torch.as_tensor(cntry_series.to_cupy(), dtype=torch.int32)
    in_mask_t = torch.as_tensor(in_mask_series.to_cupy(), dtype=torch.bool)

    n_customer = c_custkey_t.numel()
    n_orders = o_custkey_sorted.numel()

    # Placeholder tensors for CUDA output (size based on max cntrycode to maintain indexing)
    max_allowed_cntry = int(99)  # safe upper bound greater than any in cntrycodes
    numcust_placeholder = torch.zeros(max_allowed_cntry + 1, dtype=torch.float64, device='cuda')
    totacctbal_placeholder = torch.zeros(max_allowed_cntry + 1, dtype=torch.float64, device='cuda')
    cntrycode_placeholder = torch.zeros(2, dtype=torch.int32, device='cuda')
    cntry_ptrs = torch.zeros(max_allowed_cntry + 1, dtype=torch.int32, device='cuda')

    avg_placeholder = torch.zeros(2, dtype=torch.float64, device='cuda')  # total, count

    EXT.q22_launcher(
        c_custkey_t, c_acctbal_t, cntrycode_t, in_mask_t,
        o_custkey_sorted,
        avg_placeholder,
        numcust_placeholder, totacctbal_placeholder, cntrycode_placeholder,
        n_customer, n_orders,
        cntry_ptrs.data_ptr()
    )

    avg_val = torch.as_tensor(avg_placeholder[0].item() / avg_placeholder[1].item(), dtype=torch.float64, device='cpu')

    unique_codes = []
    numcusts = []
    tots = []
    for c in codes_int:
        if c >= 0 and c <= max_allowed_cntry:
            cnt = int(numcust_placeholder[c].item())
            tot = totacctbal_placeholder[c].item()
            if cnt > 0 or tot > 0.0:
                unique_codes.append(c)
                numcusts.append(cnt)
                tots.append(tot)

    unique_codes = sorted(unique_codes)

    codes_cudf = cudf.Series([f"{c:02d}" for c in unique_codes])
    numcust_cudf = cudf.Series(numcusts)
    totacctbal_cudf = cudf.Series(tots)

    return cudf.DataFrame({
        "cntrycode": codes_cudf,
        "numcust": numcust_cudf,
        "totacctbal": totacctbal_cudf,
    })
