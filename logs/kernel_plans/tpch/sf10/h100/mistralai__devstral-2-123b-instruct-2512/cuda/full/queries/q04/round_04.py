import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <vector>
#include <cuda_runtime.h>

#define BLOCK_SIZE 1024
#define CUDA_CHECK(ans) { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort=true) {
    if (code != cudaSuccess) {
        fprintf(stderr,"CUDA assertion: %s %s %d\n", cudaGetErrorString(code), file, line);
        if (abort) exit(code);
    }
}

__global__ void q4_kernel(
    const int64_t* __restrict__ o_orderkey,
    const int32_t* __restrict__ o_orderdate_days,
    const int32_t* __restrict__ o_priority_codes,
    const int64_t* __restrict__ l_orderkey,
    const int32_t* __restrict__ l_commitdate_days,
    const int32_t* __restrict__ l_receiptdate_days,
    int32_t date_lo_d, int32_t date_hi_d,
    int* __restrict__ hist,
    int64_t n_orders, int64_t n_lineitems) {

    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t lane = threadIdx.x;

    // Process lineitems: find qualifying orderkeys
    __shared__ int64_t shared_keys[BLOCK_SIZE];
    __shared__ bool valid_flags[BLOCK_SIZE];
    shared_keys[lane] = 0;
    valid_flags[lane] = false;

    if (idx < n_lineitems) {
        bool qual = (l_commitdate_days[idx] < l_receiptdate_days[idx]);
        if (qual) {
            shared_keys[lane] = l_orderkey[idx];
            valid_flags[lane] = true;
        }
    }
    __syncthreads();

    // Block-level unique reduction
    __shared__ int64_t unique_keys[BLOCK_SIZE];
    __shared__ int unique_count;
    if (lane == 0) unique_count = 0;
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < BLOCK_SIZE; ++i) {
        if (valid_flags[i]) {
            int64_t key = shared_keys[i];
            bool found = false;
            for (int j = 0; j < unique_count; ++j) {
                if (unique_keys[j] == key) {
                    found = true;
                    break;
                }
            }
            if (!found && unique_count < BLOCK_SIZE) {
                unique_keys[unique_count++] = key;
            }
        }
    }
    __syncthreads();

    // Process orders histogram
    __shared__ int partial_hist[6];
    if (lane < 6) partial_hist[lane] = 0;
    __syncthreads();

    idx = blockIdx.x * blockDim.x + lane;
    if (idx < n_orders) {
        bool order_qual = (o_orderdate_days[idx] >= date_lo_d && o_orderdate_days[idx] < date_hi_d);
        int64_t order_key = o_orderkey[idx];
        bool matches = false;
        for (int k = 0; k < unique_count; ++k) {
            if (order_key == unique_keys[k]) {
                matches = true;
                break;
            }
        }
        if (order_qual && matches) {
            int prio = o_priority_codes[idx];
            if (prio >= 0 && prio < 6) {
                atomicAdd(&partial_hist[prio], 1);
            }
        }
    }
    __syncthreads();

    // Aggregate to global histogram
    if (lane < 6) {
        atomicAdd(&hist[lane], partial_hist[lane]);
    }
}

std::vector<int32_t> q4_launcher(
    torch::Tensor o_orderkey,
    torch::Tensor o_orderdate_days,
    torch::Tensor o_priority_codes,
    torch::Tensor l_orderkey,
    torch::Tensor l_commitdate_days,
    torch::Tensor l_receiptdate_days,
    int32_t date_lo_days,
    int32_t date_hi_days,
    int64_t n_orders,
    int64_t n_lineitems) {

    auto opts = o_orderkey.options();
    auto hist = torch::zeros({6}, opts);

    int blocks = (n_lineitems + BLOCK_SIZE - 1) / BLOCK_SIZE;
    q4_kernel<<<blocks, BLOCK_SIZE>>>(
        o_orderkey.data_ptr<int64_t>(),
        o_orderdate_days.data_ptr<int32_t>(),
        o_priority_codes.data_ptr<int32_t>(),
        l_orderkey.data_ptr<int64_t>(),
        l_commitdate_days.data_ptr<int32_t>(),
        l_receiptdate_days.data_ptr<int32_t>(),
        date_lo_days, date_hi_days,
        hist.data_ptr<int32_t>(),
        n_orders, n_lineitems
    );
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("CUDA error: %s\n", cudaGetErrorString(err));
    }

    std::vector<int32_t> result(6);
    for (int i = 0; i < 6; i++) {
        result[i] = hist[i].item<int32_t>();
    }
    return result;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q4_launcher", &q4_launcher, "TPC-H Q4 CUDA");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q4_cuda_")
    cu_path = os.path.join(tmpdir, "q4.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q4_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()

def run_query(
    tables: dict[str, cudf.DataFrame],
    date_lo: str = "1993-07-01",
    date_hi: str = "1993-10-01",
) -> cudf.DataFrame:
    """
    SQL: SELECT o_orderpriority, count(*) AS order_count FROM orders WHERE o_orderdate >= CAST('1993-07-01' AS date) AND o_orderdate < CAST('1993-10-01' AS date) AND EXISTS (SELECT * FROM lineitem WHERE l_orderkey = o_orderkey AND l_commitdate < l_receiptdate) GROUP BY o_orderpriority ORDER BY o_orderpriority;
    Description: TPC-H Q4 - Counts orders per priority within a date range where at least one lineitem shipped late (commit before receipt). The CUDA kernel fuses lineitem qual scan + block-unique reduction + orders range scan + priority histogram in one H100 kernel launch (BLOCK_SIZE 1024) to minimize HBM overhead.
    Params:
        date_lo (str): inclusive lower bound for o_orderdate.
        date_hi (str): exclusive upper bound for o_orderdate.
    """
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    date_lo_days = int(pd.to_datetime(date_lo).timestamp() // 86400)
    date_hi_days = int(pd.to_datetime(date_hi).timestamp() // 86400)

    priority_cat = df_orders["o_orderpriority"].astype("category")
    priority_codes = priority_cat.cat.codes
    priority_categories = priority_cat.cat.categories.to_pandas().tolist()

    o_orderkey_t = torch.as_tensor(df_orders["o_orderkey"].to_cupy(), dtype=torch.int64).contiguous()
    o_orderdate_days_t = torch.as_tensor(((df_orders["o_orderdate"].astype("int64")//86400).astype("int32")).to_cupy()).contiguous()
    o_priority_codes_t = torch.as_tensor(priority_codes.to_cupy(), dtype=torch.int32).contiguous()

    l_orderkey_t = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64).contiguous()
    l_commitdate_days_t = torch.as_tensor(((df_lineitem["l_commitdate"].astype("int64")//86400).astype("int32")).to_cupy()).contiguous()
    l_receiptdate_days_t = torch.as_tensor(((df_lineitem["l_receiptdate"].astype("int64")//86400).astype("int32")).to_cupy()).contiguous()

    hist = _EXT.q4_launcher(
        o_orderkey_t, o_orderdate_days_t, o_priority_codes_t,
        l_orderkey_t, l_commitdate_days_t, l_receiptdate_days_t,
        date_lo_days, date_hi_days,
        len(df_orders), len(df_lineitem)
    )

    priority_ids = []
    priority_counts = []
    for code, cnt in enumerate(hist):
        if cnt > 0:
            priority_ids.append(priority_categories[code])
            priority_counts.append(cnt)

    result = cudf.DataFrame({
        "o_orderpriority": priority_ids,
        "order_count": priority_counts
    })
    return result.sort_values("o_orderpriority").reset_index(drop=True)
