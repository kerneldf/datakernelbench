import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define MAX_PRIORITIES 16
#define BLOCK_SIZE 256

__device__ bool binary_search(const long long* arr, int64_t n, long long val) {
    int64_t lo = 0, hi = n;
    while (lo < hi) {
        int64_t mid = lo + (hi - lo) / 2;
        if (arr[mid] < val) lo = mid + 1;
        else hi = mid;
    }
    return (lo < n && arr[lo] == val);
}

__global__ void q4_kernel(
    const long long* o_orderkey,
    const int* o_orderdate,
    const int* o_priority,
    int64_t n_orders,
    const long long* valid_l_keys,
    int64_t n_valid_keys,
    int date_lo,
    int date_hi,
    long long* priority_counts,
    int num_priorities
) {
    __shared__ long long s_counts[MAX_PRIORITIES];
    if (threadIdx.x < num_priorities) s_counts[threadIdx.x] = 0;
    __syncthreads();

    long long local_counts[MAX_PRIORITIES] = {0};
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Grid-stride loop for robustness, though 1D grid usually covers
    for (int64_t i = idx; i < n_orders; i += blockDim.x * gridDim.x) {
        int date = o_orderdate[i];
        if (date >= date_lo && date < date_hi) {
            if (binary_search(valid_l_keys, n_valid_keys, o_orderkey[i])) {
                int p = o_priority[i];
                if (p >= 0 && p < num_priorities) {
                    local_counts[p]++;
                }
            }
        }
    }

    // Reduce local to shared
    for (int p = 0; p < num_priorities; p++) {
        if (local_counts[p] > 0) {
            atomicAdd(&s_counts[p], local_counts[p]);
        }
    }
    __syncthreads();

    // Reduce shared to global
    if (threadIdx.x == 0) {
        for (int p = 0; p < num_priorities; p++) {
            atomicAdd(&priority_counts[p], s_counts[p]);
        }
    }
}

std::vector<torch::Tensor> q4_launcher(
    torch::Tensor o_orderkey,
    torch::Tensor o_orderdate,
    torch::Tensor o_priority,
    torch::Tensor valid_l_keys,
    int date_lo,
    int date_hi,
    int num_priorities
) {
    o_orderkey = o_orderkey.cuda().contiguous();
    o_orderdate = o_orderdate.cuda().contiguous();
    o_priority = o_priority.cuda().contiguous();
    valid_l_keys = valid_l_keys.cuda().contiguous();

    int64_t n_orders = o_orderkey.size(0);
    int64_t n_valid_keys = valid_l_keys.size(0);

    auto opts = torch::dtype(torch::kInt64).device(torch::kCUDA);
    auto counts = torch::zeros({num_priorities}, opts);

    if (n_orders == 0 || n_valid_keys == 0) return {counts};

    int blocks = (n_orders + BLOCK_SIZE - 1) / BLOCK_SIZE;
    // Cap blocks to avoid launch issues on some drivers, though H100 supports large grids
    if (blocks > 65535) blocks = 65535; 

    q4_kernel<<<blocks, BLOCK_SIZE>>>(
        o_orderkey.data_ptr<long long>(),
        o_orderdate.data_ptr<int>(),
        o_priority.data_ptr<int>(),
        n_orders,
        valid_l_keys.data_ptr<long long>(),
        n_valid_keys,
        date_lo,
        date_hi,
        counts.data_ptr<long long>(),
        num_priorities
    );
    
    // Check for errors (optional in production, good for debug)
    // cudaDeviceSynchronize(); 

    return {counts};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q4_launcher", &q4_launcher, "TPC-H Q4 CUDA Kernel");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q4_cuda_")
    cu_path = os.path.join(tmpdir, "_kernels.cu")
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
        verbose=False,
    )

try:
    _EXT = _load_cuda()
except Exception:
    _EXT = None

def _query_core(
    o_orderkey: torch.Tensor,
    o_orderdate_days: torch.Tensor,
    o_priority_codes: torch.Tensor,
    l_orderkey: torch.Tensor,
    l_commitdate_days: torch.Tensor,
    l_receiptdate_days: torch.Tensor,
    date_lo_days: int,
    date_hi_days: int,
    num_priorities: int,
) -> torch.Tensor:
    """
    Executes the hot path on GPU using fused CUDA kernel.
    1. Filters lineitems (commit < receipt) and extracts unique orderkeys (PyTorch).
    2. Launches CUDA kernel to scan orders, filter by date, check exists (binary search), and aggregate priorities.
    """
    if _EXT is None:
        raise RuntimeError("CUDA extension failed to load")

    # Lineitem filter & unique (PyTorch is efficient here)
    line_mask = l_commitdate_days < l_receiptdate_days
    qualifying_l_orderkey = l_orderkey[line_mask]
    unique_keys = torch.unique(qualifying_l_orderkey)
    
    # Ensure tensors are contiguous for CUDA kernel
    o_orderkey = o_orderkey.contiguous()
    o_orderdate_days = o_orderdate_days.contiguous()
    o_priority_codes = o_priority_codes.contiguous()
    unique_keys = unique_keys.contiguous()

    counts_list = _EXT.q4_launcher(
        o_orderkey,
        o_orderdate_days,
        o_priority_codes,
        unique_keys,
        date_lo_days,
        date_hi_days,
        num_priorities,
    )
    return counts_list[0]

def run_query(
    tables: dict[str, cudf.DataFrame],
    date_lo: str = "1993-07-01",
    date_hi: str = "1993-10-01",
) -> cudf.DataFrame:
    """
    SQL: SELECT o_orderpriority, count(*) AS order_count FROM orders WHERE o_orderdate >= CAST('1993-07-01' AS date) AND o_orderdate < CAST('1993-10-01' AS date) AND EXISTS (SELECT * FROM lineitem WHERE l_orderkey = o_orderkey AND l_commitdate < l_receiptdate) GROUP BY o_orderpriority ORDER BY o_orderpriority;
    Description: TPC-H Q4 - Counts orders per priority within a date range where at least one lineitem shipped late. 
                 Uses fused CUDA kernel for order scanning and aggregation to minimize memory passes.
    Params:
        date_lo (str): inclusive lower bound for o_orderdate.
        date_hi (str): exclusive upper bound for o_orderdate.
    """
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    date_lo_days = int(pd.to_datetime(date_lo).timestamp() // 86400)
    date_hi_days = int(pd.to_datetime(date_hi).timestamp() // 86400)

    # Encode priority as categorical codes
    priority_cat = df_orders["o_orderpriority"].astype("category")
    priority_codes = priority_cat.cat.codes
    priority_categories = priority_cat.cat.categories.to_pandas().tolist()
    num_priorities = len(priority_categories)

    # Prepare tensors
    o_orderkey_t = torch.as_tensor(df_orders["o_orderkey"].to_cupy(), dtype=torch.int64)
    o_orderdate_days_t = torch.as_tensor(
        ((df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    o_priority_codes_t = torch.as_tensor(priority_codes.to_cupy(), dtype=torch.int32)

    l_orderkey_t = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64)
    l_commitdate_days_t = torch.as_tensor(
        ((df_lineitem["l_commitdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    l_receiptdate_days_t = torch.as_tensor(
        ((df_lineitem["l_receiptdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )

    counts_t = _query_core(
        o_orderkey_t,
        o_orderdate_days_t,
        o_priority_codes_t,
        l_orderkey_t,
        l_commitdate_days_t,
        l_receiptdate_days_t,
        date_lo_days,
        date_hi_days,
        num_priorities,
    )

    # Filter non-zero counts and map back to strings
    nz = counts_t > 0
    priority_ids_t = torch.arange(num_priorities, device=counts_t.device, dtype=torch.int64)[nz]
    final_counts_t = counts_t[nz]

    priority_ids_host = priority_ids_t.cpu().tolist()
    priority_strs = [priority_categories[i] for i in priority_ids_host]

    result = cudf.DataFrame({
        "o_orderpriority": cudf.Series(priority_strs, dtype="object"),
        "order_count": final_counts_t,
    })
    result = result.sort_values("o_orderpriority").reset_index(drop=True)
    return result
