import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 512

__device__ bool binary_search_exists(const int64_t* keys, int64_t n, int64_t val) {
    int64_t left = 0, right = n - 1;
    while (left <= right) {
        int64_t mid = left + ((right - left) >> 1);
        int64_t k = keys[mid];
        if (k == val) return true;
        if (k < val) left = mid + 1;
        else right = mid - 1;
    }
    return false;
}

__global__ void q4_kernel(
    const int64_t* __restrict__ o_orderkey,
    const int32_t* __restrict__ o_orderdate,
    const int32_t* __restrict__ o_priority,
    const int64_t* __restrict__ valid_keys,
    int64_t n_valid_keys,
    int32_t date_lo,
    int32_t date_hi,
    int64_t n_orders,
    int32_t num_priorities,
    unsigned long long* __restrict__ priority_counts
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_orders) return;

    int32_t odate = o_orderdate[idx];
    // Filter by date range
    if (odate >= date_lo && odate < date_hi) {
        int64_t okey = o_orderkey[idx];
        // EXISTS check via binary search on sorted unique lineitem orderkeys
        if (binary_search_exists(valid_keys, n_valid_keys, okey)) {
            int32_t prio = o_priority[idx];
            if (prio >= 0 && prio < num_priorities) {
                atomicAdd(&priority_counts[prio], 1ULL);
            }
        }
    }
}

void q4_launcher(
    torch::Tensor o_orderkey,
    torch::Tensor o_orderdate,
    torch::Tensor o_priority,
    torch::Tensor valid_keys,
    torch::Tensor priority_counts,
    int32_t date_lo,
    int32_t date_hi,
    int32_t num_priorities
) {
    TORCH_CHECK(o_orderkey.is_cuda(), "o_orderkey must be CUDA");
    TORCH_CHECK(o_orderdate.is_cuda(), "o_orderdate must be CUDA");
    TORCH_CHECK(o_priority.is_cuda(), "o_priority must be CUDA");
    TORCH_CHECK(valid_keys.is_cuda(), "valid_keys must be CUDA");
    TORCH_CHECK(priority_counts.is_cuda(), "priority_counts must be CUDA");

    TORCH_CHECK(o_orderkey.is_contiguous());
    TORCH_CHECK(o_orderdate.is_contiguous());
    TORCH_CHECK(o_priority.is_contiguous());
    TORCH_CHECK(valid_keys.is_contiguous());
    TORCH_CHECK(priority_counts.is_contiguous());

    TORCH_CHECK(o_orderkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(o_orderdate.scalar_type() == torch::kInt32);
    TORCH_CHECK(o_priority.scalar_type() == torch::kInt32);
    TORCH_CHECK(valid_keys.scalar_type() == torch::kInt64);
    TORCH_CHECK(priority_counts.scalar_type() == torch::kInt64);

    int64_t n_orders = o_orderkey.numel();
    int64_t n_valid_keys = valid_keys.numel();

    if (n_orders == 0) return;

    int blocks = (n_orders + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    q4_kernel<<<blocks, BLOCK_SIZE>>>(
        o_orderkey.data_ptr<int64_t>(),
        o_orderdate.data_ptr<int32_t>(),
        o_priority.data_ptr<int32_t>(),
        valid_keys.data_ptr<int64_t>(),
        n_valid_keys,
        date_lo,
        date_hi,
        n_orders,
        num_priorities,
        reinterpret_cast<unsigned long long*>(priority_counts.data_ptr<int64_t>())
    );

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        AT_ERROR("CUDA kernel launch error: ", cudaGetErrorString(err));
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q4_launcher", &q4_launcher, "TPC-H Q4 fused order scan + exists + agg");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q4_cuda_")
    cu_path = os.path.join(tmpdir, "_q4_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    # H100 is sm_90
    return load(
        name="q4_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()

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
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Executes the hot path on GPU using a fused CUDA kernel.
    
    1. Filters lineitems (commit < receipt) and extracts unique orderkeys (valid_keys).
    2. Launches CUDA kernel to scan orders:
       - Filter by date range.
       - Binary search valid_keys for EXISTS.
       - Atomic increment priority counts.
       
    This fuses the date filter, join check, and aggregation into one pass over orders,
    reducing memory bandwidth and kernel launch overhead compared to eager PyTorch.
    """
    # 1. Prepare valid orderkeys from lineitem (Filter + Unique)
    # This part is memory-bound but unique is highly optimized in PyTorch.
    line_mask = l_commitdate_days < l_receiptdate_days
    qualifying_l_orderkey = l_orderkey[line_mask]
    # unique() returns sorted values on CUDA
    valid_keys = qualifying_l_orderkey.unique()
    
    # 2. Prepare output buffer for counts
    priority_counts = torch.zeros(num_priorities, dtype=torch.int64, device=o_orderkey.device)
    
    # 3. Launch fused kernel for Order scan + Join + Agg
    _EXT.q4_launcher(
        o_orderkey,
        o_orderdate_days,
        o_priority_codes,
        valid_keys,
        priority_counts,
        date_lo_days,
        date_hi_days,
        num_priorities,
    )
    
    # 4. Extract non-zero results (matching reference behavior)
    nz = priority_counts > 0
    priority_ids = torch.arange(num_priorities, device=priority_counts.device, dtype=torch.int64)[nz]
    counts = priority_counts[nz]
    
    return priority_ids, counts


def run_query(
    tables: dict[str, cudf.DataFrame],
    date_lo: str = "1993-07-01",
    date_hi: str = "1993-10-01",
) -> cudf.DataFrame:
    """
    SQL: SELECT o_orderpriority, count(*) AS order_count FROM orders WHERE o_orderdate >= CAST('1993-07-01' AS date) AND o_orderdate < CAST('1993-10-01' AS date) AND EXISTS (SELECT * FROM lineitem WHERE l_orderkey = o_orderkey AND l_commitdate < l_receiptdate) GROUP BY o_orderpriority ORDER BY o_orderpriority;
    
    Description: 
    TPC-H Q4 - Counts orders per priority within a date range where at least one lineitem shipped late.
    
    Optimization Strategy (CUDA `full`):
    - **cuDF**: Handles string encoding (priority -> codes) and date parsing.
    - **PyTorch**: Handles lineitem filtering and unique key extraction (highly optimized).
    - **CUDA Kernel**: Fused pass over `orders` table.
      - Reads order date, key, priority.
      - Checks date range (register).
      - Checks EXISTS via binary search on sorted lineitem keys (L2 cached).
      - Updates global priority counts via atomics (one per thread).
    - **Benefit**: Eliminates intermediate filtered order tensors and separate `isin`/`bincount` kernels. 
      Reduces HBM traffic for the large `orders` table by processing rows in-place.
    
    Params:
        tables (dict[str, cudf.DataFrame]): Input tables ('orders', 'lineitem').
        date_lo (str): Inclusive lower bound for o_orderdate.
        date_hi (str): Exclusive upper bound for o_orderdate.
    """
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    date_lo_days = int(pd.to_datetime(date_lo).timestamp() // 86400)
    date_hi_days = int(pd.to_datetime(date_hi).timestamp() // 86400)

    # Encode o_orderpriority as categorical for groupby on GPU
    priority_cat = df_orders["o_orderpriority"].astype("category")
    priority_codes = priority_cat.cat.codes  # int codes
    priority_categories = priority_cat.cat.categories.to_pandas().tolist()
    num_priorities = len(priority_categories)

    # Transfer data to GPU tensors
    # Dates: int32 epoch days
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

    priority_ids_t, counts_t = _query_core(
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

    # Map codes back to priority strings and sort
    priority_ids_host = priority_ids_t.cpu().tolist()
    priority_strs = [priority_categories[i] for i in priority_ids_host]

    result = cudf.DataFrame({
        "o_orderpriority": cudf.Series(priority_strs, dtype="object"),
        "order_count": counts_t,
    })
    result = result.sort_values("o_orderpriority").reset_index(drop=True)
    return result
