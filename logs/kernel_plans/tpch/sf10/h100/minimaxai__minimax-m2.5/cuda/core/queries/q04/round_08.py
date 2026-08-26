import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <iostream>

#define BLOCK_SIZE 1024

// Kernel to count orders by priority using hash set lookup
__global__ void count_orders_kernel(
    const int64_t* __restrict__ o_orderkey,
    const int32_t* __restrict__ o_orderdate,
    const int32_t* __restrict__ o_priority,
    const int64_t* __restrict__ qualifying_keys,
    int64_t n_orders,
    int64_t n_qualifying,
    int32_t date_lo,
    int32_t date_hi,
    int32_t num_priorities,
    int32_t* __restrict__ counts_out
) {
    __shared__ int32_t block_counts[16];
    int32_t tid = threadIdx.x;
    
    // Initialize shared memory
    if (tid < num_priorities) {
        block_counts[tid] = 0;
    }
    __syncthreads();
    
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n_orders) {
        // Filter by date range
        int32_t order_date = o_orderdate[idx];
        if (order_date >= date_lo && order_date < date_hi) {
            // Check if orderkey exists in qualifying keys
            int64_t key = o_orderkey[idx];
            bool found = false;
            for (int64_t i = 0; i < n_qualifying; i++) {
                if (qualifying_keys[i] == key) {
                    found = true;
                    break;
                }
            }
            if (found) {
                int32_t priority = o_priority[idx];
                if (priority >= 0 && priority < num_priorities) {
                    atomicAdd(&block_counts[priority], 1);
                }
            }
        }
    }
    
    __syncthreads();
    
    // Reduce block counts to global
    if (tid < num_priorities) {
        int32_t count = block_counts[tid];
        if (count > 0) {
            atomicAdd(&counts_out[tid], count);
        }
    }
}

torch::Tensor query_launcher(
    torch::Tensor o_orderkey,
    torch::Tensor o_orderdate,
    torch::Tensor o_priority,
    torch::Tensor qualifying_keys,
    int32_t date_lo,
    int32_t date_hi,
    int32_t num_priorities
) {
    TORCH_CHECK(o_orderkey.is_cuda(), "o_orderkey must be CUDA tensor");
    TORCH_CHECK(o_orderdate.is_cuda(), "o_orderdate must be CUDA tensor");
    TORCH_CHECK(o_priority.is_cuda(), "o_priority must be CUDA tensor");
    TORCH_CHECK(qualifying_keys.is_cuda(), "qualifying_keys must be CUDA tensor");
    
    // Ensure contiguous
    o_orderkey = o_orderkey.contiguous();
    o_orderdate = o_orderdate.contiguous();
    o_priority = o_priority.contiguous();
    qualifying_keys = qualifying_keys.contiguous();
    
    int64_t n_orders = o_orderkey.numel();
    int64_t n_qualifying = qualifying_keys.numel();
    
    // Allocate output counts
    auto counts_opts = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    torch::Tensor counts = torch::zeros({num_priorities}, counts_opts);
    
    // Count orders by priority using hash set lookup
    int64_t query_blocks = (n_orders + BLOCK_SIZE - 1) / BLOCK_SIZE;
    count_orders_kernel<<<query_blocks, BLOCK_SIZE>>>(
        o_orderkey.data_ptr<int64_t>(),
        o_orderdate.data_ptr<int32_t>(),
        o_priority.data_ptr<int32_t>(),
        qualifying_keys.data_ptr<int64_t>(),
        n_orders,
        n_qualifying,
        date_lo,
        date_hi,
        num_priorities,
        counts.data_ptr<int32_t>()
    );
    
    cudaDeviceSynchronize();
    
    // Convert to int64 and return
    return counts.to(torch::kInt64);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("query_launcher", &query_launcher, "TPC-H Q4 CUDA kernel");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q4_cuda_")
    cu_path = os.path.join(tmpdir, "_q4_kernels.cu")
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


def _query_core(
    o_orderkey: torch.Tensor,
    o_orderdate_days: torch.Tensor,
    o_orderpriority_codes: torch.Tensor,
    l_orderkey: torch.Tensor,
    l_commitdate_days: torch.Tensor,
    l_receiptdate_days: torch.Tensor,
    date_lo_days: int,
    date_hi_days: int,
    num_priorities: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    CUDA hot path for TPC-H Q4: filter orders by date, check EXISTS via sorted unique keys,
    aggregate by priority. Uses sorted unique for exact membership testing.
    """
    # Filter lineitems: keep rows where commit < receipt (late shipments)
    line_mask = l_commitdate_days < l_receiptdate_days
    qualifying_l_orderkey = l_orderkey[line_mask]
    
    # Get unique order keys from qualifying lineitems (on GPU via torch)
    unique_keys = torch.unique(qualifying_l_orderkey)
    
    # Use CUDA kernel for final aggregation
    counts = _EXT.query_launcher(
        o_orderkey,
        o_orderdate_days,
        o_orderpriority_codes,
        unique_keys,
        date_lo_days,
        date_hi_days,
        num_priorities,
    )
    
    # Get non-zero priorities
    nz = counts > 0
    priority_ids = torch.arange(num_priorities, device=counts.device, dtype=torch.int64)[nz]
    final_counts = counts[nz]
    
    return priority_ids, final_counts


def run_query(
    tables: dict[str, cudf.DataFrame],
    date_lo: str = "1993-07-01",
    date_hi: str = "1993-10-01",
) -> cudf.DataFrame:
    """
    SQL: SELECT o_orderpriority, count(*) AS order_count FROM orders WHERE o_orderdate >= CAST('1993-07-01' AS date) AND o_orderdate < CAST('1993-10-01' AS date) AND EXISTS (SELECT * FROM lineitem WHERE l_orderkey = o_orderkey AND l_commitdate < l_receiptdate) GROUP BY o_orderpriority ORDER BY o_orderpriority;
    Description: TPC-H Q4 - Counts orders per priority within a date range where at least one lineitem shipped late (commit before receipt).
    Params:
        date_lo (str): inclusive lower bound for o_orderdate.
        date_hi (str): exclusive upper bound for o_orderdate.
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
