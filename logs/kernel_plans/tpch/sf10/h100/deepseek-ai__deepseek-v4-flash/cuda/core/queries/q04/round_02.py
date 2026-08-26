import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cstdint>

#define BLOCK_SIZE 1024
#define MAX_PRIORITIES 8

__global__ void q4_kernel(
    const int64_t* __restrict__ o_orderkey,
    const int32_t* __restrict__ o_orderdate,
    const int32_t* __restrict__ o_priority,
    const int64_t* __restrict__ l_orderkey,
    const int32_t* __restrict__ l_commitdate,
    const int32_t* __restrict__ l_receiptdate,
    int32_t date_lo,
    int32_t date_hi,
    int64_t n_orders,
    int64_t n_lineitems,
    int64_t* __restrict__ out_counts
) {
    __shared__ int64_t order_set[BLOCK_SIZE];
    __shared__ int32_t order_prio[BLOCK_SIZE];
    __shared__ int order_count;

    if (threadIdx.x == 0) order_count = 0;
    __syncthreads();

    // Phase 1: Filter orders by date range
    int64_t ord_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (ord_idx < n_orders) {
        int32_t od = o_orderdate[ord_idx];
        if (od >= date_lo && od < date_hi) {
            int64_t pos = atomicAdd(&order_count, 1);
            if (pos < BLOCK_SIZE) {
                order_set[pos] = o_orderkey[ord_idx];
                order_prio[pos] = o_priority[ord_idx];
            }
        }
    }
    __syncthreads();

    int n_filtered = order_count;
    __syncthreads();

    // Phase 2: Scan lineitems, check commit < receipt, build unique keys
    __shared__ int64_t line_set[BLOCK_SIZE];
    __shared__ int line_countM;
    if (threadIdx.x == 0) line_countM = 0;
    __syncthreads();

    // We'll process lineitems in blocks, building a set of qualifying order keys
    // Use a simple shared-memory hash set approach
    __shared__ int64_t line_test_idx;
    if (threadIdx.x == 0) line_test_idx = 0;
    __syncthreads();

    for (int64_t i = 0; i < n_lineitems; i += BLOCK_SIZE) {
        int64_t idx = i + threadIdx.x;
        if (idx < n_lineitems) {
            if (l_commitdate[idx] < l_receiptdate[idx]) {
                int64_t qkey = l_orderkey[idx];
                // Try to insert into set (shared memory)
                // No duplicates needed - just check if already there
                bool already = false;
                for (int j = 0; j < line_countM; j++) {
                    if (line_set[j] == qkey) {
                        already = true;
                        break;
                    }
                }
                if (!already) {
                    int64_t pos = atomicAdd(&line_countM, 1);
                    if (pos < BLOCK_SIZE) {
                        line_set[pos] = qkey;
                    }
                }
            }
        }
    }
    __syncthreads();

    int n_qualifying = line_countM;
    __syncthreads();

    // Phase 3: For each filtered order, check if key exists in qualifying set
    __shared__ int64_t local_counts[MAX_PRIORITIES];
    if (threadIdx.x < MAX_PRIORITIES) {
        local_counts[threadIdx.x] = 0;
    }
    __syncthreads();

    for (int i = threadIdx.x; i < n_filtered; i += blockDim.x) {
        int64_t ok = order_set[i];
        bool found = false;
        for (int j = 0; j < n_qualifying; j++) {
            if (line_set[j] == ok) {
                found = true;
                break;
            }
        }
        if (found) {
            int32_t p = order_prio[i];
            if (p >= 0 && p < MAX_PRIORITIES) {
                atomicAdd((unsigned long long*)(&local_counts[p]), 1ULL);
            }
        }
    }
    __syncthreads();

    // Write to global output
    if (threadIdx.x < MAX_PRIORITIES) {
        atomicAdd((unsigned long long*)(&out_counts[threadIdx.x]), (unsigned long long)local_counts[threadIdx.x]);
    }
}

void q4_launcher(
    torch::Tensor o_orderkey,
    torch::Tensor o_orderdate,
    torch::Tensor o_priority,
    torch::Tensor l_orderkey,
    torch::Tensor l_commitdate,
    torch::Tensor l_receiptdate,
    int32_t date_lo,
    int32_t date_hi,
    torch::Tensor out_counts
) {
    auto n_orders = o_orderkey.numel();
    auto n_lineitems = l_orderkey.numel();

    o_orderkey = o_orderkey.contiguous().cuda();
    o_orderdate = o_orderdate.contiguous().cuda();
    o_priority = o_priority.contiguous().cuda();
    l_orderkey = l_orderkey.contiguous().cuda();
    l_commitdate = l_commitdate.contiguous().cuda();
    l_receiptdate = l_receiptdate.contiguous().cuda();
    out_counts = out_counts.contiguous().cuda();

    int blocks = (n_orders + BLOCK_SIZE - 1) / BLOCK_SIZE;
    if (blocks > 256) blocks = 256;

    q4_kernel<<<blocks, BLOCK_SIZE>>>(
        o_orderkey.data_ptr<int64_t>(),
        o_orderdate.data_ptr<int32_t>(),
        o_priority.data_ptr<int32_t>(),
        l_orderkey.data_ptr<int64_t>(),
        l_commitdate.data_ptr<int32_t>(),
        l_receiptdate.data_ptr<int32_t>(),
        date_lo, date_hi,
        n_orders, n_lineitems,
        out_counts.data_ptr<int64_t>()
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q4_launcher", &q4_launcher, "TPC-H Q4 priority counts (CUDA)");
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
    Fused CUDA kernel that:
    1. Filters orders by date range
    2. Finds lineitems where commitdate < receiptdate
    3. Existence check via shared memory sets
    4. Count per priority
    
    Returns (priority_ids, counts) tensors on GPU.
    """
    MAX_PRIORITIES = 8
    out_counts = torch.zeros(MAX_PRIORITIES, dtype=torch.int64, device='cuda')
    
    # Move tensors to CUDA if not already
    o_orderkey = o_orderkey.contiguous().cuda() if not o_orderkey.is_cuda else o_orderkey.contiguous()
    o_orderdate_days = o_orderdate_days.contiguous().cuda() if not o_orderdate_days.is_cuda else o_orderdate_days.contiguous()
    o_orderpriority_codes = o_orderpriority_codes.contiguous().cuda() if not o_orderpriority_codes.is_cuda else o_orderpriority_codes.contiguous()
    l_orderkey = l_orderkey.contiguous().cuda() if not l_orderkey.is_cuda else l_orderkey.contiguous()
    l_commitdate_days = l_commitdate_days.contiguous().cuda() if not l_commitdate_days.is_cuda else l_commitdate_days.contiguous()
    l_receiptdate_days = l_receiptdate_days.contiguous().cuda() if not l_receiptdate_days.is_cuda else l_receiptdate_days.contiguous()
    
    _EXT.q4_launcher(
        o_orderkey,
        o_orderdate_days,
        o_orderpriority_codes,
        l_orderkey,
        l_commitdate_days,
        l_receiptdate_days,
        date_lo_days,
        date_hi_days,
        out_counts
    )
    
    # Filter non-zero counts
    nz = out_counts > 0
    priority_ids = torch.arange(num_priorities, device='cuda', dtype=torch.int64)[nz]
    counts = out_counts[nz]
    
    return priority_ids, counts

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
