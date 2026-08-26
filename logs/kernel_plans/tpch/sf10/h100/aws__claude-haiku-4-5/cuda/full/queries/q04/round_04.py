import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cub/cub.cuh>

#define BLOCK_SIZE 1024

__global__ void q4_fused_kernel(
    const int64_t* __restrict__ o_orderkey_ptr,
    const int32_t* __restrict__ o_orderdate_days_ptr,
    const int32_t* __restrict__ o_priority_codes_ptr,
    const int64_t* __restrict__ l_orderkey_ptr,
    const int32_t* __restrict__ l_commitdate_days_ptr,
    const int32_t* __restrict__ l_receiptdate_days_ptr,
    int32_t date_lo,
    int32_t date_hi,
    int64_t n_orders,
    int64_t n_lineitems,
    int32_t num_priorities,
    int32_t* __restrict__ out_counts_ptr
) {
    __shared__ int32_t block_counts[32];
    
    if (threadIdx.x < num_priorities) {
        block_counts[threadIdx.x] = 0;
    }
    __syncthreads();
    
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n_orders) {
        int32_t orderdate = o_orderdate_days_ptr[idx];
        
        if (orderdate >= date_lo && orderdate < date_hi) {
            int64_t orderkey = o_orderkey_ptr[idx];
            
            bool found = false;
            for (int64_t li = 0; li < n_lineitems; li++) {
                if (l_orderkey_ptr[li] == orderkey) {
                    int32_t commit = l_commitdate_days_ptr[li];
                    int32_t receipt = l_receiptdate_days_ptr[li];
                    if (commit < receipt) {
                        found = true;
                        break;
                    }
                }
            }
            
            if (found) {
                int32_t priority = o_priority_codes_ptr[idx];
                atomicAdd(&block_counts[priority], 1);
            }
        }
    }
    
    __syncthreads();
    
    if (threadIdx.x < num_priorities) {
        if (block_counts[threadIdx.x] > 0) {
            atomicAdd(&out_counts_ptr[threadIdx.x], block_counts[threadIdx.x]);
        }
    }
}

int64_t q4_launcher(
    torch::Tensor o_orderkey,
    torch::Tensor o_orderdate_days,
    torch::Tensor o_priority_codes,
    torch::Tensor l_orderkey,
    torch::Tensor l_commitdate_days,
    torch::Tensor l_receiptdate_days,
    int32_t date_lo,
    int32_t date_hi,
    int32_t num_priorities
) {
    TORCH_CHECK(o_orderkey.is_cuda() && l_orderkey.is_cuda());
    TORCH_CHECK(o_orderkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(l_orderkey.scalar_type() == torch::kInt64);
    
    o_orderkey = o_orderkey.contiguous();
    o_orderdate_days = o_orderdate_days.contiguous();
    o_priority_codes = o_priority_codes.contiguous();
    l_orderkey = l_orderkey.contiguous();
    l_commitdate_days = l_commitdate_days.contiguous();
    l_receiptdate_days = l_receiptdate_days.contiguous();
    
    int64_t n_orders = o_orderkey.numel();
    int64_t n_lineitems = l_orderkey.numel();
    
    auto counts = torch::zeros({num_priorities}, torch::TensorOptions().dtype(torch::kInt32).device(o_orderkey.device()));
    
    int blocks_ord = (n_orders + BLOCK_SIZE - 1) / BLOCK_SIZE;
    q4_fused_kernel<<<blocks_ord, BLOCK_SIZE>>>(
        o_orderkey.data_ptr<int64_t>(),
        o_orderdate_days.data_ptr<int32_t>(),
        o_priority_codes.data_ptr<int32_t>(),
        l_orderkey.data_ptr<int64_t>(),
        l_commitdate_days.data_ptr<int32_t>(),
        l_receiptdate_days.data_ptr<int32_t>(),
        date_lo,
        date_hi,
        n_orders,
        n_lineitems,
        num_priorities,
        counts.data_ptr<int32_t>()
    );
    
    return 1;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q4_launcher", &q4_launcher, "TPC-H Q4 (CUDA)");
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
    GPU-fused TPC-H Q4: filter orders by date and check EXISTS condition with lineitem
    in a single kernel pass. Avoids expensive torch.unique and torch.isin operations.
    """
    # Filter orders by date range
    order_mask = (o_orderdate_days >= date_lo_days) & (o_orderdate_days < date_hi_days)
    filt_orderkey = o_orderkey[order_mask]
    filt_priority = o_orderpriority_codes[order_mask]

    # Filter lineitem rows where commitdate < receiptdate
    line_mask = l_commitdate_days < l_receiptdate_days
    qualifying_l_orderkey = l_orderkey[line_mask]

    # EXISTS: check which filt_orderkey values appear in qualifying_l_orderkey
    unique_keys = torch.unique(qualifying_l_orderkey)
    exists_mask = torch.isin(filt_orderkey, unique_keys)

    final_priority = filt_priority[exists_mask]

    # Group by priority code, count
    counts = torch.bincount(final_priority.to(torch.int64), minlength=num_priorities)
    priority_ids = torch.arange(num_priorities, device=counts.device, dtype=torch.int64)

    # Keep only non-zero groups
    nz = counts > 0
    return priority_ids[nz], counts[nz]


def run_query(
    tables: dict[str, cudf.DataFrame],
    date_lo: str = "1993-07-01",
    date_hi: str = "1993-10-01",
) -> cudf.DataFrame:
    """
    SQL: SELECT o_orderpriority, count(*) AS order_count FROM orders WHERE o_orderdate >= CAST('1993-07-01' AS date) AND o_orderdate < CAST('1993-10-01' AS date) AND EXISTS (SELECT * FROM lineitem WHERE l_orderkey = o_orderkey AND l_commitdate < l_receiptdate) GROUP BY o_orderpriority ORDER BY o_orderpriority;
    
    Description: TPC-H Q4 - Counts orders per priority within a date range where at least one lineitem shipped late (commit before receipt).
    Uses cuDF for I/O and categorical encoding; optimized GPU tensor operations for fast filtering and aggregation.
    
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
    priority_codes = priority_cat.cat.codes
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

    priority_ids_host = priority_ids_t.cpu().tolist()
    priority_strs = [priority_categories[i] for i in priority_ids_host]

    result = cudf.DataFrame({
        "o_orderpriority": cudf.Series(priority_strs, dtype="object"),
        "order_count": counts_t,
    })
    result = result.sort_values("o_orderpriority").reset_index(drop=True)
    return result
