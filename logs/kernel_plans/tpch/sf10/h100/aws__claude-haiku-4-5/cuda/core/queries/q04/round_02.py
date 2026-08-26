import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>

#define BLOCK_SIZE 1024

__global__ void q4_filter_kernel(
    const int64_t* __restrict__ o_orderkey,
    const int32_t* __restrict__ o_orderdate_days,
    const int32_t* __restrict__ o_priority_codes,
    int32_t date_lo,
    int32_t date_hi,
    int32_t* __restrict__ out_orderkey,
    int32_t* __restrict__ out_priority,
    unsigned long long* __restrict__ out_count,
    int64_t n_orders
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n_orders) {
        int32_t date = o_orderdate_days[idx];
        if (date >= date_lo && date < date_hi) {
            unsigned long long write_idx = atomicAdd(out_count, 1ULL);
            out_orderkey[write_idx] = (int32_t)(o_orderkey[idx] & 0xFFFFFFFF);
            out_priority[write_idx] = o_priority_codes[idx];
        }
    }
}

__global__ void q4_lineitem_filter_kernel(
    const int64_t* __restrict__ l_orderkey,
    const int32_t* __restrict__ l_commitdate_days,
    const int32_t* __restrict__ l_receiptdate_days,
    int64_t* __restrict__ out_orderkey,
    unsigned long long* __restrict__ out_count,
    int64_t n_lineitem
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n_lineitem) {
        if (l_commitdate_days[idx] < l_receiptdate_days[idx]) {
            unsigned long long write_idx = atomicAdd(out_count, 1ULL);
            out_orderkey[write_idx] = l_orderkey[idx];
        }
    }
}

__global__ void q4_exists_and_count_kernel(
    const int32_t* __restrict__ filt_orderkey,
    const int32_t* __restrict__ filt_priority,
    const int64_t* __restrict__ qual_orderkey,
    int64_t n_filt,
    int64_t n_qual,
    int32_t* __restrict__ counts,
    int32_t num_priorities
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n_filt) {
        int32_t ok = filt_orderkey[idx];
        int32_t prio = filt_priority[idx];
        
        bool found = false;
        for (int64_t j = 0; j < n_qual; j++) {
            if ((int32_t)(qual_orderkey[j] & 0xFFFFFFFF) == ok) {
                found = true;
                break;
            }
        }
        
        if (found) {
            atomicAdd(&counts[prio], 1);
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
    int32_t num_priorities,
    torch::Tensor out_counts
) {
    if (!o_orderkey.is_cuda()) o_orderkey = o_orderkey.cuda();
    if (!o_orderdate_days.is_cuda()) o_orderdate_days = o_orderdate_days.cuda();
    if (!o_priority_codes.is_cuda()) o_priority_codes = o_priority_codes.cuda();
    if (!l_orderkey.is_cuda()) l_orderkey = l_orderkey.cuda();
    if (!l_commitdate_days.is_cuda()) l_commitdate_days = l_commitdate_days.cuda();
    if (!l_receiptdate_days.is_cuda()) l_receiptdate_days = l_receiptdate_days.cuda();
    
    o_orderkey = o_orderkey.contiguous();
    o_orderdate_days = o_orderdate_days.contiguous();
    o_priority_codes = o_priority_codes.contiguous();
    l_orderkey = l_orderkey.contiguous();
    l_commitdate_days = l_commitdate_days.contiguous();
    l_receiptdate_days = l_receiptdate_days.contiguous();
    
    int64_t n_orders = o_orderkey.numel();
    int64_t n_lineitem = l_orderkey.numel();
    
    auto filt_count_dev = torch::zeros({1}, torch::TensorOptions().dtype(torch::kInt64).device(o_orderkey.device()));
    auto filt_orderkey = torch::zeros({n_orders}, torch::TensorOptions().dtype(torch::kInt32).device(o_orderkey.device()));
    auto filt_priority = torch::zeros({n_orders}, torch::TensorOptions().dtype(torch::kInt32).device(o_orderkey.device()));
    
    int blocks = (n_orders + BLOCK_SIZE - 1) / BLOCK_SIZE;
    q4_filter_kernel<<<blocks, BLOCK_SIZE>>>(
        o_orderkey.data_ptr<int64_t>(),
        o_orderdate_days.data_ptr<int32_t>(),
        o_priority_codes.data_ptr<int32_t>(),
        date_lo, date_hi,
        filt_orderkey.data_ptr<int32_t>(),
        filt_priority.data_ptr<int32_t>(),
        (unsigned long long*)filt_count_dev.data_ptr<int64_t>(),
        n_orders
    );
    
    int64_t n_filt = filt_count_dev.item<int64_t>();
    
    auto qual_count_dev = torch::zeros({1}, torch::TensorOptions().dtype(torch::kInt64).device(l_orderkey.device()));
    auto qual_orderkey = torch::zeros({n_lineitem}, torch::TensorOptions().dtype(torch::kInt64).device(l_orderkey.device()));
    
    blocks = (n_lineitem + BLOCK_SIZE - 1) / BLOCK_SIZE;
    q4_lineitem_filter_kernel<<<blocks, BLOCK_SIZE>>>(
        l_orderkey.data_ptr<int64_t>(),
        l_commitdate_days.data_ptr<int32_t>(),
        l_receiptdate_days.data_ptr<int32_t>(),
        qual_orderkey.data_ptr<int64_t>(),
        (unsigned long long*)qual_count_dev.data_ptr<int64_t>(),
        n_lineitem
    );
    
    int64_t n_qual = qual_count_dev.item<int64_t>();
    
    blocks = (n_filt + BLOCK_SIZE - 1) / BLOCK_SIZE;
    q4_exists_and_count_kernel<<<blocks, BLOCK_SIZE>>>(
        filt_orderkey.data_ptr<int32_t>(),
        filt_priority.data_ptr<int32_t>(),
        qual_orderkey.data_ptr<int64_t>(),
        n_filt,
        n_qual,
        out_counts.data_ptr<int32_t>(),
        num_priorities
    );
    
    return n_filt;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q4_launcher", &q4_launcher, "TPC-H Q4 order priority count (CUDA)");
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
    GPU-accelerated TPC-H Q4 core: filter orders by date, find qualifying lineitems,
    and count by priority using fused CUDA kernels.
    
    Runs on GPU: three fused kernels eliminate temporary tensor materialization
    and reduce memory bandwidth vs. eager PyTorch operations.
    """
    out_counts = torch.zeros({num_priorities}, dtype=torch.int32, device=o_orderkey.device())
    
    n_filt = _EXT.q4_launcher(
        o_orderkey,
        o_orderdate_days,
        o_orderpriority_codes,
        l_orderkey,
        l_commitdate_days,
        l_receiptdate_days,
        int(date_lo_days),
        int(date_hi_days),
        num_priorities,
        out_counts,
    )
    
    nz = out_counts > 0
    priority_ids = torch.arange(num_priorities, device=out_counts.device, dtype=torch.int64)
    
    return priority_ids[nz], out_counts[nz].to(torch.int64)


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
