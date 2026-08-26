import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <stdint.h>
#include <c10/cuda/CUDAFunctions.h>

#define BLOCK_SIZE 1024

__global__ void mark_late_shipments(
    const int64_t* __restrict__ l_orderkey,
    const int32_t* __restrict__ l_commitdate,
    const int32_t* __restrict__ l_receiptdate,
    int64_t n_lineitem,
    uint8_t* __restrict__ has_late,
    int64_t max_order_key
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_lineitem) {
        int32_t commit = l_commitdate[idx];
        int32_t receipt = l_receiptdate[idx];
        if (commit < receipt) {
            int64_t ok = l_orderkey[idx];
            if (ok >= 0 && ok <= max_order_key) {
                has_late[ok] = 1; // set flag
            }
        }
    }
}

__global__ void count_orders_by_priority(
    const int64_t* __restrict__ o_orderkey,
    const int32_t* __restrict__ o_priority,
    const int32_t* __restrict__ o_orderdate,
    int64_t n_orders,
    int64_t date_lo,
    int64_t date_hi,
    const uint8_t* __restrict__ has_late,
    int64_t* __restrict__ counts,
    int32_t num_priorities
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_orders) {
        int32_t od = o_orderdate[idx];
        if (od >= (int32_t)date_lo && od < (int32_t)date_hi) {
            int64_t ok = o_orderkey[idx];
            if (ok >= 0 && ok <= max_order_key && has_late[ok]) {
                int32_t pc = o_priority[idx];
                if (pc >= 0 && pc < num_priorities) {
                    atomicAdd(&counts[pc], (int64_t)1);
                }
            }
        }
    }
}

torch::Tensor run_q4(
    torch::Tensor o_orderkey,
    torch::Tensor o_orderdate,
    torch::Tensor o_priority,
    torch::Tensor l_orderkey,
    torch::Tensor l_commitdate,
    torch::Tensor l_receiptdate,
    int64_t date_lo,
    int64_t date_hi,
    int64_t max_order_key,
    int32_t num_priorities
) {
    // Input validation
    TORCH_CHECK(o_orderkey.is_cuda(), "o_orderkey must be a CUDA tensor");
    TORCH_CHECK(o_orderkey.scalar_type() == torch::kInt64, "o_orderkey must be int64");
    TORCH_CHECK(o_orderdate.scalar_type() == torch::kInt32, "o_orderdate must be int32");
    TORCH_CHECK(o_priority.scalar_type() == torch::kInt32, "o_priority must be int32");
    TORCH_CHECK(l_orderkey.is_cuda(), "l_orderkey must be a CUDA tensor");
    TORCH_CHECK(l_orderkey.scalar_type() == torch::kInt64, "l_orderkey must be int64");
    TORCH_CHECK(l_commitdate.scalar_type() == torch::kInt32, "l_commitdate must be int32");
    TORCH_CHECK(l_receiptdate.scalar_type() == torch::kInt32, "l_receiptdate must be int32");

    // Ensure contiguous
    o_orderkey = o_orderkey.contiguous();
    o_orderdate = o_orderdate.contiguous();
    o_priority = o_priority.contiguous();
    l_orderkey = l_orderkey.contiguous();
    l_commitdate = l_commitdate.contiguous();
    l_receiptdate = l_receiptdate.contiguous();

    int64_t n_orders = o_orderkey.size(0);
    int64_t n_lineitem = l_orderkey.size(0);

    // Allocate per-order flag array on the same device as inputs
    auto has_late = torch::zeros({max_order_key + 1}, o_orderkey.options().dtype(torch::kUInt8)).to(o_orderkey.device());

    // Output counts per priority
    auto counts = torch::zeros({num_priorities}, o_orderkey.options().dtype(torch::kInt64)).to(o_orderkey.device());

    // ---- Kernel 1: mark orders with late lineitems ----
    int blocks_lineitem = (n_lineitem + BLOCK_SIZE - 1) / BLOCK_SIZE;
    mark_late_shipments<<<blocks_lineitem, BLOCK_SIZE>>>(
        l_orderkey.data_ptr<int64_t>(),
        l_commitdate.data_ptr<int32_t>(),
        l_receiptdate.data_ptr<int32_t>(),
        n_lineitem,
        has_late.data_ptr<uint8_t>(),
        max_order_key
    );

    // ---- Kernel 2: filter orders and aggregate by priority ----
    int blocks_orders = (n_orders + BLOCK_SIZE - 1) / BLOCK_SIZE;
    count_orders_by_priority<<<blocks_orders, BLOCK_SIZE>>>(
        o_orderkey.data_ptr<int64_t>(),
        o_priority.data_ptr<int32_t>(),
        o_orderdate.data_ptr<int32_t>(),
        n_orders,
        date_lo,
        date_hi,
        has_late.data_ptr<uint8_t>(),
        counts.data_ptr<int64_t>(),
        num_priorities
    );

    cudaDeviceSynchronize();
    return counts;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run_q4", &run_q4, "TPC-H Q4: count orders per priority with late lineitems (CUDA)");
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

def run_query(
    tables: dict[str, cudf.DataFrame],
    date_lo: str = "1993-07-01",
    date_hi: str = "1993-10-01",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT o_orderpriority, count(*) AS order_count
        FROM orders
        WHERE o_orderdate >= CAST('1993-07-01' AS date)
          AND o_orderdate < CAST('1993-10-01' AS date)
          AND EXISTS (SELECT * FROM lineitem
                      WHERE l_orderkey = o_orderkey
                        AND l_commitdate < l_receiptdate)
        GROUP BY o_orderpriority
        ORDER BY o_orderpriority;
    Description:
        TPC-H Q4: Counts orders per priority within a date range where at least one
        lineitem shipped late (commit date earlier than receipt date). Uses a fused
        two‑pass CUDA kernel: first marks each order that has a late lineitem,
        then filters orders by date range and aggregates by priority using atomic
        adds. The hot path stays entirely on the GPU, avoiding cuDF round‑trips.
    Params:
        tables: Dictionary mapping table names to cuDF DataFrames.
        date_lo: Inclusive lower bound for o_orderdate (default '1993-07-01').
        date_hi: Exclusive upper bound for o_orderdate (default '1993-10-01').
    """
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    # Convert date bounds to int32 epoch days
    date_lo_days = int(pd.to_datetime(date_lo).timestamp() // 86400)
    date_hi_days = int(pd.to_datetime(date_hi).timestamp() // 86400)

    # Extract priority categories and encode as integer codes
    priority_cat = df_orders["o_orderpriority"].astype("category")
    priority_codes = priority_cat.cat.codes
    priority_categories = priority_cat.cat.categories.to_pandas().tolist()
    num_priorities = len(priority_categories)

    # Determine the maximum order key to size the flag array
    max_order_key = max(df_orders["o_orderkey"].max(), df_lineitem["l_orderkey"].max())
    max_order_key = int(max_order_key)

    # Prepare order columns as CUDA tensors
    o_orderkey_t = torch.as_tensor(df_orders["o_orderkey"].to_cupy(), dtype=torch.int64).cuda()
    o_orderdate_t = torch.as_tensor(
        ((df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")).to_cupy(),
        dtype=torch.int32
    ).cuda()
    o_priority_t = torch.as_tensor(priority_codes.to_cupy(), dtype=torch.int32).cuda()

    # Ensure contiguous layout
    o_orderkey_t = o_orderkey_t.contiguous()
    o_orderdate_t = o_orderdate_t.contiguous()
    o_priority_t = o_priority_t.contiguous()

    # Prepare lineitem columns as CUDA tensors
    l_orderkey_t = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64).cuda()
    l_commitdate_t = torch.as_tensor(
        ((df_lineitem["l_commitdate"].astype("int64") // 86400).astype("int32")).to_cupy(),
        dtype=torch.int32
    ).cuda()
    l_receiptdate_t = torch.as_tensor(
        ((df_lineitem["l_receiptdate"].astype("int64") // 86400).astype("int32")).to_cupy(),
        dtype=torch.int32
    ).cuda()

    l_orderkey_t = l_orderkey_t.contiguous()
    l_commitdate_t = l_commitdate_t.contiguous()
    l_receiptdate_t = l_receiptdate_t.contiguous()

    # Invoke fused CUDA kernels
    counts_tensor = _EXT.run_q4(
        o_orderkey_t,
        o_orderdate_t,
        o_priority_t,
        l_orderkey_t,
        l_commitdate_t,
        l_receiptdate_t,
        date_lo_days,
        date_hi_days,
        max_order_key,
        num_priorities,
    )

    # Retrieve counts on host and build result rows
    counts = counts_tensor.cpu().tolist()
    result_rows = [(priority_categories[i], cnt) for i, cnt in enumerate(counts) if cnt > 0]

    # Build result DataFrame
    result = cudf.DataFrame({
        "o_orderpriority": cudf.Series([r[0] for r in result_rows], dtype="object"),
        "order_count": cudf.Series([r[1] for r in result_rows], dtype="int64"),
    })
    result = result.sort_values("o_orderpriority").reset_index(drop=True)
    return result
