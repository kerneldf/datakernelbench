import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <vector>
#include <iostream>

#define BLOCK_SIZE 512

// Kernel 1: Count valid rows per block
__global__ void count_valid_kernel(
    const int32_t* __restrict__ l_shipdate_days,
    const int32_t* __restrict__ o_orderdate_days,
    int32_t shipdate_lo,
    int32_t orderdate_hi,
    int32_t* __restrict__ block_counts,
    int64_t n_elements
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t valid = 0;
    if (idx < n_elements) {
        if (l_shipdate_days[idx] > shipdate_lo && o_orderdate_days[idx] < orderdate_hi) {
            valid = 1;
        }
    }
    // Block reduction
    __shared__ int32_t shared_count[BLOCK_SIZE];
    shared_count[threadIdx.x] = valid;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_count[threadIdx.x] += shared_count[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        block_counts[blockIdx.x] = shared_count[0];
    }
}

// Kernel 2: Compact valid rows
__global__ void compact_kernel(
    const int64_t* __restrict__ l_orderkey,
    const double* __restrict__ l_extendedprice,
    const double* __restrict__ l_discount,
    const int32_t* __restrict__ l_shipdate_days,
    const int32_t* __restrict__ o_orderdate_days,
    const int32_t* __restrict__ o_shippriority,
    int32_t shipdate_lo,
    int32_t orderdate_hi,
    const int32_t* __restrict__ block_offsets,
    int64_t* __restrict__ out_l_orderkey,
    double* __restrict__ out_revenue,
    int32_t* __restrict__ out_o_orderdate,
    int32_t* __restrict__ out_o_shippriority,
    int64_t n_elements
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elements) return;

    bool valid = (l_shipdate_days[idx] > shipdate_lo) && (o_orderdate_days[idx] < orderdate_hi);
    
    // Calculate rank within block
    __shared__ int32_t shared_valid[BLOCK_SIZE];
    __shared__ int32_t shared_scan[BLOCK_SIZE];
    
    shared_valid[threadIdx.x] = valid ? 1 : 0;
    __syncthreads();
    
    // Scan within block to find local index
    shared_scan[threadIdx.x] = shared_valid[threadIdx.x];
    __syncthreads();
    for (int s = 1; s < blockDim.x; s <<= 1) {
        int32_t t = threadIdx.x;
        if (t >= s) {
            shared_scan[t] += shared_scan[t - s];
        }
        __syncthreads();
    }
    
    if (valid) {
        int32_t local_idx = shared_scan[threadIdx.x] - 1; // 0-based index within block
        int64_t global_idx = (int64_t)block_offsets[blockIdx.x] + local_idx;
        
        out_l_orderkey[global_idx] = l_orderkey[idx];
        out_revenue[global_idx] = l_extendedprice[idx] * (1.0 - l_discount[idx]);
        out_o_orderdate[global_idx] = o_orderdate_days[idx];
        out_o_shippriority[global_idx] = o_shippriority[idx];
    }
}

std::vector<torch::Tensor> q3_launcher(
    torch::Tensor l_orderkey,
    torch::Tensor l_extendedprice,
    torch::Tensor l_discount,
    torch::Tensor l_shipdate_days,
    torch::Tensor o_orderdate_days,
    torch::Tensor o_shippriority,
    int32_t shipdate_lo,
    int32_t orderdate_hi
) {
    TORCH_CHECK(l_orderkey.is_cuda(), "l_orderkey must be CUDA");
    TORCH_CHECK(l_extendedprice.scalar_type() == torch::kFloat64, "l_extendedprice must be Float64");
    
    int64_t n = l_orderkey.numel();
    int num_blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    // Allocate output buffers (worst case size = n)
    auto options = l_orderkey.options();
    auto out_lk = torch::empty({n}, l_orderkey.options());
    auto out_rev = torch::empty({n}, l_extendedprice.options());
    auto out_od = torch::empty({n}, o_orderdate_days.options());
    auto out_sp = torch::empty({n}, o_shippriority.options());
    
    // Block counts
    auto block_counts = torch::empty({num_blocks}, torch::dtype(torch::kInt32).device(torch::kCUDA));
    auto block_offsets = torch::empty({num_blocks}, torch::dtype(torch::kInt32).device(torch::kCUDA));
    
    // Pass 1: Count
    count_valid_kernel<<<num_blocks, BLOCK_SIZE>>>(
        l_shipdate_days.data_ptr<int32_t>(),
        o_orderdate_days.data_ptr<int32_t>(),
        shipdate_lo, orderdate_hi,
        block_counts.data_ptr<int32_t>(),
        n
    );
    cudaDeviceSynchronize();
    
    // Host-side prefix sum for block offsets
    auto counts_cpu = block_counts.cpu();
    int32_t* counts_ptr = counts_cpu.data_ptr<int32_t>();
    int32_t* offsets_ptr = block_offsets.cpu().data_ptr<int32_t>();
    
    int32_t current_offset = 0;
    int32_t total_valid = 0;
    for (int i = 0; i < num_blocks; ++i) {
        offsets_ptr[i] = current_offset;
        current_offset += counts_ptr[i];
    }
    total_valid = current_offset;
    
    block_offsets = block_offsets.cuda();
    
    // Pass 2: Compact
    compact_kernel<<<num_blocks, BLOCK_SIZE>>>(
        l_orderkey.data_ptr<int64_t>(),
        l_extendedprice.data_ptr<double>(),
        l_discount.data_ptr<double>(),
        l_shipdate_days.data_ptr<int32_t>(),
        o_orderdate_days.data_ptr<int32_t>(),
        o_shippriority.data_ptr<int32_t>(),
        shipdate_lo, orderdate_hi,
        block_offsets.data_ptr<int32_t>(),
        out_lk.data_ptr<int64_t>(),
        out_rev.data_ptr<double>(),
        out_od.data_ptr<int32_t>(),
        out_sp.data_ptr<int32_t>(),
        n
    );
    cudaDeviceSynchronize();
    
    // Slice outputs to actual size
    if (total_valid > 0) {
        out_lk = out_lk.slice(0, 0, total_valid).contiguous();
        out_rev = out_rev.slice(0, 0, total_valid).contiguous();
        out_od = out_od.slice(0, 0, total_valid).contiguous();
        out_sp = out_sp.slice(0, 0, total_valid).contiguous();
    } else {
        out_lk = out_lk.slice(0, 0, 0);
        out_rev = out_rev.slice(0, 0, 0);
        out_od = out_od.slice(0, 0, 0);
        out_sp = out_sp.slice(0, 0, 0);
    }
    
    return {out_lk, out_rev, out_od, out_sp};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q3_launcher", &q3_launcher, "TPC-H Q3 Filter + Project + Compact");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q3_cuda_")
    cu_path = os.path.join(tmpdir, "_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q3_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()

def _query_core(
    l_orderkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    o_orderdate_days: torch.Tensor,
    o_shippriority: torch.Tensor,
    shipdate_lo_days: int,
    orderdate_hi_days: int,
    top_n: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Executes the hot path (filter, project, compact) using CUDA.
    Aggregation and sorting are performed in cuDF/PyTorch on compacted data.
    """
    # Ensure contiguous and CUDA
    tensors = [
        l_orderkey.contiguous().cuda(),
        l_extendedprice.contiguous().cuda(),
        l_discount.contiguous().cuda(),
        l_shipdate_days.contiguous().cuda(),
        o_orderdate_days.contiguous().cuda(),
        o_shippriority.contiguous().cuda(),
    ]
    
    # CUDA Kernel: Filter + Project + Compact
    out_lk, out_rev, out_od, out_sp = _EXT.q3_launcher(
        tensors[0], tensors[1], tensors[2], tensors[3], tensors[4], tensors[5],
        shipdate_lo_days, orderdate_hi_days
    )
    
    # If no rows match, return empty tensors with correct dtypes
    if out_lk.numel() == 0:
        return (
            torch.empty(0, dtype=torch.int64, device='cuda'),
            torch.empty(0, dtype=torch.float64, device='cuda'),
            torch.empty(0, dtype=torch.int32, device='cuda'),
            torch.empty(0, dtype=torch.int32, device='cuda'),
        )

    # Aggregation: GroupBy (l_orderkey, o_orderdate, o_shippriority), Sum(revenue)
    # Using cuDF for efficient GroupBy on compacted data
    df_compacted = cudf.DataFrame({
        "l_orderkey": out_lk,
        "revenue": out_rev,
        "o_orderdate": out_od,
        "o_shippriority": out_sp,
    })
    
    # GroupBy
    grouped = df_compacted.groupby(["l_orderkey", "o_orderdate", "o_shippriority"], as_index=False).agg({"revenue": "sum"})
    
    # Sort: revenue DESC, o_orderdate ASC
    sorted_df = grouped.sort_values(by=["revenue", "o_orderdate"], ascending=[False, True])
    
    # Limit
    result_df = sorted_df.head(top_n)
    
    # Extract tensors for return (matching reference signature)
    lk_res = torch.as_tensor(result_df["l_orderkey"].to_cupy(), dtype=torch.int64)
    rev_res = torch.as_tensor(result_df["revenue"].to_cupy(), dtype=torch.float64)
    od_res = torch.as_tensor(result_df["o_orderdate"].to_cupy(), dtype=torch.int32)
    sp_res = torch.as_tensor(result_df["o_shippriority"].to_cupy(), dtype=torch.int32)
    
    return lk_res, rev_res, od_res, sp_res


def run_query(
    tables: dict[str, cudf.DataFrame],
    mktsegment: str = "BUILDING",
    orderdate_hi: str = "1995-03-15",
    shipdate_lo: str = "1995-03-15",
    top_n: int = 10,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT l_orderkey,
               sum(l_extendedprice * (1 - l_discount)) AS revenue,
               o_orderdate,
               o_shippriority
        FROM customer, orders, lineitem
        WHERE c_mktsegment = 'BUILDING'
          AND c_custkey = o_custkey
          AND l_orderkey = o_orderkey
          AND o_orderdate < CAST('1995-03-15' AS date)
          AND l_shipdate > CAST('1995-03-15' AS date)
        GROUP BY l_orderkey, o_orderdate, o_shippriority
        ORDER BY revenue DESC, o_orderdate
        LIMIT 10;
    Description: TPC-H Q3 - Shipping Priority. 
                 Optimized with fused CUDA kernel for filter/project/compaction.
                 Joins in cuDF, Aggregation in cuDF (on compacted data).
    Params:
        mktsegment (str): customer market segment filter.
        orderdate_hi (str): exclusive upper bound on o_orderdate.
        shipdate_lo (str): exclusive lower bound on l_shipdate.
        top_n (int): LIMIT value.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    # Literal normalization: string dates -> epoch-day ints
    orderdate_hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)

    # Filter customers by mktsegment
    cust_f = df_customer[df_customer["c_mktsegment"] == mktsegment][["c_custkey"]]

    # Join customer -> orders
    co = cust_f.merge(df_orders, left_on="c_custkey", right_on="o_custkey")

    # Join (customer, orders) -> lineitem
    col = co.merge(df_lineitem, left_on="o_orderkey", right_on="l_orderkey")

    # Convert date columns to int32 day-counts
    o_orderdate_days = (
        (col["o_orderdate"].astype("int64") // 86400).astype("int32")
    )
    l_shipdate_days = (
        (col["l_shipdate"].astype("int64") // 86400).astype("int32")
    )

    lk_t, rev_t, od_t, sp_t = _query_core(
        torch.as_tensor(col["l_orderkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(col["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(col["l_discount"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(l_shipdate_days.to_cupy(), dtype=torch.int32),
        torch.as_tensor(o_orderdate_days.to_cupy(), dtype=torch.int32),
        torch.as_tensor(col["o_shippriority"].to_cupy(), dtype=torch.int32),
        shipdate_lo_days,
        orderdate_hi_days,
        int(top_n),
    )

    # Convert orderdate back to datetime64[s] for output
    # Handle empty result case
    if od_t.numel() > 0:
        od_series = cudf.Series(od_t.to(torch.int64) * 86400).astype("datetime64[s]")
    else:
        od_series = cudf.Series([], dtype="datetime64[s]")

    return cudf.DataFrame({
        "l_orderkey": lk_t,
        "revenue": rev_t,
        "o_orderdate": od_series,
        "o_shippriority": sp_t,
    })
