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

#define BLOCK_SIZE 1024
#define WARPS_PER_BLOCK 32
#define WARP_SIZE 32

// First kernel: filter, project (revenue = price * (1-discount)), and scatter-add grouped revenue
// We compute group keys via a hash of (l_orderkey, o_orderdate, o_shippriority)
// Then use atomicAdd per group.
// Since groups can be many, we compute per-block partial results and write to a global buffer.

// Simple hash combine function
__device__ __forceinline__ uint64_t hash_combine(uint64_t h1, uint64_t h2) {
    return h1 ^ (h2 + 0x9e3779b9 + (h1 << 6) + (h1 >> 2));
}

__global__ void filter_group_agg_kernel(
    const int64_t* __restrict__ l_orderkey_ptr,
    const double* __restrict__ l_extendedprice_ptr,
    const double* __restrict__ l_discount_ptr,
    const int32_t* __restrict__ l_shipdate_days_ptr,
    const int32_t* __restrict__ o_orderdate_days_ptr,
    const int32_t* __restrict__ o_shippriority_ptr,
    int32_t shipdate_lo_days,
    int32_t orderdate_hi_days,
    double* __restrict__ revenue_out,
    int64_t* __restrict__ unique_keys_out,  // flattened: [N_groups * 3], each group = (l_orderkey, o_orderdate, o_shippriority)
    int32_t* __restrict__ group_count_out,  // number of groups found
    int64_t n_elements,
    int64_t max_groups
) {
    __shared__ int64_t shared_keys[BLOCK_SIZE * 3];
    __shared__ double shared_rev[BLOCK_SIZE];
    __shared__ int shared_count;
    
    int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (threadIdx.x == 0) {
        shared_count = 0;
    }
    __syncthreads();
    
    double my_rev = 0.0;
    int64_t my_lk = 0;
    int32_t my_od = 0;
    int32_t my_sp = 0;
    bool keep = false;
    
    if (tid < n_elements) {
        int32_t sd = l_shipdate_days_ptr[tid];
        int32_t od = o_orderdate_days_ptr[tid];
        keep = (sd > shipdate_lo_days) && (od < orderdate_hi_days);
        if (keep) {
            my_lk = l_orderkey_ptr[tid];
            my_od = od;
            my_sp = o_shippriority_ptr[tid];
            my_rev = l_extendedprice_ptr[tid] * (1.0 - l_discount_ptr[tid]);
        }
    }
    
    // Each thread that passes filter writes to shared memory and then to global with atomic
    if (keep) {
        int pos = atomicAdd(&shared_count, 1);
        if (pos < BLOCK_SIZE) {
            shared_keys[pos] = my_lk;
            shared_keys[pos + BLOCK_SIZE] = (int64_t)my_od;
            shared_keys[pos + BLOCK_SIZE * 2] = (int64_t)my_sp;
            shared_rev[pos] = my_rev;
        }
    }
    __syncthreads();
    
    int block_elems = shared_count;
    // Flush to global
    for (int i = threadIdx.x; i < block_elems; i += BLOCK_SIZE) {
        uint64_t hash = hash_combine(
            hash_combine((uint64_t)shared_keys[i], (uint64_t)shared_keys[i + BLOCK_SIZE]),
            (uint64_t)shared_keys[i + BLOCK_SIZE * 2]
        );
        int64_t group_idx = hash % max_groups;
        
        // Linear probing to find or insert
        while (true) {
            int64_t existing_lk = atomicCAS(&unique_keys_out[group_idx], -1LL, shared_keys[i]);
            if (existing_lk == -1LL || existing_lk == shared_keys[i]) {
                // Check od and sp match
                if (existing_lk == -1LL) {
                    atomicExch(&unique_keys_out[group_idx + max_groups], shared_keys[i + BLOCK_SIZE]);
                    atomicExch(&unique_keys_out[group_idx + max_groups * 2], shared_keys[i + BLOCK_SIZE * 2]);
                    atomicAdd(group_count_out, 1);
                }
                atomicAdd(&revenue_out[group_idx], shared_rev[i]);
                break;
            }
            group_idx = (group_idx + 1) % max_groups;
        }
    }
}

// Second kernel: gather valid groups (non-empty), sort, and return top N
__global__ void gather_top_n_kernel(
    double* __restrict__ revenue_in,
    int64_t* __restrict__ unique_keys_in,
    int64_t* __restrict__ l_orderkey_out,
    double* __restrict__ revenue_out,
    int32_t* __restrict__ o_orderdate_out,
    int32_t* __restrict__ o_shippriority_out,
    int64_t max_groups,
    int64_t total_groups
) {
    // Only use one block for simplicity (small N)
    __shared__ int64_t s_idx[1024];
    __shared__ double s_rev[1024];
    __shared__ int64_t s_lk[1024];
    __shared__ int32_t s_od[1024];
    __shared__ int32_t s_sp[1024];
    __shared__ int s_count;
    
    int tid = threadIdx.x;
    
    if (tid == 0) {
        s_count = 0;
    }
    __syncthreads();
    
    // Scan through hash table
    for (int64_t i = tid; i < max_groups; i += blockDim.x) {
        int64_t lk = unique_keys_in[i];
        if (lk != -1LL) {
            int pos = atomicAdd(&s_count, 1);
            if (pos < 1024) {
                s_lk[pos] = lk;
                s_od[pos] = (int32_t)unique_keys_in[i + max_groups];
                s_sp[pos] = (int32_t)unique_keys_in[i + max_groups * 2];
                s_rev[pos] = revenue_in[i];
                s_idx[pos] = pos;
            }
        }
    }
    __syncthreads();
    
    int cnt = min(1024, s_count);
    // Simple bubble sort (cnt <= 1024, one thread per element)
    for (int i = 0; i < cnt - 1; i++) {
        for (int j = i + 1; j < cnt; j++) {
            if (s_rev[i] < s_rev[j] || (s_rev[i] == s_rev[j] && s_od[i] > s_od[j])) {
                // swap
                double tmp_rev = s_rev[i]; s_rev[i] = s_rev[j]; s_rev[j] = tmp_rev;
                int64_t tmp_lk = s_lk[i]; s_lk[i] = s_lk[j]; s_lk[j] = tmp_lk;
                int32_t tmp_od = s_od[i]; s_od[i] = s_od[j]; s_od[j] = tmp_od;
                int32_t tmp_sp = s_sp[i]; s_sp[i] = s_sp[j]; s_sp[j] = tmp_sp;
            }
        }
    }
    __syncthreads();
    
    // Write output
    if (tid < cnt) {
        l_orderkey_out[tid] = s_lk[tid];
        revenue_out[tid] = s_rev[tid];
        o_orderdate_out[tid] = s_od[tid];
        o_shippriority_out[tid] = s_sp[tid];
    }
}

std::vector<torch::Tensor> query3_launcher(
    torch::Tensor l_orderkey,
    torch::Tensor l_extendedprice,
    torch::Tensor l_discount,
    torch::Tensor l_shipdate_days,
    torch::Tensor o_orderdate_days,
    torch::Tensor o_shippriority,
    int32_t shipdate_lo_days,
    int32_t orderdate_hi_days,
    int64_t top_n
) {
    TORCH_CHECK(l_orderkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(l_extendedprice.scalar_type() == torch::kFloat64);
    TORCH_CHECK(l_discount.scalar_type() == torch::kFloat64);
    TORCH_CHECK(l_shipdate_days.scalar_type() == torch::kInt32);
    TORCH_CHECK(o_orderdate_days.scalar_type() == torch::kInt32);
    TORCH_CHECK(o_shippriority.scalar_type() == torch::kInt32);
    
    auto opts_int64 = l_orderkey.options();
    auto opts_fp64 = l_extendedprice.options();
    auto opts_int32 = l_shipdate_days.options();
    
    int64_t n = l_orderkey.numel();
    int64_t max_groups = (int64_t)(n * 1.5);  // oversize hash table
    
    // Allocate hash table
    auto revenue_table = torch::zeros({max_groups}, opts_fp64);
    auto unique_keys = torch::full({max_groups * 3}, -1LL, opts_int64ability);
    auto group_count = torch::zeros({1}, opts_int32);
    
    // Filter + aggregate
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    filter_group_agg_kernel<<<blocks, BLOCK_SIZE>>>(
        l_orderkey.data_ptr<int64_t>(),
        l_extendedprice.data_ptr<double>(),
        l_discount.data_ptr<double>(),
        l_shipdate_days.data_ptr<int32_t>(),
        o_orderdate_days.data_ptr<int32_t>(),
        o_shippriority.data_ptr<int32_t>(),
        shipdate_lo_days,
        orderdate_hi_days,
        revenue_table.data_ptr<double>(),
        unique_keys.data_ptr<int64_t>(),
        group_count.data_ptr<int32_t>(),
        n,
        max_groups
    );
    
    int64_t total_groups = group_count.item<int32_t>();
    int64_t k = min(top_n, total_groups);
    
    // Output tensors
    auto out_lk = torch::empty({k}, opts_int64);
    auto out_rev = torch::empty({k}, opts_fp64);
    auto out_od = torch::empty({k}, opts_int32);
    auto out_sp = torch::empty({k}, opts_int32);
    
    if (k > 0) {
        gather_top_n_kernel<<<1, 1024>>>(
            revenue_table.data_ptr<double>(),
            unique_keys.data_ptr<int64_t>(),
            out_lk.data_ptr<int64_t>(),
            out_rev.data_ptr<double>(),
            out_od.data_ptr<int32_t>(),
            out_sp.data_ptr<int32_t>(),
            max_groups,
            total_groups
        );
    }
    
    return {out_lk, out_rev, out_od, out_sp};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("query3_launcher", &query3_launcher, "TPC-H Q3 Shipping Priority (CUDA)");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q3_cuda_")
    cu_path = os.path.join(tmpdir, "_q3_kernels.cu")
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

def _launch_query3(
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
    """Launches CUDA kernel for Q3 filter+group+sort. Returns sorted top-N tuples."""
    result = _EXT.query3_launcher(
        l_orderkey, l_extendedprice, l_discount, l_shipdate_days,
        o_orderdate_days, o_shippriority,
        shipdate_lo_days, orderdate_hi_days, top_n
    )
    return tuple(result)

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
    Replaces the reference eager implementation with a fused CUDA kernel.
    All tensors are on GPU and must be 1D.
    """
    return _launch_query3(
        l_orderkey, l_extendedprice, l_discount, l_shipdate_days,
        o_orderdate_days, o_shippriority,
        shipdate_lo_days, orderdate_hi_days, top_n,
    )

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
    Description: TPC-H Q3 - Shipping Priority. Joins customer, orders, lineitem;
                 filters by market segment and date predicates; aggregates revenue
                 per (orderkey, orderdate, shippriority); returns top-N by revenue.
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
    od_series = cudf.Series(od_t.to(torch.int64) * 86400).astype("datetime64[s]")

    return cudf.DataFrame({
        "l_orderkey": lk_t,
        "revenue": rev_t,
        "o_orderdate": od_series,
        "o_shippriority": sp_t,
    })
