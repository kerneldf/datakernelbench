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
#include <stdint.h>

#define BLOCK_SIZE 1024

__global__ void tpc_q3_filter_kernel(
    const int64_t* __restrict__ lk_ptr,
    const double* __restrict__ price_ptr,
    const double* __restrict__ disc_ptr,
    const int32_t* __restrict__ shipdate_ptr,
    const int32_t* __restrict__ orderdate_ptr,
    const int32_t* __restrict__ shippriority_ptr,
    int32_t shipdate_lo,
    int32_t orderdate_hi,
    int64_t n,
    int64_t* __restrict__ out_lk_ptr,
    int32_t* __restrict__ out_od_ptr,
    int32_t* __restrict__ out_sp_ptr,
    double* __restrict__ out_rev_ptr,
    int32_t* __restrict__ out_count_ptr
) {
    extern __shared__ int32_t shared_prefix[];
    int* valid_count = shared_prefix;
    double* block_rev = (double*)(valid_count + BLOCK_SIZE);
    int64_t* block_lk = (int64_t*)(block_rev + BLOCK_SIZE);
    int32_t* block_od = (int32_t*)(block_lk + BLOCK_SIZE);
    int32_t* block_sp = (int32_t*)(block_od + BLOCK_SIZEapse);
    int* local_valid = (int*)(block_sp + BLOCK_SIZE);

    int tid = threadIdx.x;
    int64_t idx = blockIdx.x * blockDim.x + tid;

    double my_rev = 0.0;
    int64_t my_lk = 0;
    int32_t my_od = 0;
    int32_t my_sp = 0;
    int my_count = 0;

    if (idx < n) {
        int32_t sd = shipdate_ptr[idx];
        int32_t od = orderdate_ptr[idx];
        bool keep = (sd > shipdate_lo) && (od < orderdate_hi);
        if (keep) {
            my_rev = price_ptr[idx] * (1.0 - disc_ptr[idx]);
            my_lk = lk_ptr[idx];
            my_od = od;
            my_sp = shippriority_ptr[idx];
            my_count = 1;
        }
    }

    local_valid[tid] = my_count;
    block_rev[tid] = my_rev;
    block_lk[tid] = my_lk;
    block_od[tid] = my_od;
    block_sp[tid] = my_sp;
    __syncthreads();

    // Prefix sum
    valid_count[tid] = my_count;
    __syncthreads();

    for (int s = 1; s < BLOCK_SIZE; s <<= 1) {
        int val = 0;
        if (tid >= s) {
            val = = valid_count[tid - s];
        }
        __syncthreads();
        if (tid >= s) {
            valid_count[tid] += val;
        }
        __syncthreads();
    }

    int block_total = valid_count[BLOCK_SIZE - 1];
    if (block_total == 0) return;

    // Exclusive prefix sum for scatter offsets
    int exclusive_sum = 0;
    if (tid > 0) exclusive_sum = valid_count[tid - 1];

    int output_offset = atomicAdd(out_count_ptr, block_total);

    if (my_count > 0) {
        int pos = output_offset + exclusive_sum;
        out_lk_ptr[pos] = my_lk;
        out_od_ptr[pos] = my_od;
        out_sp_ptr[pos] = my_sp;
        out_rev_ptr[pos] = my_rev;
    }
}

std::vector<torch::Tensor> q3_launcher(
    torch::Tensor lk,
    torch::Tensor price,
    torch::Tensor disc,
    torch::Tensor shipdate_days,
    torch::Tensor orderdate_days,
    torch::Tensor shippriority,
    int32_t shipdate_lo,
    int32_t orderdate_hi,
    int32_t top_n
) {
    TORCH_CHECK(lk.scalar_type() == torch::kInt64);
    TORCH_CHECK(price.scalar_type() == torch::kFloat64);
    TORCH_CHECK(disc.scalar_type() == torch::kFloat64);
    TORCH_CHECK(shipdate_days.scalar_type() == torch::kInt32);
    TORCH_CHECK(orderdate_days.scalar_type() == torch::kInt32);
    TORCH_CHECK(shippriority.scalar_type() == torch::kInt32);

    lk = lk.contiguous().cuda();
    price = price.contiguous().cuda();
    disc = disc.contiguous().cuda();
    shipdate_days = shipdate_days.contiguous().cuda();
    orderdate_days = orderdate_days.contiguous().cuda();
    shippriority = shippriority.contiguous().cuda();

    int64_t n = lk.numel();
    if (n == 0) {
        auto empty_lk = torch::empty({0}, torch::dtype(torch::kInt64).device(torch::kCUDA));
        auto empty_rev = torch::empty({0}, torch::dtype(torch::kFloat64).device(torch::kCUDA));
        auto empty_od = torch::empty({0}, torch::dtype(torch::kInt32).device(torch::kCUDA));
        auto empty_sp = torch::empty({0}, torch::dtype(torch::kInt32).device(torch::kCUDA));
        return {empty_lk, empty_rev, empty_od, empty_sp};
    }

    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    auto count_out = torch::zeros({1}, torch::dtype(torch::kInt32).device(torch::kCUDA));

    // Allocate maximum possible output
    auto out_lk = torch::empty({n}, torch::dtype(torch::kInt64).device(torch::kCUDA));
    auto out_rev = torch::empty({n}, torch::dtype(torch::kFloat64).device(torch::kCUDA));
    auto out_od = torch::empty({n}, torch::dtype(torch::kInt32).device(torch::kCUDA));
    auto out_sp = torch::empty({n}, torch::dtype(torch::kInt32).device(torch::kCUDA));

    size_t shared_mem = sizeof(int32_t) * BLOCK_SIZE * 2 + sizeof(double) * BLOCK_SIZE + sizeof(int64_t) * BLOCK_SIZE + sizeof(int32_t) * BLOCK_SIZE * 2;

    tpc_q3_filter_kernel<<<blocks, BLOCK_SIZE, shared_mem>>>(
        lk.data_ptr<int64_t>(),
        price.data_ptr<double>(),
        disc.data_ptr<double>(),
        shipdate_days.data_ptr<int32_t>(),
        orderdate_days.data_ptr<int32_t>(),
        shippriority.data_ptr<int32_t>(),
        shipdate_lo, orderdate_hi, n,
        out_lk.data_ptr<int64_t>(),
        out_od.data_ptr<int32_t>(),
        out_sp.data_ptr<int32_t>(),
        out_rev.data_ptr<double>(),
        count_out.data_ptr<int32_t>()
    );

    int32_t h_count;
    cudaMemcpy(&h_count, count_out.data_ptr<int32_t>(), sizeof(int32_t), cudaMemcpyDeviceToHost);

    if (h_count == 0) {
        auto empty_lk = torch::empty({0}, torch::dtype(torch::kInt64).device(torch::kCUDA));
        auto empty_rev = torch::empty({0}, torch::dtype(torch::kFloat64).device(torch::kCUDA));
        auto empty_od = torch::empty({0}, torch::dtype(torch::kInt32).device(torch::kCUDA));
        auto empty_sp = torch::empty({0}, torch::dtype(torch::kInt32).device(torch::kCUDA));
        return {empty_lk, empty_rev, empty_od, empty_sp};
    }

    // Slice to actual count
    auto res_lk = out_lk.slice(0, 0, h_count);
    auto res_rev = out_rev.slice(0, 0, h_count);
    auto res_od = out_od.slice(0, 0, h_count);
    auto res_sp = out_sp.slice(0, 0, h_count);

    return {res_lk.clone(), res_rev.clone(), res_od.clone(), res_sp.clone()};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q3_launcher", &q3_launcher, "TPC-H Q3 filter+project (CUDA)");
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
    """Run on GPU: CUDA kernel filters and projects in one pass, then PyTorch does grouping and sorting."""
    
    # CUDA kernel: filter + project (price * (1 - discount)) + compact
    result_tensors = _EXT.q3_launcher(
        l_orderkey, l_extendedprice, l_discount, l_shipdate_days,
        o_orderdate_days, o_shippriority,
        shipdate_lo_days, orderdate_hi_days, int(top_n)
    )
    
    lk_t = result_tensors[0]
    rev_t = result_tensors[1]
    od_t = result_tensors[2]
    sp_t = result_tensors[3]
    
    n = lk_t.shape[0]
    if n == 0:
        return lk_t, rev_t, od_t, sp_t
    
    # Build group key tensor for unique grouping
    keys = torch.stack([lk_t.to(torch.int64), od_t.to(torch.int64), sp_t.to(torch.int64)], dim=1)
    unique_keys, inverse = torch.unique(keys, dim=0, return_inverse=True)
    
    revenue_sum = torch.zeros(unique_keys.shape[0], dtype=rev_t.dtype, device=rev_t.device)
    revenue_sum.scatter_add_(0, inverse, rev_t)
    
    u_lk = unique_keys[:, 0]
    u_od = unique_keys[:, 1].to(torch.int32)
    u_sp = unique_keys[:, 2].to(torch.int32)
    
    # Sort: revenue DESC, o_orderdate ASC
    k = min(int(top_n), unique_keys.shape[0])
    
    # Stable sort by secondary key first, then primary
    idx_sec = torch.argsort(u_od, stable=True)
    rev_s = revenue_sum[idx_sec]
    lk_s = u_lk[idx_sec]
    od_s = u_od[idx_sec]
    sp_s = u_sp[idx_sec]
    
    idx_pri = torch.argsort(rev_s, descending=True, stable=True)
    
    return (lk_s[idx_pri][:k], rev_s[idx_pri][:k], od_s[idx_pri][:k], sp_s[idx_pri][:k])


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
    Description: TPC-H Q3 - Shipping Priority. cuDF handles joins and string filter;
                 CUDA kernel fuses date filter + projection into one pass. 
                 PyTorch on GPU handles GROUP BY aggregation and final sorting.
    Params:
        mktsegment (str): customer market segment filter.
        orderdate_hi (str): exclusive upper bound on o_orderdate.
        shipdate_lo (str): exclusive lower bound on l_shipdate.
        top_n (int): LIMIT value.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    orderdate_hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)

    # Filter customers by mktsegment
    cust_f = df_customer[df_customer["c_mktsegment"] == mktsegment][["c_custkey"]]
    co = cust_f.merge(df_orders, left_on="c_custkey", right_on="o_custkey")
    col = co.merge(df_lineitem, left_on="o_orderkey", right_on="l_orderkey")

    o_orderdate_days = ((col["o_orderdate"].astype("int64") // 86400).astype("int32"))
    l_shipdate_days = ((col["l_shipdate"].astype("int64") // 86400).astype("int32"))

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

    od_series = cudf.Series(od_t.to(torch.int64) * 86400).astype("datetime64[s]")

    return cudf.DataFrame({
        "l_orderkey": lk_t,
        "revenue": rev_t,
        "o_orderdate": od_series,
        "o_shippriority": sp_t,
    })
