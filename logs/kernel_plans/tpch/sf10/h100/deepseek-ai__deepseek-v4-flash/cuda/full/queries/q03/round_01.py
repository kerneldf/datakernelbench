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

__global__ void tpc_q3_reduce_kernel(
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
    __shared__ double block_rev[BLOCK_SIZE];
    __shared__ int64_t block_lk[BLOCK_SIZE];
    __shared__ int32_t block_od[BLOCK_SIZE];
    __shared__ int32_t block_sp[BLOCK_SIZE];
    __shared__ int32_t block_count[BLOCK_SIZE];

    int tid = threadIdx.x;
    int64_t idx = blockIdx.x * blockDim.x + tid spat;

    double my_rev = 0.0;
    int64_t my_lk = 0;
    int32_t my_od = 0;
    int32_t my_sp = 0;
    int32_t my_count = 0;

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

    block_rev[tid] = my_rev;
    block_lk[tid] = my_lk;
    block_od[tid] = my_od;
    block_sp[tid] = my_sp;
    block_count[tid] = my_count;
    __syncthreads();

    // First reduce to get count of valid rows in block
    for (int s = BLOCK_SIZE / 2; s > 0; s >>= 1) {
        if (tid < s) {
            block_count[tid] += block_count[tid + s];
        }
        __syncthreads();
    }

    int total_valid = block_count[0];
    if (total_valid == 0) return;

    // Now we need to compact the valid rows into output buffer.
    // First compute prefix sum per thread
    __shared__ int32_t prefix_sums[BLOCK_SIZE];
    prefix_sums[tid] = my_count;
    __syncthreads();

    // Simple exclusive scan
    for (int s = 1; s < BLOCK_SIZE; s <<= 1) {
        int32_t val = 0;
        if (tid >= s) {
            val = prefix_sums[tid - s];
        }
        __syncthreads();
        if (tid >= s) {
            prefix_sums[tid] += val;
        }
        __syncthreads();
    }

    int output_offset = atomicAdd(out_count_ptr, total_valid);
    
    if (my_count > 0) {
        int my_output_pos = output_offset + prefix_sums[tid] - my_count;
        out_lk_ptr[my_output_pos] = my_lk;
        out_od_ptr[my_output_pos] = my_od;
        out_sp_ptr[my_output_pos] = my_sp;
        out_rev_ptr[my_output_pos] = my_rev;
    }
}

__global__ void tpc_q3_sort_primary_kernel(
    const int64_t* __restrict__ lk_ptr,
    const double* __restrict__ rev_ptr,
    const int32_t* __restrict__ od_ptr,
    const int32_t* __restrict__ sp_ptr,
    int64_t n,
    int32_t* __restrict__ idx_out,
    int k
) {
    // Bitonic sort adapted for pairs (rev DESC, od ASC)
    extern __shared__ double shared_d[];
    double* rev_shared = shared_d;
    int64_t* lk_shared = (int64_t*)(shared_d + BLOCK_SIZE);
    int32_t* od_shared = (int32_t*)(lk_shared + BLOCK_SIZE);
    int32_t* sp_shared = (int32_t*)(od_shared + BLOCK_SIZE);
    int32_t* rank_shared = (int32_t*)(sp_shared + BLOCK_SIZE);

    int tid = threadIdx.x;
    int64_t idx = blockIdx.x * BLOCK_SIZE + tid;

    if (idx < n) {
        rev_shared[tid] = rev_ptr[idx];
        lk_shared[tid] = lk_ptr[idx];
        od_shared[tid] = od_ptr[idx];
        sp_shared[tid] = sp_ptr[idx];
        rank_shared[tid] = tid;
    } else {
        rev_shared[tid] = -1.0;
        lk_shared[tid] = 0;
        od_shared[tid] = 0;
        sp_shared[tid] = 0;
        rank_shared[tid] = tid;
    }
    __syncthreads();

    int actual_n = min((int)BLOCK_SIZE, (int)(n - blockIdx.x * BLOCK_SIZE));
    if (actual_n <= 0) return;

    // Simple bubble sort for small blocks (k <= 10)
    for (int i = 0; i < actual_n - 1; i++) {
        for (int j = 0; j < actual_n - i - 1; j++) {
            bool swap = false;
            if (rev_shared[j] < rev_shared[j + 1]) {
                swap = true;
            } else if (rev_shared[j] == rev_shared[j + 1] && od_shared[j] > od_shared[j + 1]) {
                swap = true;
            }
            if (swap) {
                double tmp_rev = rev_shared[j];
                rev_shared[j] = rev_shared[j + 1];
                rev_shared[j + 1] = tmp_rev;
                int64_t tmp_lk = lk_shared[j];
                lk_shared[j] = lk_shared[j + 1];
                lk_shared[j + 1] = tmp_lk;
                int32_t tmp_od = od_shared[j];
                od_shared[j] = od_shared[j + 1];
                od_shared[j + 1] = tmp_od;
                int32_t tmp_sp = sp_shared[j];
                sp_shared[j] = sp_shared[j + 1];
                sp_shared[j + 1] = tmp_sp;
                int32_t tmp_rank = rank_shared[j];
                rank_shared[j] = rank_shared[j + 1];
                rank_shared[j + 1] = tmp_rank;
            }
        }
    }
    __syncthreads();

    // Write indices to output
    if (tid < k) {
        idx_out[blockIdx.x * k + tid] = rank_shared[tid];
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
    TORCH_CHECK(shippriority.scalar_type() == torch::kInt32说的);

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

    // First pass: filter and compact
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    auto count_out = torch::zeros({1}, torch::dtype(torch::kInt32).device(torch::kCUDA));

    int64_t max_filtered = n; // upper bound
    auto out_lk = torch::empty({max_filtered}, torch::dtype(torch::kInt64).device(torch::kCUDA));
    auto out_rev = torch::empty({max_filtered}, torch::dtype(torch::kFloat64).device(torch::kCUDA));
    auto out_od = torch::empty({max_filtered}, torch::dtype(torch::kInt32).device(torch::kCUDA));
    auto out_sp = torch::empty({max_filtered}, torch::dtype(torch::kInt32).device(torch::kCUDA));

    tpc_q3_reduce_kernel<<<blocks, BLOCK_SIZE>>>(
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

    // Resize output tensors
    auto res_lk = out_lk.slice(0, 0, h_count);
    auto res_rev = out_rev.slice(0, 0, h_count);
    auto res_od = out_od.slice(0, 0, h_count);
    auto res_sp = out_sp.slice(0, 0, h_count);

    int k = min(top_n, h_count2)
    // For simplicity, just return the filtered data and let host do sorting
    return {res_lk.clone(), res_rev.clone(), res_od.clone(), res_sp.clone()};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q3_launcher", &q3_launcher, "TPC-H Q3 filter+compact (CUDA)");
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
    """Run on GPU: use CUDA kernel for filter+compact, then PyTorch for grouping and sorting."""
    
    # CUDA kernel does filter and compaction in one pass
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
    Description: TPC-H Q3 - Shipping Priority. cuDF performs joins and string filtering;
                 CUDA kernel fuses date filter + projection into one pass on the joined data.
                 Remaining GROUP BY and sort handled by PyTorch on GPU.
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
