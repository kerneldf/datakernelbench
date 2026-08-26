import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <thrust/sort.h>
#include <thrust/reduce.h>
#include <thrust/execution_policy.h>
#include <thrust/device_ptr.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/constant_iterator.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 512

struct Record {
    int64_t lk;
    int32_t od;
    int32_t sp;
    double rev;
};

struct RecordKey {
    int64_t lk;
    int32_t od;
    int32_t sp;

    __host__ __device__ bool operator<(const RecordKey& other) const {
        if (lk != other.lk) return lk < other.lk;
        if (od != other.od) return od < other.od;
        return sp < other.sp;
    }
    __host__ __device__ bool operator==(const RecordKey& other) const {
        return lk == other.lk && od == other.od && sp == other.sp;
    }
};

__global__ void pack_kernel(
    const int64_t* __restrict__ lk_in,
    const double* __restrict__ price_in,
    const double* __restrict__ disc_in,
    const int32_t* __restrict__ ship_in,
    const int32_t* __restrict__ order_in,
    const int32_t* __restrict__ sp_in,
    int32_t ship_lo,
    int32_t order_hi,
    Record* __restrict__ out,
    unsigned long long* __restrict__ count_out,
    int64_t n
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int32_t sd = ship_in[idx];
    int32_t od = order_in[idx];

    if (sd > ship_lo && od < order_hi) {
        unsigned long long pos = atomicAdd(count_out, (unsigned long long)1);
        double r = price_in[idx] * (1.0 - disc_in[idx]);
        out[pos] = {lk_in[idx], od, sp_in[idx], r};
    }
}

__global__ void pack_unique_kernel(
    const int64_t* lk,
    const int32_t* od,
    const int32_t* sp,
    const double* rev,
    Record* out,
    int64_t n
) {
    int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = {lk[i], od[i], sp[i], rev[i]};
    }
}

struct KeyExtractor {
    __host__ __device__ RecordKey operator()(const Record& r) const {
        return {r.lk, r.od, r.sp};
    }
};

struct RevExtractor {
    __host__ __device__ double operator()(const Record& r) const {
        return r.rev;
    }
};

struct RecordSortComparator {
    __host__ __device__ bool operator()(const Record& a, const Record& b) const {
        if (a.rev != b.rev) return a.rev > b.rev;
        return a.od < b.od;
    }
};

struct KeyEq {
    __host__ __device__ bool operator()(const RecordKey& a, const RecordKey& b) const {
        return a.lk == b.lk && a.od == b.od && a.sp == b.sp;
    }
};

std::vector<torch::Tensor> q3_launcher(
    torch::Tensor l_orderkey,
    torch::Tensor l_extendedprice,
    torch::Tensor l_discount,
    torch::Tensor l_shipdate_days,
    torch::Tensor o_orderdate_days,
    torch::Tensor o_shippriority,
    int32_t shipdate_lo_days,
    int32_t orderdate_hi_days,
    int32_t top_n
) {
    TORCH_CHECK(l_orderkey.is_cuda(), "Inputs must be CUDA");
    TORCH_CHECK(l_extendedprice.scalar_type() == torch::kFloat64, "Price must be Float64");
    
    l_orderkey = l_orderkey.contiguous();
    l_extendedprice = l_extendedprice.contiguous();
    l_discount = l_discount.contiguous();
    l_shipdate_days = l_shipdate_days.contiguous();
    o_orderdate_days = o_orderdate_days.contiguous();
    o_shippriority = o_shippriority.contiguous();
    
    int64_t n = l_orderkey.numel();
    cudaStream_t stream = 0;

    Record* d_records;
    cudaMalloc(&d_records, n * sizeof(Record));
    
    unsigned long long* d_count;
    cudaMalloc(&d_count, sizeof(unsigned long long));
    cudaMemset(d_count, 0, sizeof(unsigned long long));

    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    pack_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
        l_orderkey.data_ptr<int64_t>(),
        l_extendedprice.data_ptr<double>(),
        l_discount.data_ptr<double>(),
        l_shipdate_days.data_ptr<int32_t>(),
        o_orderdate_days.data_ptr<int32_t>(),
        o_shippriority.data_ptr<int32_t>(),
        shipdate_lo_days,
        orderdate_hi_days,
        d_records,
        d_count,
        n
    );

    unsigned long long h_count = 0;
    cudaMemcpy(&h_count, d_count, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    
    if (h_count == 0) {
        cudaFree(d_records);
        cudaFree(d_count);
        return {
            torch::empty({0}, l_orderkey.options()),
            torch::empty({0}, l_extendedprice.options()),
            torch::empty({0}, o_orderdate_days.options()),
            torch::empty({0}, o_shippriority.options())
        };
    }

    auto policy = thrust::cuda::par.on(stream);
    thrust::device_ptr<Record> records_ptr(d_records);

    // Sort by key (lk, od, sp) for grouping
    thrust::sort(policy, records_ptr, records_ptr + h_count, 
        [] __host__ __device__ (const Record& a, const Record& b) {
            if (a.lk != b.lk) return a.lk < b.lk;
            if (a.od != b.od) return a.od < b.od;
            return a.sp < b.sp;
        }
    );

    // Allocate output arrays for unique keys and summed revenue
    int64_t* d_unique_lk;
    int32_t* d_unique_od;
    int32_t* d_unique_sp;
    double* d_unique_rev;
    cudaMalloc(&d_unique_lk, h_count * sizeof(int64_t));
    cudaMalloc(&d_unique_od, h_count * sizeof(int32_t));
    cudaMalloc(&d_unique_sp, h_count * sizeof(int32_t));
    cudaMalloc(&d_unique_rev, h_count * sizeof(double));

    // Use transform iterators to extract keys and values
    auto keys_in = thrust::make_transform_iterator(records_ptr, KeyExtractor());
    auto vals_in = thrust::make_transform_iterator(records_ptr, RevExtractor());
    
    // Create a custom output iterator that writes to separate arrays
    // We'll use a simpler approach: reduce_by_key with separate key arrays
    // First, create a flat key array for reduce_by_key
    
    // Actually, let's do manual segmented reduction after sort
    // This is more reliable than thrust::reduce_by_key with complex types
    
    // Launch kernel to do segmented sum
    auto segmented_reduce_kernel = [] __global__ (
        const Record* records,
        int64_t* out_lk,
        int32_t* out_od,
        int32_t* out_sp,
        double* out_rev,
        int64_t* out_count,
        int64_t n
    ) {
        int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= n) return;
        
        RecordKey curr = {records[idx].lk, records[idx].od, records[idx].sp};
        
        // Check if this is the start of a new group
        bool is_first = (idx == 0);
        if (!is_first) {
            RecordKey prev = {records[idx-1].lk, records[idx-1].od, records[idx-1].sp};
            is_first = !(curr.lk == prev.lk && curr.od == prev.od && curr.sp == prev.sp);
        }
        
        if (is_first) {
            // Find end of this group
            int64_t group_end = idx + 1;
            while (group_end < n) {
                RecordKey next = {records[group_end].lk, records[group_end].od, records[group_end].sp};
                if (!(curr.lk == next.lk && curr.od == next.od && curr.sp == next.sp)) {
                    break;
                }
                group_end++;
            }
            
            // Sum revenue for this group
            double sum = 0.0;
            for (int64_t i = idx; i < group_end; i++) {
                sum += records[i].rev;
            }
            
            // Write output
            int64_t out_idx = atomicAdd(out_count, (unsigned long long)1);
            out_lk[out_idx] = curr.lk;
            out_od[out_idx] = curr.od;
            out_sp[out_idx] = curr.sp;
            out_rev[out_idx] = sum;
        }
    };
    
    unsigned long long* d_unique_count;
    cudaMalloc(&d_unique_count, sizeof(unsigned long long));
    cudaMemset(d_unique_count, 0, sizeof(unsigned long long));
    
    int blocks_reduce = (h_count + BLOCK_SIZE - 1) / BLOCK_SIZE;
    segmented_reduce_kernel<<<blocks_reduce, BLOCK_SIZE, 0, stream>>>(
        d_records, d_unique_lk, d_unique_od, d_unique_sp, d_unique_rev,
        d_unique_count, h_count
    );
    
    int64_t unique_count = 0;
    cudaMemcpy(&unique_count, d_unique_count, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    
    if (unique_count == 0) {
        cudaFree(d_records);
        cudaFree(d_count);
        cudaFree(d_unique_lk);
        cudaFree(d_unique_od);
        cudaFree(d_unique_sp);
        cudaFree(d_unique_rev);
        cudaFree(d_unique_count);
        return {
            torch::empty({0}, l_orderkey.options()),
            torch::empty({0}, l_extendedprice.options()),
            torch::empty({0}, o_orderdate_days.options()),
            torch::empty({0}, o_shippriority.options())
        };
    }

    // Pack unique records for final sort
    Record* d_unique;
    cudaMalloc(&d_unique, unique_count * sizeof(Record));
    
    int blocks_pack = (unique_count + BLOCK_SIZE - 1) / BLOCK_SIZE;
    pack_unique_kernel<<<blocks_pack, BLOCK_SIZE, 0, stream>>>(
        d_unique_lk, d_unique_od, d_unique_sp, d_unique_rev,
        d_unique, unique_count
    );

    // Sort by revenue DESC, orderdate ASC
    thrust::device_ptr<Record> unique_ptr(d_unique);
    thrust::sort(policy, unique_ptr, unique_ptr + unique_count, RecordSortComparator());

    int64_t out_size = (unique_count < top_n) ? unique_count : top_n;

    auto options_lk = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);
    auto options_rev = torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCUDA);
    auto options_od = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    auto options_sp = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);

    torch::Tensor out_lk = torch::empty({out_size}, options_lk);
    torch::Tensor out_rev = torch::empty({out_size}, options_rev);
    torch::Tensor out_od = torch::empty({out_size}, options_od);
    torch::Tensor out_sp = torch::empty({out_size}, options_sp);

    cudaMemcpyAsync(out_lk.data_ptr<int64_t>(), d_unique_lk, out_size * sizeof(int64_t), cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(out_rev.data_ptr<double>(), d_unique_rev, out_size * sizeof(double), cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(out_od.data_ptr<int32_t>(), d_unique_od, out_size * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(out_sp.data_ptr<int32_t>(), d_unique_sp, out_size * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream);

    cudaFree(d_records);
    cudaFree(d_count);
    cudaFree(d_unique);
    cudaFree(d_unique_lk);
    cudaFree(d_unique_od);
    cudaFree(d_unique_sp);
    cudaFree(d_unique_rev);
    cudaFree(d_unique_count);

    return {out_lk, out_rev, out_od, out_sp};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q3_launcher", &q3_launcher, "TPC-H Q3 CUDA Launcher");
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
        extra_cuda_cflags=["-O3", "-arch=sm_90", "--expt-extended-lambda"],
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
    Optimized CUDA implementation of Q3 core logic.
    Fuses filter, revenue projection, group-by (sort+reduce), and final sort.
    Runs entirely on GPU via C++ extension.
    """
    results = _EXT.q3_launcher(
        l_orderkey, l_extendedprice, l_discount, l_shipdate_days,
        o_orderdate_days, o_shippriority,
        shipdate_lo_days, orderdate_hi_days, top_n
    )
    return results[0], results[1], results[2], results[3]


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

    orderdate_hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)

    cust_f = df_customer[df_customer["c_mktsegment"] == mktsegment][["c_custkey"]]
    co = cust_f.merge(df_orders, left_on="c_custkey", right_on="o_custkey")
    col = co.merge(df_lineitem, left_on="o_orderkey", right_on="l_orderkey")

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

    od_series = cudf.Series(od_t.to(torch.int64) * 86400).astype("datetime64[s]")

    return cudf.DataFrame({
        "l_orderkey": lk_t,
        "revenue": rev_t,
        "o_orderdate": od_series,
        "o_shippriority": sp_t,
    })
