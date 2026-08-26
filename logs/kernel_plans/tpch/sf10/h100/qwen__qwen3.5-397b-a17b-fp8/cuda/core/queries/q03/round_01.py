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
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/tuple.h>
#include <cuda_runtime.h>
#include <iostream>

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

struct RecordSortComparator {
    __host__ __device__ bool operator()(const Record& a, const Record& b) const {
        // Revenue DESC
        if (a.rev != b.rev) return a.rev > b.rev;
        // OrderDate ASC
        return a.od < b.od;
    }
};

struct KeyExtractor {
    __host__ __device__ RecordKey operator()(const Record& r) const {
        return {r.lk, r.od, r.sp};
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
    int64_t* __restrict__ count_out,
    int64_t n
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int32_t sd = ship_in[idx];
    int32_t od = order_in[idx];

    if (sd > ship_lo && od < order_hi) {
        int64_t pos = atomicAdd(count_out, (int64_t)1);
        double r = price_in[idx] * (1.0 - disc_in[idx]);
        out[pos] = {lk_in[idx], od, sp_in[idx], r};
    }
}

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
    
    int64_t n = l_orderkey.numel();
    auto stream = at::cuda::getCurrentCUDAStream();

    // Allocate device memory for filtered records (worst case N)
    Record* d_records;
    cudaMalloc(&d_records, n * sizeof(Record));
    
    int64_t* d_count;
    cudaMalloc(&d_count, sizeof(int64_t));
    cudaMemset(d_count, 0, sizeof(int64_t));

    // Launch pack kernel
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

    // Sync to get count
    int64_t h_count = 0;
    cudaMemcpy(&h_count, d_count, sizeof(int64_t), cudaMemcpyDeviceToHost);
    
    if (h_count == 0) {
        cudaFree(d_records);
        cudaFree(d_count);
        // Return empty tensors
        return {
            torch::empty({0}, l_orderkey.options()),
            torch::empty({0}, l_extendedprice.options()),
            torch::empty({0}, o_orderdate_days.options()),
            torch::empty({0}, o_shippriority.options())
        };
    }

    // Wrap in thrust pointers
    auto policy = thrust::cuda::par.on(stream);
    thrust::device_ptr<Record> records_ptr(d_records);

    // Sort by Key (lk, od, sp)
    thrust::sort(policy, records_ptr, records_ptr + h_count, 
        [] __host__ __device__ (const Record& a, const Record& b) {
            if (a.lk != b.lk) return a.lk < b.lk;
            if (a.od != b.od) return a.od < b.od;
            return a.sp < b.sp;
        }
    );

    // Prepare for Reduce
    // We need unique keys and summed revenue.
    // Use temporary buffers for unique records
    Record* d_unique;
    cudaMalloc(&d_unique, h_count * sizeof(Record));
    thrust::device_ptr<Record> unique_ptr(d_unique);

    // Transform iterators for keys and values
    auto key_begin = thrust::make_transform_iterator(records_ptr, KeyExtractor());
    auto key_end = key_begin + h_count;
    auto val_begin = thrust::make_transform_iterator(records_ptr, [] __host__ __device__ (const Record& r) { return r.rev; });
    
    // Output iterators for reduce_by_key
    auto out_key_begin = thrust::make_transform_iterator(unique_ptr, [] __host__ __device__ (Record& r) { return r.lk; }); 
    // Actually reduce_by_key needs separate output iterators for key and value if types differ or if we want to write to struct.
    // Easier: reduce into separate arrays then pack, OR use zip_iterator for output.
    // Let's use separate arrays for simplicity in C++.
    
    int64_t* d_unique_lk;
    int32_t* d_unique_od;
    int32_t* d_unique_sp;
    double* d_unique_rev;
    cudaMalloc(&d_unique_lk, h_count * sizeof(int64_t));
    cudaMalloc(&d_unique_od, h_count * sizeof(int32_t));
    cudaMalloc(&d_unique_sp, h_count * sizeof(int32_t));
    cudaMalloc(&d_unique_rev, h_count * sizeof(double));

    auto out_key_lk = d_unique_lk;
    auto out_key_od = d_unique_od;
    auto out_key_sp = d_unique_sp;
    auto out_val = d_unique_rev;

    // We need a custom key comparator for reduce_by_key that uses the 3 fields.
    // Thrust reduce_by_key takes a binary predicate for equality.
    auto eq_pred = [] __host__ __device__ (const RecordKey& a, const RecordKey& b) {
        return a.lk == b.lk && a.od == b.od && a.sp == b.sp;
    };

    // To use reduce_by_key with a struct key, we transform input records to RecordKey.
    // And we need output iterators that write to our separate arrays.
    // This is getting verbose. Let's use a simpler approach:
    // Since we sorted by Key, identical keys are adjacent.
    // We can use thrust::reduce_by_key with a zip_iterator for keys and a transform iterator for values.
    
    auto keys_in = thrust::make_transform_iterator(records_ptr, KeyExtractor());
    auto vals_in = thrust::make_transform_iterator(records_ptr, [] __host__ __device__ (const Record& r) { return r.rev; });
    
    // Output keys: we need to write 3 ints per key. Zip iterator for output.
    auto keys_out = thrust::make_zip_iterator(thrust::make_tuple(d_unique_lk, d_unique_od, d_unique_sp));
    
    auto result = thrust::reduce_by_key(
        policy,
        keys_in, keys_in + h_count,
        vals_in,
        keys_out,
        out_val
    );

    int64_t unique_count = result.second - out_val;

    // Now we have unique keys in (d_unique_lk, d_unique_od, d_unique_sp) and sums in d_unique_rev.
    // Pack them into d_unique Records for final sort.
    // Kernel to pack
    auto pack_unique_kernel = [] __global__ (
        int64_t* lk, int32_t* od, int32_t* sp, double* rev,
        Record* out, int64_t n
    ) {
        int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) {
            out[i] = {lk[i], od[i], sp[i], rev[i]};
        }
    };
    
    int blocks_pack = (unique_count + BLOCK_SIZE - 1) / BLOCK_SIZE;
    pack_unique_kernel<<<blocks_pack, BLOCK_SIZE, 0, stream>>>(
        d_unique_lk, d_unique_od, d_unique_sp, d_unique_rev,
        d_unique, unique_count
    );

    // Sort Unique Records by Revenue (DESC), OrderDate (ASC)
    thrust::sort(policy, unique_ptr, unique_ptr + unique_count, RecordSortComparator());

    // Determine output size
    int64_t out_size = (unique_count < top_n) ? unique_count : top_n;

    // Allocate PyTorch tensors
    auto options_lk = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);
    auto options_rev = torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCUDA);
    auto options_od = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    auto options_sp = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);

    torch::Tensor out_lk = torch::empty({out_size}, options_lk);
    torch::Tensor out_rev = torch::empty({out_size}, options_rev);
    torch::Tensor out_od = torch::empty({out_size}, options_od);
    torch::Tensor out_sp = torch::empty({out_size}, options_sp);

    // Copy data
    cudaMemcpyAsync(out_lk.data_ptr<int64_t>(), d_unique_lk, out_size * sizeof(int64_t), cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(out_rev.data_ptr<double>(), d_unique_rev, out_size * sizeof(double), cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(out_od.data_ptr<int32_t>(), d_unique_od, out_size * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(out_sp.data_ptr<int32_t>(), d_unique_sp, out_size * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream);

    // Cleanup
    cudaFree(d_records);
    cudaFree(d_count);
    cudaFree(d_unique);
    cudaFree(d_unique_lk);
    cudaFree(d_unique_od);
    cudaFree(d_unique_sp);
    cudaFree(d_unique_rev);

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
    
    # H100 uses sm_90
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
    Optimized CUDA implementation of Q3 core logic.
    Fuses filter, revenue projection, group-by (sort+reduce), and final sort.
    Runs entirely on GPU via C++ extension.
    """
    # Ensure inputs are contiguous and on CUDA
    tensors = [
        l_orderkey.contiguous(),
        l_extendedprice.contiguous(),
        l_discount.contiguous(),
        l_shipdate_days.contiguous(),
        o_orderdate_days.contiguous(),
        o_shippriority.contiguous(),
    ]
    
    # Call C++ launcher
    results = _EXT.q3_launcher(
        tensors[0], tensors[1], tensors[2], tensors[3], tensors[4], tensors[5],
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
