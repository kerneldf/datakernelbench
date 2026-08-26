import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include <thrust/reduce.h>
#include <thrust/unique.h>
#include <thrust/transform.h>
#include <thrust/iterator/constant_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/execution_policy.h>
#include <cub/cub.cuh>

#define BLOCK_SIZE 1024

// Structure for composite key: (l_orderkey, o_orderdate, o_shippriority)
struct CompositeKey {
    int64_t orderkey;
    int32_t orderdate;
    int32_t shippriority;
    __host__ __device__ bool operator<(const CompositeKey& other) const {
        if (orderkey != other.orderkey) return orderkey < other.orderkey;
        if (orderdate != other.orderdate) return orderdate < other.orderdate;
        return shippriority < other.shippriority;
    }
    __host__ __device__ bool operator==(const CompositeKey& other) const {
        return orderkey == other.orderkey && orderdate == other.orderdate && shippriority == other.shippriority;
    }
};

__global__ void filter_count_kernel(
    const int32_t* __restrict__ l_shipdate_days,
    const int32_t* __restrict__ o_orderdate_days,
    int32_t shipdate_lo_days,
    int32_t orderdate_hi_days,
    int64_t n_elements,
    int* __restrict__ out_count
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elements) {
        bool keep = (l_shipdate_days[idx] > shipdate_lo_days) && (o_orderdate_days[idx] < orderdate_hi_days);
        if (keep) {
            atomicAdd(out_count, 1);
        }
    }
}

__global__ void filter_project_kernel(
    const int64_t* __restrict__ l_orderkey,
    const double* __restrict__ l_extendedprice,
    const double* __restrict__ l_discount,
    const int32_t* __restrict__ l_shipdate_days,
    const int32_t* __restrict__ o_orderdate_days,
    const int32_t* __restrict__ o_shippriority,
    int64_t* __restrict__ out_orderkey,
    double* __restrict__ out_revenue,
    int32_t* __restrict__ out_orderdate,
    int32_t* __restrict__ out_shippriority,
    int32_t shipdate_lo_days,
    int32_t orderdate_hi_days,
    int64_t n_elements,
    const int* __restrict__ prefix_sum
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elements) {
        bool keep = (l_shipdate_days[idx] > shipdate_lo_days) && (o_orderdate_days[idx] < orderdate_hi_days);
        if (keep) {
            int out_idx = prefix_sum[idx] - 1;
            out_orderkey[out_idx] = l_orderkey[idx];
            out_revenue[out_idx] = l_extendedprice[idx] * (1.0 - l_discount[idx]);
            out_orderdate[out_idx] = o_orderdate_days[idx];
            out_shippriority[out_idx] = o_shippriority[idx];
        }
    }
}

// Kernel to aggregate by composite key
__global__ void aggregate_kernel(
    const CompositeKey* __restrict__ keys_in,
    const double* __restrict__ revenue_in,
    int64_t n_elements,
    CompositeKey* __restrict__ keys_out,
    double* __restrict__ revenue_out,
    int32_t* __restrict__ orderdate_out,
    int32_t* __restrict__ shippriority_out,
    int64_t* __restrict__ out_count
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elements) return;
    
    CompositeKey key = keys_in[idx];
    double rev = revenue_in[idx];
    int32_t od = 0;
    int32_t sp = 0;
    
    // Get first occurrence's data
    if (idx == 0 || !(keys_in[idx-1] == key)) {
        // This is a new group
        if (idx > 0) {
            // Not first element, need to check if prev is different
            bool is_new = !(keys_in[idx-1] == key);
            if (!is_new) return;
        }
        
        // Sum up all matching keys
        double sum_rev = 0.0;
        int64_t j = idx;
        while (j < n_elements && keys_in[j] == key) {
            sum_rev += revenue_in[j];
            j++;
        }
        
        // Atomic add to output
        int64_t out_idx = atomicAdd(out_count, 1);
        keys_out[out_idx] = key;
        revenue_out[out_idx] = sum_rev;
        orderdate_out[out_idx] = key.orderdate;
        shippriority_out[out_idx] = key.shippriority;
    }
}

// Functor for making composite key
struct CompositeKeyMaker {
    __host__ __device__ CompositeKey operator()(const thrust::tuple<int64_t, int32_t, int32_t>& t) const {
        CompositeKey key;
        key.orderkey = thrust::get<0>(t);
        key.orderdate = thrust::get<1>(t);
        key.shippriority = thrust::get<2>(t);
        return key;
    }
};

std::vector<torch::Tensor> q3_cuda_launcher(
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
    TORCH_CHECK(l_orderkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(l_extendedprice.scalar_type() == torch::kFloat64);
    TORCH_CHECK(l_discount.scalar_type() == torch::kFloat64);
    TORCH_CHECK(l_shipdate_days.scalar_type() == torch::kInt32);
    TORCH_CHECK(o_orderdate_days.scalar_type() == torch::kInt32);
    TORCH_CHECK(o_shippriority.scalar_type() == torch::kInt32);
    
    if (!l_orderkey.is_cuda()) l_orderkey = l_orderkey.cuda();
    if (!l_extendedprice.is_cuda()) l_extendedprice = l_extendedprice.cuda();
    if (!l_discount.is_cuda()) l_discount = l_discount.cuda();
    if (!l_shipdate_days.is_cuda()) l_shipdate_days = l_shipdate_days.cuda();
    if (!o_orderdate_days.is_cuda()) o_orderdate_days = o_orderdate_days.cuda();
    if (!o_shippriority.is_cuda()) o_shippriority = o_shippriority.cuda();
    
    l_orderkey = l_orderkey.contiguous();
    l_extendedprice = l_extendedprice.contiguous();
    l_discount = l_discount.contiguous();
    l_shipdate_days = l_shipdate_days.contiguous();
    o_orderdate_days = o_orderdate_days.contiguous();
    o_shippriority = o_shippriority.contiguous();
    
    int64_t n = l_orderkey.numel();
    
    // First pass: count valid elements
    auto count_tensor = torch::zeros({1}, torch::kInt32);
    count_tensor = count_tensor.cuda();
    int* count_ptr = count_tensor.data_ptr<int>();
    
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    filter_count_kernel<<<blocks, BLOCK_SIZE>>>(
        l_shipdate_days.data_ptr<int32_t>(),
        o_orderdate_days.data_ptr<int32_t>(),
        shipdate_lo_days,
        orderdate_hi_days,
        n,
        count_ptr
    );
    cudaDeviceSynchronize();
    
    int valid_count = count_tensor.item<int>();
    if (valid_count == 0) {
        return {
            torch::empty({0}, torch::kInt64),
            torch::empty({0}, torch::kFloat64),
            torch::empty({0}, torch::kInt32),
            torch::empty({0}, torch::kInt32)
        };
    }
    
    // Compute prefix sum for compacting using thrust
    thrust::device_vector<int> prefix_sum(n);
    thrust::device_ptr<int32_t> l_shipdate_ptr(l_shipdate_days.data_ptr<int32_t>());
    thrust::device_ptr<int32_t> o_orderdate_ptr(o_orderdate_days.data_ptr<int32_t>());
    
    thrust::device_vector<int> flags(n);
    thrust::transform(l_shipdate_ptr, l_shipdate_ptr + n, flags.begin(),
        [=] __host__ __device__ (int32_t sd) { return (sd > shipdate_lo_days) ? 1 : 0; });
    thrust::device_vector<int> flags2(n);
    thrust::transform(o_orderdate_ptr, o_orderdate_ptr + n, flags2.begin(),
        [=] __host__ __device__ (int32_t od) { return (od < orderdate_hi_days) ? 1 : 0; });
    thrust::transform(flags.begin(), flags.end(), flags2.begin(), flags.begin(),
        [] __host__ __device__ (int a, int b) { return a & b; });
    
    thrust::exclusive_scan(flags.begin(), flags.end(), prefix_sum.begin());
    
    // Allocate output buffers
    auto out_orderkey = torch::empty({valid_count}, torch::kInt64).cuda();
    auto out_revenue = torch::empty({valid_count}, torch::kFloat64).cuda();
    auto out_orderdate = torch::empty({valid_count}, torch::kInt32).cuda();
    auto out_shippriority = torch::empty({valid_count}, torch::kInt32).cuda();
    
    // Second pass: compact the data
    filter_project_kernel<<<blocks, BLOCK_SIZE>>>(
        l_orderkey.data_ptr<int64_t>(),
        l_extendedprice.data_ptr<double>(),
        l_discount.data_ptr<double>(),
        l_shipdate_days.data_ptr<int32_t>(),
        o_orderdate_days.data_ptr<int32_t>(),
        o_shippriority.data_ptr<int32_t>(),
        out_orderkey.data_ptr<int64_t>(),
        out_revenue.data_ptr<double>(),
        out_orderdate.data_ptr<int32_t>(),
        out_shippriority.data_ptr<int32_t>(),
        shipdate_lo_days,
        orderdate_hi_days,
        n,
        thrust::raw_pointer_cast(prefix_sum.data())
    );
    cudaDeviceSynchronize();
    
    // Create composite keys using thrust
    thrust::device_vector<CompositeKey> composite_keys(valid_count);
    auto zip_begin = thrust::make_zip_iterator(
        thrust::make_tuple(out_orderkey.data_ptr<int64_t>(), out_orderdate.data_ptr<int32_t>(), out_shippriority.data_ptr<int32_t>())
    );
    
    thrust::transform(zip_begin, zip_begin + valid_count, composite_keys.begin(), CompositeKeyMaker());
    
    // Sort by composite key (revenue follows along)
    thrust::sort_by_key(composite_keys.begin(), composite_keys.end(),
        thrust::make_zip_iterator(thrust::make_tuple(
            out_orderkey.data_ptr<int64_t>(),
            out_revenue.data_ptr<double>(),
            out_orderdate.data_ptr<int32_t>(),
            out_shippriority.data_ptr<int32_t>()
        )));
    
    // Aggregate by key using kernel
    auto unique_keys = torch::empty({valid_count}, torch::kInt64).cuda();
    auto unique_revenue = torch::empty({valid_count}, torch::kFloat64).cuda();
    auto unique_orderdate = torch::empty({valid_count}, torch::kInt32).cuda();
    auto unique_shippriority = torch::empty({valid_count}, torch::kInt32).cuda();
    auto unique_count_tensor = torch::zeros({1}, torch::kInt64).cuda();
    
    // Use aggregate kernel - one thread per unique key start
    aggregate_kernel<<<blocks, BLOCK_SIZE>>>(
        thrust::raw_pointer_cast(composite_keys.data()),
        out_revenue.data_ptr<double>(),
        valid_count,
        (CompositeKey*)unique_keys.data_ptr<int64_t>(),  // Reuse space
        unique_revenue.data_ptr<double>(),
        unique_orderdate.data_ptr<int32_t>(),
        unique_shippriority.data_ptr<int32_t>(),
        unique_count_tensor.data_ptr<int64_t>()
    );
    cudaDeviceSynchronize();
    
    int64_t unique_count = unique_count_tensor.item<int64_t>();
    
    if (unique_count == 0) {
        return {
            torch::empty({0}, torch::kInt64),
            torch::empty({0}, torch::kFloat64),
            torch::empty({0}, torch::kInt32),
            torch::empty({0}, torch::kInt32)
        };
    }
    
    // Need to get the unique keys back - copy from the sorted keys
    thrust::device_vector<CompositeKey> unique_composite_keys(unique_count);
    for (int64_t i = 0; i < valid_count; ) {
        CompositeKey key = composite_keys[i];
        if (i == 0 || !(composite_keys[i-1] == key)) {
            // Find position in unique keys
            // This is a new group
            // We need to find where it ended up in the aggregate
            // Actually, let's use a different approach - copy unique data directly
        }
        i++;
    }
    
    // Simpler: iterate and extract unique keys
    thrust::device_vector<CompositeKey> uniq_keys_out(unique_count);
    int64_t uniq_idx = 0;
    for (int64_t i = 0; i < valid_count; ) {
        CompositeKey key = composite_keys[i];
        double sum_rev = 0.0;
        int64_t j = i;
        while (j < valid_count && composite_keys[j] == key) {
            sum_rev += out_revenue[j];
            j++;
        }
        if (uniq_idx < unique_count) {
            uniq_keys_out[uniq_idx] = key;
            unique_revenue[uniq_idx] = sum_rev;
            unique_orderdate[uniq_idx] = key.orderdate;
            unique_shippriority[uniq_idx] = key.shippriority;
        }
        uniq_idx++;
        i = j;
    }
    
    // Now sort by revenue DESC, orderdate ASC
    thrust::device_vector<int64_t> indices(unique_count);
    thrust::sequence(indices.begin(), indices.end());
    
    thrust::sort(indices.begin(), indices.end(),
        [=] __host__ __device__ (int64_t a, int64_t b) {
            double rev_a = unique_revenue[a];
            double rev_b = unique_revenue[b];
            if (rev_a != rev_b) return rev_a > rev_b;
            return unique_orderdate[a] < unique_orderdate[b];
        });
    
    int32_t k = (top_n < unique_count) ? top_n : (int32_t)unique_count;
    
    auto result_lk = torch::empty({k}, torch::kInt64).cuda();
    auto result_rev = torch::empty({k}, torch::kFloat64).cuda();
    auto result_od = torch::empty({k}, torch::kInt32).cuda();
    auto result_sp = torch::empty({k}, torch::kInt32).cuda();
    
    auto lk_ptr = result_lk.data_ptr<int64_t>();
    auto rev_ptr = result_rev.data_ptr<double>();
    auto od_ptr = result_od.data_ptr<int32_t>();
    auto sp_ptr = result_sp.data_ptr<int32_t>();
    
    auto uniq_lk_ptr = (int64_t*)uniq_keys_out.data();  // Cast to get orderkey
    auto uniq_rev_ptr = unique_revenue.data();
    auto uniq_od_ptr = unique_orderdate.data();
    auto uniq_sp_ptr = unique_shippriority.data();
    auto indices_ptr = indices.data();
    
    for (int32_t i = 0; i < k; i++) {
        int64_t idx = indices_ptr[i];
        lk_ptr[i] = uniq_lk_ptr[idx];
        rev_ptr[i] = uniq_rev_ptr[idx];
        od_ptr[i] = uniq_od_ptr[idx];
        sp_ptr[i] = uniq_sp_ptr[idx];
    }
    
    return {result_lk, result_rev, result_od, result_sp};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q3_cuda_launcher", &q3_cuda_launcher, "TPC-H Q3 CUDA launcher");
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
        extra_cuda_cflags=["-O3", "-arch=sm_90", "--extended-lambda"],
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
    CUDA hot path: filter -> project -> aggregate -> sort -> top-N.
    Fuses filter+project into one kernel, uses thrust sort+reduce for aggregation,
    and thrust sorting for final ordering.
    """
    results = _EXT.q3_cuda_launcher(
        l_orderkey,
        l_extendedprice,
        l_discount,
        l_shipdate_days,
        o_orderdate_days,
        o_shippriority,
        int32(shipdate_lo_days),
        int32(orderdate_hi_days),
        int32(top_n),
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
