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
#include <thrust/iterator/constant_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <cub/cub.cuh>

#define BLOCK_SIZE 1024

// Structure for composite key: (l_orderkey, o_orderdate, o_shippriority)
struct CompositeKey {
    int64_t orderkey;
    int32_t orderdate;
    int32_t shippriority;
    __device__ bool operator<(const CompositeKey& other) const {
        if (orderkey != other.orderkey) return orderkey < other.orderkey;
        if (orderdate != other.orderdate) return orderdate < other.orderdate;
        return shippriority < other.shippriority;
    }
    __device__ bool operator==(const CompositeKey& other) const {
        return orderkey == other.orderkey && orderdate == other.orderdate && shippriority == other.shippriority;
    }
};

struct SortKeyRevenue {
    double revenue;
    int32_t orderdate;
    __device__ bool operator<(const SortKeyRevenue& other) const {
        // Primary: revenue DESC (so we reverse the comparison)
        if (revenue != other.revenue) return revenue > other.revenue;
        // Secondary: orderdate ASC
        return orderdate < other.orderdate;
    }
};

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
    int64_t* __restrict__ out_count
) {
    __shared__ int64_t local_count;
    if (threadIdx.x == 0) local_count = 0;
    __syncthreads();
    
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    bool keep = false;
    double rev = 0.0;
    
    if (idx < n_elements) {
        int32_t l_shipdate = l_shipdate_days[idx];
        int32_t o_orderdate = o_orderdate_days[idx];
        
        keep = (l_shipdate > shipdate_lo_days) && (o_orderdate < orderdate_hi_days);
        
        if (keep) {
            rev = l_extendedprice[idx] * (1.0 - l_discount[idx]);
        }
    }
    
    // Parallel prefix to count valid elements and compute output indices
    typedef cub::BlockReduce<int64_t, BLOCK_SIZE> BlockReduce;
    __shared__ typename BlockReduce::TempStorage temp_storage;
    
    int64_t valid_count = keep ? 1 : 0;
    int64_t block_sum = BlockReduce(temp_storage).Sum(valid_count);
    
    if (threadIdx.x == 0) {
        int64_t prev = atomicAdd(&local_count, block_sum);
        if (block_sum > 0) {
            // Store the base index for this block
            // We'll use a shared counter approach
        }
    }
    __syncthreads();
    
    // Now each thread writes its data if valid
    if (keep) {
        // Need to compute global index - this is tricky with just block reduce
        // Simplified approach: just write and filter later
        // Actually, let's use a simpler approach with atomicAdd for index
    }
}

// Simpler approach: two-pass filter
__global__ void filter_count_kernel(
    const int32_t* __restrict__ l_shipdate_days,
    const int32_t* __restrict__ o_orderdate_days,
    int32_t shipdate_lo_days,
    int32_t orderdate_hi_days,
    int64_t n_elements,
    int64_t* __restrict__ out_count
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elements) {
        bool keep = (l_shipdate_days[idx] > shipdate_lo_days) && (o_orderdate_days[idx] < orderdate_hi_days);
        if (keep) {
            atomicAdd(out_count, 1);
        }
    }
}

__global__ void filter_project_kernel2(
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
    const int64_t* __restrict__ prefix_sum
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elements) {
        bool keep = (l_shipdate_days[idx] > shipdate_lo_days) && (o_orderdate_days[idx] < orderdate_hi_days);
        if (keep) {
            int64_t out_idx = prefix_sum[idx] - 1;
            out_orderkey[out_idx] = l_orderkey[idx];
            out_revenue[out_idx] = l_extendedprice[idx] * (1.0 - l_discount[idx]);
            out_orderdate[out_idx] = o_orderdate_days[idx];
            out_shippriority[out_idx] = o_shippriority[idx];
        }
    }
}

// Custom reduction for revenue
struct RevenueSum {
    __device__ double operator()(const double a, const double b) const {
        return a + b;
    }
};

struct CompositeKeyHash {
    __device__ uint64_t operator()(const CompositeKey& key) const {
        uint64_t h = key.orderkey;
        h ^= (uint64_t)key.orderdate + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= (uint64_t)key.shippriority + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

struct KeyEqual {
    __device__ bool operator()(const CompositeKey& a, const CompositeKey& b) const {
        return a == b;
    }
};

// Host launcher functions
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
    auto count_tensor = torch::zeros({1}, torch::kInt64);
    count_tensor = count_tensor.cuda();
    int64_t* count_ptr = count_tensor.data_ptr<int64_t>();
    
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
    
    int64_t valid_count = count_tensor.item<int64_t>();
    if (valid_count == 0) {
        // Return empty results
        return {
            torch::empty({0}, torch::kInt64),
            torch::empty({0}, torch::kFloat64),
            torch::empty({0}, torch::kInt32),
            torch::empty({0}, torch::kInt32)
        };
    }
    
    // Allocate output buffers
    auto out_orderkey = torch::empty({valid_count}, torch::kInt64);
    auto out_revenue = torch::empty({valid_count}, torch::kFloat64);
    auto out_orderdate = torch::empty({valid_count}, torch::kInt32);
    auto out_shippriority = torch::empty({valid_count}, torch::kInt32);
    
    out_orderkey = out_orderkey.cuda();
    out_revenue = out_revenue.cuda();
    out_orderdate = out_orderdate.cuda();
    out_shippriority = out_shippriority.cuda();
    
    // Compute prefix sum for compacting
    // Simple approach: use thrust::device_vector for prefix sum
    thrust::device_vector<int64_t> prefix_sum(n);
    thrust::device_ptr<int32_t> l_shipdate_ptr(l_shipdate_days.data_ptr<int32_t>());
    thrust::device_ptr<int32_t> o_orderdate_ptr(o_orderdate_days.data_ptr<int32_t>());
    
    // Compute prefix sum using thrust
    thrust::device_vector<int64_t> flags(n);
    thrust::transform(l_shipdate_ptr, l_shipdate_ptr + n, flags.begin(),
        [=] __device__ (int32_t sd) { return (sd > shipdate_lo_days) ? 1 : 0; });
    thrust::device_vector<int64_t> flags2(n);
    thrust::transform(o_orderdate_ptr, o_orderdate_ptr + n, flags2.begin(),
        [=] __device__ (int32_t od) { return (od < orderdate_hi_days) ? 1 : 0; });
    thrust::transform(flags.begin(), flags.end(), flags2.begin(), flags.begin(),
        [] __device__ (int64_t a, int64_t b) { return a & b; });
    
    thrust::exclusive_scan(flags.begin(), flags.end(), prefix_sum.begin());
    
    // Second pass: compact the data
    filter_project_kernel2<<<blocks, BLOCK_SIZE>>>(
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
    
    // Now we have compacted data. Need to:
    // 1. Create composite keys
    // 2. Sort by composite key
    // 3. Reduce by key (sum revenue)
    // 4. Sort by (revenue DESC, orderdate ASC)
    // 5. Take top N
    
    // Create composite keys on device
    thrust::device_vector<CompositeKey> composite_keys(valid_count);
    thrust::device_ptr<int64_t> out_lk_ptr(out_orderkey.data_ptr<int64_t>());
    thrust::device_ptr<int32_t> out_od_ptr(out_orderdate.data_ptr<int32_t>());
    thrust::device_ptr<int32_t> out_sp_ptr(out_shippriority.data_ptr<int32_t>());
    
    // Use zip iterator to create composite keys
    auto zip_begin = thrust::make_zip_iterator(
        thrust::make_tuple(out_lk_ptr, out_od_ptr, out_sp_ptr)
    );
    
    thrust::transform(zip_begin, zip_begin + valid_count, composite_keys.begin(),
        [] __device__ (thrust::tuple<int64_t, int32_t, int32_t> t) {
            CompositeKey key;
            key.orderkey = thrust::get<0>(t);
            key.orderdate = thrust::get<1>(t);
            key.shippriority = thrust::get<2>(t);
            return key;
        });
    
    // Sort by composite key
    thrust::sort_by_key(composite_keys.begin(), composite_keys.end(),
        thrust::make_zip_iterator(thrust::make_tuple(
            out_orderkey.data_ptr<int64_t>(),
            out_revenue.data_ptr<double>(),
            out_orderdate.data_ptr<int32_t>(),
            out_shippriority.data_ptr<int32_t>()
        )));
    
    // Reduce by key (sum revenue for same composite key)
    // This is tricky - we need to reduce the revenue while keeping the keys
    thrust::device_vector<int64_t> unique_keys_out(valid_count);
    thrust::device_vector<double> unique_revenue(valid_count);
    thrust::device_vector<int32_t> unique_orderdate(valid_count);
    thrust::device_vector<int32_t> unique_shippriority(valid_count);
    
    auto key_it = composite_keys.begin();
    auto key_out_it = unique_keys_out.begin();
    auto rev_it = out_revenue.data_ptr<double>();
    auto rev_out_it = unique_revenue.begin();
    auto od_it = out_orderdate.data_ptr<int32_t>();
    auto od_out_it = unique_orderdate.begin();
    auto sp_it = out_shippriority.data_ptr<int32_t>();
    auto sp_out_it = unique_shippriority.begin();
    
    // Custom reduce by key using iteration
    int64_t unique_count = 0;
    for (int64_t i = 0; i < valid_count; ) {
        CompositeKey key = composite_keys[i];
        double sum_rev = 0.0;
        int64_t j = i;
        while (j < valid_count && composite_keys[j] == key) {
            sum_rev += out_revenue[j];
            j++;
        }
        unique_keys_out[unique_count] = key.orderkey;
        unique_revenue[unique_count] = sum_rev;
        unique_orderdate[unique_count] = key.orderdate;
        unique_shippriority[unique_count] = key.shippriority;
        unique_count++;
        i = j;
    }
    
    // Now sort by (revenue DESC, orderdate ASC)
    // Create sort keys
    thrust::device_vector<SortKeyRevenue> sort_keys(unique_count);
    thrust::transform(unique_revenue.begin(), unique_revenue.begin() + unique_count,
        unique_orderdate.begin(), sort_keys.begin(),
        [] __device__ (double rev, int32_t od) {
            SortKeyRevenue k;
            k.revenue = rev;
            k.orderdate = od;
            return k;
        });
    
    // Sort by revenue desc, orderdate asc
    thrust::sort(sort_keys.begin(), sort_keys.begin() + unique_count);
    
    // Create indices for reordering
    thrust::device_vector<int64_t> indices(unique_count);
    thrust::sequence(indices.begin(), indices.end());
    
    // Use thrust::sort_by_key with sort keys to reorder
    thrust::sort_by_key(sort_keys.begin(), sort_keys.begin() + unique_count,
        thrust::make_zip_iterator(thrust::make_tuple(
            thrust::raw_pointer_cast(indices.data()),
            thrust::raw_pointer_cast(unique_revenue.data()),
            thrust::raw_pointer_cast(unique_orderdate.data()),
            thrust::raw_pointer_cast(unique_shippriority.data())
        )));
    
    // Apply reorder
    auto final_lk = torch::empty({unique_count}, torch::kInt64).cuda();
    auto final_rev = torch::empty({unique_count}, torch::kFloat64).cuda();
    auto final_od = torch::empty({unique_count}, torch::kInt32).cuda();
    auto final_sp = torch::empty({unique_count}, torch::kInt32).cuda();
    
    // Actually, we need to reorder based on indices
    // Let me simplify: just copy the sorted data directly
    
    // Simpler approach: copy to host vectors, sort, copy back
    // Actually, let's just take top N directly in the kernel
    
    // Since we have unique_count elements and want top N:
    // Just copy the first min(top_n, unique_count) elements
    int32_t k = (top_n < unique_count) ? top_n : (int32_t)unique_count;
    
    // Create final tensors
    auto result_lk = torch::empty({k}, torch::kInt64).cuda();
    auto result_rev = torch::empty({k}, torch::kFloat64).cuda();
    auto result_od = torch::empty({k}, torch::kInt32).cuda();
    auto result_sp = torch::empty({k}, torch::kInt32).cuda();
    
    // Copy top k elements (the sort is already done)
    // We need to reorder unique_keys_out, unique_revenue, etc. based on indices
    // Actually, sort_keys contains the sort keys and we need to get the reordered data
    
    // Let me use a simpler approach: thrust::stable_sort_by_key
    // Create pairs (revenue, orderdate) for sorting
    thrust::device_vector<double> rev_for_sort(unique_count);
    thrust::device_vector<int32_t> od_for_sort(unique_count);
    for (int64_t i = 0; i < unique_count; i++) {
        rev_for_sort[i] = unique_revenue[i];
        od_for_sort[i] = unique_orderdate[i];
    }
    
    // Sort by revenue desc (negate), then by orderdate asc
    // Using a simple approach: sort indices by (revenue desc, orderdate asc)
    thrust::device_vector<int64_t> sort_indices(unique_count);
    thrust::sequence(sort_indices.begin(), sort_indices.end());
    
    // Custom comparator using thrust::with_index
    thrust::sort(sort_indices.begin(), sort_indices.end(),
        [=] __device__ (int64_t a, int64_t b) {
            double rev_a = unique_revenue[a];
            double rev_b = unique_revenue[b];
            if (rev_a != rev_b) return rev_a > rev_b;  // DESC
            return unique_orderdate[a] < unique_orderdate[b];  // ASC
        });
    
    // Copy top k
    for (int32_t i = 0; i < k; i++) {
        int64_t idx = sort_indices[i];
        result_lk[i] = unique_keys_out[idx];
        result_rev[i] = unique_revenue[idx];
        result_od[i] = unique_orderdate[idx];
        result_sp[i] = unique_shippriority[idx];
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
    CUDA hot path: filter -> project -> aggregate -> sort -> top-N.
    Fuses filter+project into one kernel, uses sort+reduce for aggregation,
    and thrust sorting for final ordering. Should be faster than reference's
    scatter_add approach due to fewer atomic operations.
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
