import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <stdint.h>
#include <thrust/sort.h>
#include <thrust/device_vector.h>
#include <thrust/binary_search.h>
#include <thrust/unique.h>

#define BLOCK_SIZE 256
#define ITEMS_PER_THREAD 8

// Find unique order keys from lineitems where commit < receipt
// Returns a device vector of unique order keys
thrust::device_vector<int64_t> find_late_order_keys(
    const int64_t* l_orderkey,
    const int32_t* l_commitdate,
    const int32_t* l_receiptdate,
    int64_t n_lineitem
) {
    thrust::device_vector<int64_t> late_keys(n_lineitem);
    
    // First pass: collect all order keys with late shipments
    thrust::device_vector<int64_t>::iterator end;
    end = thrust::copy_if(
        thrust::device,
        l_orderkey, l_orderkey + n_lineitem,
        thrust::make_transform_iterator(
            thrust::make_zip_iterator(thrust::make_tuple(l_commitdate, l_receiptdate)),
            [] __device__ (thrust::tuple<int32_t, int32_t> dates) {
                return thrust::get<0>(dates) < thrust::get<1>(dates);
            }
        ),
        late_keys.begin()
    );
    
    late_keys.resize(thrust::distance(late_keys.begin(), end));
    
    // Sort and unique
    thrust::sort(late_keys.begin(), late_keys.end());
    end = thrust::unique(late_keys.begin(), late_keys.end());
    late_keys.resize(thrust::distance(late_keys.begin(), end));
    
    return late_keys;
}

struct binary_search_exists {
    const int64_t* keys;
    int64_t n;
    
    binary_search_exists(const int64_t* k, int64_t nn) : keys(k), n(nn) {}
    
    __device__ bool operator()(int64_t order_key) const {
        return thrust::binary_search(thrust::device, keys, keys + n, order_key);
    }
};

// Count orders by priority where order is in date range AND has late lineitem
__global__ void count_by_priority_kernel(
    const int64_t* __restrict__ o_orderkey,
    const int32_t* __restrict__ o_priority,
    const int32_t* __restrict__ o_orderdate,
    int64_t n_orders,
    int64_t date_lo,
    int64_t date_hi,
    const int64_t* __restrict__ late_keys,
    int64_t n_late_keys,
    int64_t* __restrict__ counts,
    int32_t num_priorities
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Each thread processes multiple elements for better load balancing
    for (int64_t i = idx; i < n_orders; i += gridDim.x * blockDim.x) {
        int32_t od = o_orderdate[i];
        
        // Filter by date range
        if (od >= (int32_t)date_lo && od < (int32_t)date_hi) {
            int64_t ok = o_orderkey[i];
            
            // Check if this order has a late lineitem using binary search
            if (thrust::binary_search(thrust::device, late_keys, late_keys + n_late_keys, ok)) {
                int32_t pc = o_priority[i];
                if (pc >= 0 && pc < num_priorities) {
                    atomicAdd((unsigned long long*)&counts[pc], (unsigned long long)1);
                }
            }
        }
    }
}

torch::Tensor run_q4_v2(
    torch::Tensor o_orderkey,
    torch::Tensor o_orderdate,
    torch::Tensor o_priority,
    torch::Tensor l_orderkey,
    torch::Tensor l_commitdate,
    torch::Tensor l_receiptdate,
    int64_t date_lo,
    int64_t date_hi,
    int32_t num_priorities
) {
    TORCH_CHECK(o_orderkey.is_cuda(), "o_orderkey must be CUDA");
    TORCH_CHECK(o_orderkey.scalar_type() == torch::kInt64, "o_orderkey int64");
    TORCH_CHECK(o_orderdate.scalar_type() == torch::kInt32, "o_orderdate int32");
    TORCH_CHECK(o_priority.scalar_type() == torch::kInt32, "o_priority int32");
    TORCH_CHECK(l_orderkey.is_cuda(), "l_orderkey must be CUDA");
    TORCH_CHECK(l_orderkey.scalar_type() == torch::kInt64, "l_orderkey int64");
    TORCH_CHECK(l_commitdate.scalar_type() == torch::kInt32, "l_commitdate int32");
    TORCH_CHECK(l_receiptdate.scalar_type() == torch::kInt32, "l_receiptdate int32");

    o_orderkey = o_orderkey.contiguous();
    o_orderdate = o_orderdate.contiguous();
    o_priority = o_priority.contiguous();
    l_orderkey = l_orderkey.contiguous();
    l_commitdate = l_commitdate.contiguous();
    l_receiptdate = l_receiptdate.contiguous();

    int64_t n_orders = o_orderkey.size(0);
    int64_t n_lineitem = l_orderkey.size(0);

    // Find unique order keys with late shipments using Thrust
    thrust::device_vector<int64_t> late_keys = find_late_order_keys(
        l_orderkey.data_ptr<int64_t>(),
        l_commitdate.data_ptr<int32_t>(),
        l_receiptdate.data_ptr<int32_t>(),
        n_lineitem
    );
    
    int64_t n_late = late_keys.size();
    
    // Allocate counts array
    auto counts = torch::zeros({num_priorities}, o_orderkey.options().dtype(torch::kInt64)).to(o_orderkey.device());
    
    // Launch kernel with highoccupancy config
    int blocks = 256;  // Good occupancy for this workload
    int threads = BLOCK_SIZE;
    
    count_by_priority_kernel<<<blocks, threads>>>(
        o_orderkey.data_ptr<int64_t>(),
        o_priority.data_ptr<int32_t>(),
        o_orderdate.data_ptr<int32_t>(),
        n_orders,
        date_lo,
        date_hi,
        thrust::raw_pointer_cast(late_keys.data()),
        n_late,
        counts.data_ptr<int64_t>(),
        num_priorities
    );
    
    cudaDeviceSynchronize();
    return counts;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run_q4_v2", &run_q4_v2, "TPC-H Q4 v2: count orders per priority with late lineitems (CUDA)");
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
        name="q4_cuda_ext_v2",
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
        lineitem shipped late (commit date earlier than receipt date). Uses Thrust
        for efficient sort+unique to find orders with late shipments, then a fused
        CUDA kernel to filter by date range and aggregate by priority using binary
        search for the EXISTS check. Hot path stays on GPU.
    Params:
        tables: Dictionary mapping table names to cuDF DataFrames.
        date_lo: Inclusive lower bound for o_orderdate (default '1993-07-01').
        date_hi: Exclusive upper bound for o_orderdate (default '1993-10-01').
    """
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    date_lo_days = int(pd.to_datetime(date_lo).timestamp() // 86400)
    date_hi_days = int(pd.to_datetime(date_hi).timestamp() // 86400)

    priority_cat = df_orders["o_orderpriority"].astype("category")
    priority_codes = priority_cat.cat.codes
    priority_categories = priority_cat.cat.categories.to_pandas().tolist()
    num_priorities = len(priority_categories)

    o_orderkey_t = torch.as_tensor(df_orders["o_orderkey"].to_cupy(), dtype=torch.int64).cuda()
    o_orderdate_t = torch.as_tensor(
        ((df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")).to_cupy(),
        dtype=torch.int32
    ).cuda()
    o_priority_t = torch.as_tensor(priority_codes.to_cupy(), dtype=torch.int32).cuda()

    o_orderkey_t = o_orderkey_t.contiguous()
    o_orderdate_t = o_orderdate_t.contiguous()
    o_priority_t = o_priority_t.contiguous()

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

    counts_tensor = _EXT.run_q4_v2(
        o_orderkey_t,
        o_orderdate_t,
        o_priority_t,
        l_orderkey_t,
        l_commitdate_t,
        l_receiptdate_t,
        date_lo_days,
        date_hi_days,
        num_priorities,
    )

    counts = counts_tensor.cpu().tolist()
    result_rows = [(priority_categories[i], cnt) for i, cnt in enumerate(counts) if cnt > 0]

    result = cudf.DataFrame({
        "o_orderpriority": cudf.Series([r[0] for r in result_rows], dtype="object"),
        "order_count": cudf.Series([r[1] for r in result_rows], dtype="int64"),
    })
    result = result.sort_values("o_orderpriority").reset_index(drop=True)
    return result
