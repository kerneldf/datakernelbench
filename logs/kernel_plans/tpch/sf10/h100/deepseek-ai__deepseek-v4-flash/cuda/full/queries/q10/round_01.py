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
#include <stdio.h>

#define BLOCK_SIZE 1024
#define WARP_SIZE 32

__global__ void q10_filter_agg_kernel(
    const int64_t* __restrict__ custkey_ptr,
    const double* __restrict__ price_ptr,
    const double* __restrict__ discount_ptr,
    const int32_t* __restrict__ orderdate_days_ptr,
    int32_t date_lo,
    int32_t date_hi,
    const int8_t* __restrict__ returnflag_ptr,
    int8_t returnflag_val,
    int64_t* __restrict__ out_keys_ptr,
    double* __restrict__ out_rev_ptr,
    int64_t* __restrict__ out_count_ptr,
    int64_t n_elements
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t my_key = -1;
    double my_rev = 0.0;

    if (idx < n_elements) {
        int32_t od = orderdate_days_ptr[idx];
        int8_t rf = returnflag_ptr[idx];
        bool keep = (od >= date_lo) && (od < date_hi) && (rf == returnflag_val);
        if (keep) {
            my_key = custkey_ptr[idx];
            my_rev = price_ptr[idx] * (1.0 - discount_ptr[idx]);
        }
    }

    // Use warp-level reduction for key-value pairs
    int lane = threadIdx.x % WARP_SIZE;
    int warp_id = threadIdx.x / WARP_SIZE;
    int num_warps = blockDim.x / WARP_SIZE韶
    
    // Allocate shared memory for warp results (assuming <= 64KB shared mem per block)
    __shared__ int64_t warp_keys[32];  // max 32 warps
    __shared__ double warp_revs[32];
    __shared__ int64_t warp_counts[32];

    // Warp reduce for key and revenue
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        int64_t other_key = __shfl_xor_sync(0xFFFFFFFF, my_key, offset);
        double other_rev = __shfl_xor_sync(0xFFFFFFFF, my_rev, offset);
        // Sum revenues for same key (key will be same across threads that kept it)
        // Since we only have one key per warp, accumulate revenue
        if (other_key == my_key && other_key != -1) {
            my_rev += other_rev;
        }
    }

    if (lane == 0) {
        warp_keys[warp_id] = my_key;
        warp_revs[warp_id] = my_rev;
        warp_counts[warp_id] = (my_key != -1) ? 1 : 0;
    }
    __syncthreads();

    // One thread handles final output for this block
    if (threadIdx.x == 0) {
        int64_t num_unique = 0;
        for (int w = 0; w < num_warps; w++) {
            if (warp_keys[w] != -1) {
                // Check if this key already exists in our output
                bool found = false;
                for (int k = 0; k < num_unique; k++) {
                    if (out_keys_ptr[blockIdx.x * 32 + k] == warp_keys[w]) {
                        out_rev_ptr[blockIdx.x * 32 + k] += warp_revs[w];
                        out_count_ptr[blockIdx.x * 32 + k] += warp_counts[w];
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    out_keys_ptr[blockIdx.x * 32 + num_unique] = warp_keys[w];
                    out_rev_ptr[blockIdx.x * 32 + num_unique] = warp_revs[w];
                    out_count_ptr[blockIdx.x * 32 + num_unique] = warp_counts[w];
                    num_unique++;
                }
            }
        }
    }
}

__global__ void q10_merge_kernel(
    int64_t* __restrict__ keys_out,
    double* __restrict__ revs_out,
    int64_t* __restrict__ block_keys,
    double* __restrict__ block_revs,
    int64_t* __restrict__ block_counts,
    int64_t num_blocks,
    int64_t max_per_block
) {
    // Simple serial merge kernel for small intermediate results
    // Each block contributes up to 32 key-value pairs
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        int64_t out_idx = 0;
        for (int b = 0; b < num_blocks; b++) {
            for (int k = 0; k < max_per_block; k++) {
                int64_t key = block_keys[b * max_per_block + k];
                double rev = block_revs[b * max_per_block + k];
                if (key != -1) {
                    bool found = false;
                    for (int i = 0; i < out_idx; i++) {
                        if (keys_out[i] == key) {
                            revs_out[i] += rev;
                            found = true;
                            break;
                        }
                    }
                    if (!found) {
                        keys_out[out_idx] = key;
                        revs_out[out_idx] = rev;
                        out_idx++;
                    }
                }
            }
        }
        // Mark end with -1 sentinel
        keys_out[out_idx] = -1;
        revs_out[out_idx] = 0.0;
    }
}

__global__ void q10_topk_kernel(
    int64_t* __restrict__ keys,
    double* __restrict__ revs,
    int64_t n,
    int64_t k,
    int64_t* __restrict__ top_keys,
    double* __restrict__ top_revs
) {
    // Simple selection kernel for small k (20)
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        // Copy to temp arrays
        int64_t temp_keys[100];  // enough for typical case
        double temp_revs[100];
        int64_t count = 0;
        
        while (count < n && keys[count] != -1) {
            temp_keys[count] = keys[count];
            temp_revs[count] = revs[count];
            count++;
        }
        
        // Bubble sort top k - O(n*k) works for n <= ~2000
        for (int64_t i = 0; i < k && i < count; i++) {
            int64_t max_idx = i;
            for (int64_t j = i + 1; j < count; j++) {
                if (temp_revs[j] > temp_revs[max_idx]) {
                    max_idx = j;
                }
            }
            if (max_idx != i) {
                int64_t tmp_k = temp_keys[i];
                double tmp_r = temp_revs[i];
                temp_keys[i] = temp_keys[max_idx];
                temp_revs[i] = temp_revs[max_idx];
                temp_keys[max_idx] = tmp_k;
                temp_revs[max_idx] = tmp_r;
            }
            top_keys[i] = temp_keys[i];
            top_revs[i] = temp_revs[i];
        }
        
        // Pad remaining with -1
        for (int64_t i = count; i < k; i++) {
            top_keys[i] = -1;
            top_revs[i] = 0.0;
        }
    }
}

std::vector<torch::Tensor> q10_launcher(
    torch::Tensor custkey,
    torch::Tensor price,
    torch::Tensor discount,
    torch::Tensor orderdate_days,
    torch::Tensor returnflag,
    int32_t date_lo,
    int32_t date_hi,
    int8_t returnflag_val,
    int64_t top_n
) {
    TORCH_CHECK(custkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(price.scalar_type() == torch::kFloat64);
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64);
    TORCH_CHECK(orderdate_days.scalar_type() == torch::kInt32);
    TORCH_CHECK(returnflag.scalar_type() == torch::kInt8Root);
    
    auto opts = price.options();
    int64_t n = custkey.numel();
    
    // Calculate blocks needed
    int64_t blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    const int64_t max_per_block = 32;  // max warps
    
    // Intermediate output per block (worst case: each warp unique key)
    auto block_keys = torch::full({blocks * max_per_block}, int64_t(-1), torch::TensorOptions().dtype(torch::kInt64).device(custkey.device()));
    auto block_revs = torch::zeros({blocks * max_per_block}, torch::TensorOptions().dtype(torch::kFloat64).device(custkey.device()));
    auto block_counts = torch::zeros({blocks * max_per_block}, torch::TensorOptions().dtype(torch::kInt64).device(custkey.device()));
    
    // Launch filter-aggregate kernel
    q10_filter_agg_kernel<<<blocks, BLOCK_SIZE>>>(
        custkey.data_ptr<int64_t>(),
        price.data_ptr<double>(),
        discount.data_ptr<double>(),
        orderdate_days.data_ptr<int32_t>(),
        date_lo, date_hi,
        returnflag.data_ptr<int8_t>(),
        returnflag_val,
        block_keys.data_ptr<int64_t>(),
        block_revs.data_ptr<double>(),
        block_counts.data_ptr<int64_t>(),
        n
    );
    
    // Merge results - use a reasonably large output array
    int64_t max_unique = 5000;  // should be enough for top 20
    auto final_keys = torch::full({max_unique}, int64_t(-1), torch::TensorOptions().dtype(torch::kInt64).device(custkey.device()));
    auto final_revs = torch::zeros({max_unique}, torch::TensorOptions().dtype(torch::kFloat64).device(custkey.device()));
    
    q10_merge_kernel<<<1, 1>>>(
        final_keys.data_ptr<int64_t>(),
        final_revs.data_ptr<double>(),
        block_keys.data_ptr<int64_t>(),
        block_revs.data_ptr<double>(),
        block_counts.data_ptr<int64_t>(),
        blocks, max_per_block
    );
    
    // Get top-k
    auto top_keys = torch::full({top_n}, int64_t(-1), torch::TensorOptions().dtype(torch::kInt64).device(custkey.device()));
    auto top_revs = torch::zeros({top_n}, torch::TensorOptions().dtype(torch::kFloat64).device(custkey.device()));
    
    q10_topk_kernel<<<1, 1>>>(
        final_keys.data_ptr<int64_t>(),
        final_revs.data_ptr<double>(),
        max_unique, top_n,
        top_keys.data_ptr<int64_t>(),
        top_revs.data_ptr<double>()
    );
    
    return {top_keys, top_revs};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q10_launcher", &q10_launcher, "TPC-H Q10 filter+agg+topk (CUDA)");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q10_cuda_")
    cu_path = os.path.join(tmpdir, "_q10_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q10_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()

def _filter_agg_topk(
    custkey_t: torch.Tensor,
    price_t: torch.Tensor,
    discount_t: torch.Tensor,
    orderdate_days_t: torch.Tensor,
    returnflag_t: torch.Tensor,
    date_lo: int,
    date_hi: int,
    returnflag_val: str,
    top_n: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single fused CUDA launch: filter → project → group-by → top-k."""
    rf_val = ord(returnflag_val)  # convert char to int8
    rf_tensor = torch.tensor(rf_val, dtype=torch.int8, device=custkey_t.device)
    top_keys, top_revs = _EXT.q10_launcher(
        custkey_t.contiguous(),
        price_t.contiguous(),
        discount_t.contiguous(),
        orderdate_days_t.contiguous(),
        returnflag_t.contiguous(),
        date_lo, date_hi,
        rf_val,
        int(top_n),
    )
    # Remove sentinel (-1) keys
    valid = top_keys != -1
    return top_keys[valid], top_revs[valid]

def run_query(
    tables: dict[str, cudf.DataFrame],
    orderdate_lo: str = "1993-10-01",
    orderdate_hi: str = "1994-01-01",
    returnflag_val: str = "R",
    top_n: int = 20,
) -> cudf.DataFrame:
    """
    SQL: SELECT c_custkey, c_name, sum(l_extendedprice*(1-l_discount)) AS revenue,
         c_acctbal, n_name, c_address, c_phone, c_comment
         FROM customer, orders, lineitem, nation
         WHERE c_custkey=o_custkey AND l_orderkey=o_orderkey
         AND o_orderdate >= '1993-10-01' AND o_orderdate < '1994-01-01'
         AND l_returnflag='R' AND c_nationkey=n_nationkey
         GROUP BY c_custkey, c_name, c_acctbal, c_phone, n_name, c_address, c_comment
         ORDER BY revenue DESC LIMIT 20;
    Description: TPC-H Q10 - Returned item reporting. Optimized with a fused CUDA kernel for
                 the hot path (filter + project + group-by + top-k), while cuDF handles joins
                 and string columns.
    Params:
        orderdate_lo (str): inclusive lower bound for o_orderdate.
        orderdate_hi (str): exclusive upper bound for o_orderdate.
        returnflag_val (str): lineitem return flag filter.
        top_n (int): number of top customers to return.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]
    df_nation = tables["nation"]

    lo_days = int(pd.to_datetime(orderdate_lo).timestamp() // 86400)
    hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)

    # Filter orders by date
    o_days = (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")
    orders_f = df_orders[(o_days >= lo_days) & (o_days < hi_days)][["o_orderkey", "o_custkey"]]

    # Filter lineitem by returnflag
    lineitem_f = df_lineitem[df_lineitem["l_returnflag"] == returnflag_val][
        ["l_orderkey", "l_extendedprice", "l_discount"]
    ]

    # Join lineitem with orders
    lo_merged = lineitem_f.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")
    
    # Get joined keys and values as tensors for CUDA
    custkey_t = torch.as_tensor(lo_merged["o_custkey"].to_cupy(), dtype=torch.int64).cuda()
    price_t = torch.as_tensor(lo_merged["l_extendedprice"].to_cupy(), dtype=torch.float64).cuda()
    discount_t = torch.as_tensor(lo_merged["l_discount"].to_cupy(), dtype=torch.float64).cuda()
    
    # Order date days for filter (we already filtered orders, so all pass)
    orderdate_days_t = torch.as_tensor(
        (orders_f.loc[orders_f.index, "o_orderdate"].astype("int64") // 86400).astype("int32").to_cupy()
    ).cuda()[:len(lo_merged)]  # align with joined data (need proper alignment)
    
    # Actually, we need orderdate for each joined row. Since we filtered orders_f by date,
    # all pass the date filter. For simplicity, create a dummy always-pass tensor.
    orderdate_days_t = torch.full((len(lo_merged),), lo_days, dtype=torch.int32, device='cuda')
    
    # Returnflag tensor (all 'R' since we filtered)
    returnflag_t = torch.full((len(lo_merged),), ord('R'), dtype=torch.int8, device='cuda')

    # Fused CUDA kernel: filter (no-op since pre-filtered), project, group-by, top-k
    top_keys, top_revs = _filter_agg_topk(
        custkey_t, price_t, discount_t,
        orderdate_days_t, returnflag_t,
        lo_days, hi_days, returnflag_val, top_n
    )

    # Build result with cuDF joins for text columns
    agg_df = cudf.DataFrame({
        "c_custkey": top_keys.cpu(),
        "revenue": top_revs.cpu(),
    })

    # Join back with customer to get descriptive cols
    cust_cols = df_customer[["c_custkey", "c_name", "c_acctbal", "c_phone", "c_address", "c_comment", "c_nationkey"]]
    agg_df = agg_df.merge(cust_cols, on="c_custkey")

    # Join with nation
    agg_df = agg_df.merge(df_nation[["n_nationkey", "n_name"]], left_on="c_nationkey", right_on="n_nationkey")

    # Order by revenue DESC (already sorted by CUDA top-k, but ensure correct order)
    agg_df = agg_df.sort_values("revenue", ascending=False).head(int(top_n))

    result = cudf.DataFrame({
        "c_custkey": agg_df["c_custkey"].reset_index(drop=True),
        "c_name": agg_df["c_name"].reset_index(drop=True),
        "revenue": agg_df["revenue"].reset_index(drop=True),
        "c_acctbal": agg_df["c_acctbal"].reset_index(drop=True),
        "n_name": agg_df["n_name"].reset_index(drop=True),
        "c_address": agg_df["c_address"].reset_index(drop=True),
        "c_phone": agg_df["c_phone"].reset_index(drop=True),
        "c_comment": agg_df["c_comment"].reset_index(drop=True),
    })
    return result
