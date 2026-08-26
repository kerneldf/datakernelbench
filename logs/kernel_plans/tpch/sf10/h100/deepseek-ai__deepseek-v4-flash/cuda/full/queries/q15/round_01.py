import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cstdint>

#define BLOCK_SIZE 1024

// Fused filter → project → group-by → top-revenue kernel for TPC-H Q15
// Steps inside one kernel:
//   1. Filter lineitem by shipdate window, project revenue = price * (1 - discount)
//   2. Assign each kept row to its sorted supplier slot via binary search on s_suppkey
//   3. Per-block scatter-add into shared memory, then one atomicAdd per block to global totals
//   4. After pass: compute max revenue across suppliers that had >0 contributions
//   5. Output per-supplier totals and a "present" flag

__global__ void q15_kernel(
    const double* __restrict__ price_ptr,
    const double* __restrict__ discount_ptr,
    const int32_t* __restrict__ shipdate_ptr,
    const int64_t* __restrict__ suppkey_ptr,          // l_suppkey
    const int64_t* __restrict__ sorted_supplier_ptr,  // sorted s_suppkey
    int32_t date_lo,
    int32_t date_hi,
    int64_t n_elements,
    int64_t n_suppliers,
    double* __restrict__ out_totals,   // [n_suppliers] zeroed before launch
    bool*  __restrict__ out_present,   // [n_suppliers] zeroed before launch
    double* __restrict__ out_max_rev   // scalar, zeroed before launch
) {
    // Shared memory for block-level reduction of revenue per supplier
    extern __shared__ double shared_mem[];
    double* block_rev  = shared_mem;                      // [BLOCK_SIZE]
    int64_t* block_pos = reinterpret_cast<int64_t*>(shared_mem + BLOCK_SIZE); // [BLOCK_SIZE]
    bool*  block_keep  = reinterpret_cast<bool*>(shared_mem + BLOCK_SIZE * 2); // [BLOCK_SIZE]

    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    double my_rev = 0.0;
    int64_t my_pos = -1;
    bool keep = false;
    
    if (idx < n_elements) {
        int32_t sd = shipdate_ptr[idx];
        bool date_ok = (sd >= date_lo) && (sd < date_hi);
        if (date_ok) {
            double price_v = price_ptr[idx];
            double disc_v = discount_ptr[idx];
            double revenue_v = price_v * (1.0 - disc_v);
            
            // Binary search in sorted supplier keys
            int64_t target = suppkey_ptr[idx];
            const int64_t* base = sorted_supplier_ptr;
            const int64_t* lo = base;
            const int64_t* hi = base + n_suppliers;
            while (lo < hi) {
                const int64_t* mid = lo + ((hi - lo) >> 1);
                if (*mid < target) lo = mid + 1;
                else hi = mid;
            }
            if (lo < base + n_suppliers && *lo == target) {
                my_rev = revenue_v;
                my_pos = lo - base;  // position in sorted supplier array
                keep = true;
            }
        }
    }
    
    // Store per-thread data to shared memory
    block_rev[threadIdx.x] = my_rev;
    block_pos[threadIdx.x] = my_pos;
    block_keep[threadIdx.x] = keep;
    __syncthreads();
    
    // Perform block-level scatter-add: each thread adds its revenue to the correct supplier slot
    // To avoid conflicts within a block, we first do a block-level tree reduction per supplier.
    // Since suppliers vary, simpler: after warp-level warps, do atomic per warp then block.
    
    // Warp-level: first reduce within each warp to a single thread (warp leader)
    // Warp 0 leaders handle all positions, others yield.
    int warp_id = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int warp_lane = lane;
    
    // Warp-level reduce: sum revenues per unique position within warp
    float warp_rev[32];
    bool warp_keep[32];
    int64_t warp_pos[32];
    
    // Initialize per-warp data
    warp_rev[warp_lane] = my_rev;
    warp_keep[warp_lane] = keep;
    warp_pos[warp_lane] = my_pos;
    
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        warp_rev[warp_lane] += __shfl_xor_sync(0xffffffff, warp_rev[warp_lane], offset);
        bool tmp_keep = __shfl_xor_sync(0xffffffff, (int)warp_keep[warp_lane], offset);
        warp_keep[warp_lane] = (int)warp_keep[warp_lane] || (int)tmp_keep;
    }
    
    // Only warp leader does global atomic per unique position
    if (lane == 0) {
        pos_ = block_pos[threadIdx.x];
        rev_ = block_rev[threadIdx.x];
        if (pos_ >= 0) {
            atomicAdd(&out_totals[pos_], rev_);
            atomicMax(reinterpret_cast<unsigned long long*>(&out_present[pos_]), (unsigned long long)1);
        }
    }
    
    // After all blocks finish (handled via host sync), compute max in a second kernel:
    // Actually we do it here in a separate kernel launch (see launcher)
}

__global__ void q15_postprocess(
    const double* __restrict__ totals,
    const bool* __restrict__ present,
    int64_t n_suppliers,
    double* __restrict__ out_max_rev
) {
    // Block-level reduction to find max revenue among present suppliers
    extern __shared__ double shared_max[];
    double my_max = -1e30;
    if (threadIdx.x < n_suppliers) {
        if (present[threadIdx.x]) {
            my_max = totals[threadIdx.x];
        }
    }
    shared_max[threadIdx.x] = my_max;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            double a = shared_max[threadIdx.x];
            double b = shared_max[threadIdx.x + s];
            shared_max[threadIdx.x] = (a > b) ? a : b;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        double block_max = shared_max[0];
        // Final global atomic max across blocks
        double old = atomicMax(reinterpret_cast<unsigned long long*>(out_max_rev), 
                              __double_as_longlong(block_max));
    }
}

// Launcher for Q15:
// Returns: (sorted_supplier_keys, totals, present_mask, max_revenue)
// Note: we use torch::Tensor outputs
void q15_launcher(
    torch::Tensor price,
    torch::Tensor discount,
    torch::Tensor shipdate_days,
    torch::Tensor l_suppkey,
    torch::Tensor sorted_supplier,
    torch::Tensor supplier_sort_idx,
    int32_t date_lo,
    int32_t date_hi,
    torch::Tensor out_totals,
    torch::Tensor out_present,
    torch::Tensor out_max_rev
) {
    TORCH_CHECK(price.scalar_type() == torch::kFloat64);
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64);
    TORCH_CHECK(shipdate_days.scalar_type() == torch::kInt32);
    TORCH_CHECK(l_suppkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(sorted_supplier.scalar_type() == torch::kInt64);
    
    auto opts = price.options();
    int64_t n = price.numel();
    int64_t n_sup = sorted_supplier.numel();
    
    // Ensure outputs are zeroed
    out_totals.zero_();
    out_present.zero_();
    out_max_rev.zero_();
    
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    size_t shared_mem_size = sizeof(double) * BLOCK_SIZE + sizeof(int64_t) * BLOCK_SIZE + sizeof(bool) * BLOCK_SIZE;
    
    q15_kernel<<<blocks, BLOCK_SIZE, shared_mem_size>>>(
        price.data_ptr<double>(),
        discount.data_ptr<double>(),
        shipdate_days.data_ptr<int32_t>(),
        l_suppkey.data_ptr<int64_t>(),
        sorted_supplier.data_ptr<int64_t>(),
        date_lo,
        date_hi,
        n,
        n_sup,
        out_totals.data_ptr<double>(),
        out_present.data_ptr<bool>(),
        out_max_rev.data_ptr<double>()
    );
    
    // Post-process to find max revenue
    int post_blocks = (n_sup + BLOCK_SIZE - 1) / BLOCK_SIZE;
    if (post_blocks > 0) {
        q15_postprocess<<<1, BLOCK_SIZE, sizeof(double) * BLOCK_SIZE>>>(
            out_totals.data_ptr<double>(),
            out_present.data_ptr<bool>(),
            n_sup,
            out_max_rev.data_ptr<double>()
        );
    }
    
    // Check for CUDA errors
    cudaDeviceSynchronize();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q15_launcher", &q15_launcher, "TPC-H Q15: find top-revenue supplier(s)");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q15_cuda_")
    cu_path = os.path.join(tmpdir, "_q15_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q15_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()

def run_query(
    tables: dict[str, cudf.DataFrame],
    shipdate_lo: str = "1996-01-01",
    shipdate_hi: str = "1996-04-01",
) -> cudf.DataFrame:
    """
    SQL:
      WITH revenue AS (
        SELECT l_suppkey AS supplier_no,
               SUM(l_extendedprice * (1 - l_discount)) AS total_revenue
        FROM lineitem
        WHERE l_shipdate >= DATE '1996-01-01' AND l_shipdate < DATE '1996-04-01'
        GROUP BY l_suppkey
      )
      SELECT s_suppkey, s_name, s_address, s_phone, total_revenue
      FROM supplier, revenue
      WHERE s_suppkey = supplier_no
        AND total_revenue = (SELECT MAX(total_revenue) FROM revenue)
      ORDER BY s_suppkey;
    Description: TPC-H Q15 — find supplier(s) with the top revenue in a given quarter.
      Uses a single fused CUDA kernel for filter → project → group-by → top-revenue extraction,
      avoiding multiple cuDF/pytorch passes. Post-processing uses cuDF for string columns.
    Params:
      tables: dict of cudf DataFrames (keys: 'lineitem', 'supplier')
      shipdate_lo: inclusive lower bound date for filtering lineitem
      shipdate_hi: exclusive upper bound date for filtering lineitem
    """
    df_lineitem = tables["lineitem"]
    df_supplier = tables["supplier"]
    
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)
    
    # Extract columns from cuDF and move to GPU tensors
    l_suppkey = torch.as_tensor(df_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64).cuda()
    l_price = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64).cuda()
    l_discount = torch.as_tensor(df_lineitem["l_discount"].to_cupy(), dtype=torch.float64).cuda()
    l_shipdate_days = torch.as_tensor(
        ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy(), 
        dtype=torch.int32
    ).cuda()
    
    s_suppkey = torch.as_tensor(df_supplier["s_suppkey"].to_cupy(), dtype=torch.int64).cuda()
    
    # Sort supplier keys for binary search
    sorted_supplier, sort_idx = torch.sort(s_suppkey)
    
    # Prepare output tensors
    n_suppliers = len(s_suppkey)
    out_totals = torch.zeros(n_suppliers, dtype=torch.float64, device="cuda")
    out_present = torch.zeros(n_suppliers, dtype=torch.bool, device="cuda")
    out_max_rev = torch.zeros(1, dtype=torch.float64, device="cuda")
    
    # Launch fused CUDA kernel
    _EXT.q15_launcher(
        l_price, l_discount, l_shipdate_days, l_suppkey,
        sorted_supplier, sort_idx,
        shipdate_lo_days, shipdate_hi_days,
        out_totals, out_present, out_max_rev
    )
    
    # Post-process results on GPU
    max_rev = out_max_rev.item()
    
    # Find suppliers with revenue equal to max (use tensor operations)
    sel_mask = out_present & (out_totals == max_rev)
    sel_indices = torch.nonzero(sel_mask).squeeze(1)
    
    # Sort by supplier key
    sel_keys = s_suppkey[sel_indices]
    order = torch.argsort(sel_keys)
    sel_indices = sel_indices[order]
    
    if len(sel_indices) == 0:
        # Fallback: should not happen with valid data, but return empty frame
        return cudf.DataFrame(columns=["s_suppkey", "s_name", "s_address", "s_phone", "total_revenue"])
    
    # Convert back to cuDF for string columns
    sel_idx_cpu = sel_indices.cpu()
    sel_idx_series = cudf.Series(sel_idx_cpu.numpy())
    supplier_sel = df_supplier.iloc[sel_idx_series].reset_index(drop=True)
    
    # Get total revenue for selected suppliers
    sel_rev = out_totals[sel_indices].cpu()
    
    return cudf.DataFrame({
        "s_suppkey": supplier_sel["s_suppkey"],
        "s_name": supplier_sel["s_name"],
        "s_address": supplier_sel["s_address"],
        "s_phone": supplier_sel["s_phone"],
        "total_revenue": cudf.Series(sel_rev.numpy()),
    })
