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

// Fused kernel: filter lineitem by shipdate window, project revenue = price * (1-discount),
// find matching supplier via binary search on sorted s_suppkey, then scatter-add revenue
// to per-supplier accumulator. After kernel, host does post-processing.
__global__ void q15_filter_agg(
    const double* __restrict__ price_ptr,
    const double* __restrict__ discount_ptr,
    const int32_t* __restrict__ shipdate_ptr,
    const int64_t* __restrict__ l_suppkey_ptr,
    const int64_t* __restrict__ sorted_supplier_ptr,
    int32_t date_lo,
    int32_t date_hi,
    int64_t n_elements,
    int64_t n_suppliers,
    double* __restrict__ out_totals,
    bool* __restrict__ out_present
) {
    __shared__ double block_rev[BLOCK_SIZE];
    __shared__ int64_t block_pos[BLOCK_SIZE];
    
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    double my_rev = 0.0;
    int64_t my_pos = -1;
    
    if (idx < n_elements) {
        int32_t sd = shipdate_ptr[idx];
        bool date_ok = (sd >= date_lo) && (sd < date_hi);
        if (date_ok) {
            double price_v = price_ptr[idx];
            double disc_v = discount_ptr[idx];
            my_rev = price_v * (1.0 - disc_v);
            
            // Binary search in sorted supplier keys
            int64_t target = l_suppkey_ptr[idx];
            const int64_t* lo = sorted_supplier_ptr;
            const int64_t* hi = sorted_supplier_ptr + n_suppliers;
            while (lo < hi) {
                const int64_t* mid = lo + ((hi - lo) >> 1);
                if (*mid < target) lo = mid + 1;
                else hi = mid;
            }
            if (lo < sorted_supplier_ptr + n_suppliers && *lo == target) {
                my_pos = lo - sorted_supplier_ptr;
            } else {
                my_rev = 0.0;
            }
        }
    }
    
    block_rev[threadIdx.x] = my_rev;
    block_pos[threadIdx.x] = my_pos;
    __syncthreads();
    
    // Warp-level reduction: each warp leader does atomicAdd for its position
    int warp_id = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    
    // Warp shuffle to find unique contributions
    for (int offset = 16; offset > 0; offset >>= 1) {
        int64_t other_pos = __shfl_xor_sync(0xffffffff, my_pos, offset);
        double other_rev = __shfl_xor_sync(0xffffffff, my_rev, offset);
        if (other_pos == my_pos && other_pos >= 0 && other_rev > 0) {
            my_rev += other_rev;
        }
    }
    
    // Only lane 0 of each warp does atomic operations
    if (lane == 0 && my_pos >= 0 && my_rev > 0.0) {
        atomicAdd(&out_totals[my_pos], my_rev);
        // Set present flag (store 1 as byte)
        unsigned char* present_bytes = reinterpret_cast<unsigned char*>(out_present);
        present_bytes[my_pos] = 1;
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q15_filter_agg_launcher", [](
        torch::Tensor price,
        torch::Tensor discount,
        torch::Tensor shipdate_days,
        torch::Tensor l_suppkey,
        torch::Tensor sorted_supplier,
        int32_t date_lo,
        int32_t date_hi,
        torch::Tensor out_totals,
        torch::Tensor out_present
    ) {
        TORCH_CHECK(price.scalar_type() == torch::kFloat64);
        TORCH_CHECK(discount.scalar_type() == torch::kFloat64);
        TORCH_CHECK(shipdate_days.scalar_type() == torch::kInt32);
        TORCH_CHECK(l_suppkey.scalar_type() == torch::kInt64);
        TORCH_CHECK(sorted_supplier.scalar_type() == torch::kInt64);
        
        int64_t n = price.numel();
        int64_t n_sup = sorted_supplier.numel();
        
        int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
        q15_filter_agg<<<blocks, BLOCK_SIZE>>>(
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
            out_present.data_ptr<bool>()
        );
    }, "TPC-H Q15 filter and aggregate kernel");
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

def _query_core(
    l_suppkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    s_suppkey: torch.Tensor,
    sorted_supplier: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Core TPC-H Q15 logic using fused CUDA kernel for filter+agg, then PyTorch for post-processing.
    Returns (selected_supplier_indices, selected_supplier_keys, selected_revenues).
    """
    n_suppliers = len(s_suppkey)
    out_totals = torch.zeros(n_suppliers, dtype=torch.float64, device="cuda")
    out_present = torch.zeros(n_suppliers, dtype=torch.bool, device="cuda")
    
    _EXT.q15_filter_agg_launcher(
        l_extendedprice,
        l_discount,
        l_shipdate_days,
        l_suppkey,
        sorted_supplier,
        shipdate_lo_days,
        shipdate_hi_days,
        out_totals,
        out_present
    )
    
    # Find max revenue among present suppliers
    present_totals = out_totals[out_present]
    if present_totals.numel() == 0:
        return torch.empty(0, dtype=torch.int64, device="cuda"), \
               torch.empty(0, dtype=torch.int64, device="cuda"), \
               torch.empty(0, dtype=torch.float64, device="cuda")
    
    max_rev = present_totals.max()
    
    # Select suppliers with max revenue
    sel_mask = out_present & (out_totals == max_rev)
    sel_idx = torch.nonzero(sel_mask, as_tuple=False).squeeze(1)
    
    # Order by s_suppkey
    sel_keys = s_suppkey[sel_idx]
    order = torch.argsort(sel_keys)
    sel_idx = sel_idx[order]
    
    return sel_idx, s_suppkey[sel_idx], out_totals[sel_idx]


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
      Uses a fused CUDA kernel for the filter/project/group-by hot path, then PyTorch for
      post-processing (max + selection). cuDF handles string column retrieval.
    Params:
      tables: dict of cudf DataFrames (keys: 'lineitem', 'supplier')
      shipdate_lo: inclusive lower bound date for filtering lineitem
      shipdate_hi: exclusive upper bound date for filtering lineitem
    """
    df_lineitem = tables["lineitem"]
    df_supplier = tables["supplier"]
    
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)
    
    # Convert to GPU tensors
    l_suppkey = torch.as_tensor(df_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64).cuda()
    l_price = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64).cuda()
    l_discount = torch.as_tensor(df_lineitem["l_discount"].to_cupy(), dtype=torch.float64).cuda()
    l_shipdate_days = torch.as_tensor(
        ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy(),
        dtype=torch.int32
    ).cuda()
    
    s_suppkey = torch.as_tensor(df_supplier["s_suppkey"].to_cupy(), dtype=torch.int64).cuda()
    
    # Sort supplier keys for binary search in CUDA kernel
    sorted_supplier, _ = torch.sort(s_suppkey)
    
    sel_idx_t, sel_keys_t, sel_rev_t = _query_core(
        l_suppkey, l_price, l_discount, l_shipdate_days,
        s_suppkey, sorted_supplier,
        shipdate_lo_days, shipdate_hi_days,
    )
    
    # Use indices to gather string/phone columns from cuDF supplier table
    sel_idx_cpu = sel_idx_t.cpu()
    if len(sel_idx_cpu) == 0:
        return cudf.DataFrame({
            "s_suppkey": cudf.Series([], dtype="int64"),
            "s_name": cudf.Series([], dtype="object"),
            "s_address": cudf.Series([], dtype="object"),
            "s_phone": cudf.Series([], dtype="object"),
            "total_revenue": cudf.Series([], dtype="float64"),
        })
    
    sel_idx_series = cudf.Series(sel_idx_cpu.numpy())
    supplier_sel = df_supplier.iloc[sel_idx_series].reset_index(drop=True)
    
    return cudf.DataFrame({
        "s_suppkey": supplier_sel["s_suppkey"],
        "s_name": supplier_sel["s_name"],
        "s_address": supplier_sel["s_address"],
        "s_phone": supplier_sel["s_phone"],
        "total_revenue": cudf.Series(sel_rev_t.cpu().numpy()),
    })
