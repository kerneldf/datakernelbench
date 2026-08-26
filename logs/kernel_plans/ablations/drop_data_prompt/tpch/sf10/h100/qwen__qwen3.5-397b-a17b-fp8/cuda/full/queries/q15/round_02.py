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

#define BLOCK_SIZE 1024

// Device binary search to find supplier index in sorted supplier keys
__device__ int binary_search(const int64_t* sorted_keys, int64_t key, int n_keys) {
    int lo = 0, hi = n_keys;
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        if (sorted_keys[mid] < key) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

__global__ void q15_kernel(
    const int64_t* __restrict__ l_suppkey_ptr,
    const double* __restrict__ l_price_ptr,
    const double* __restrict__ l_discount_ptr,
    const int32_t* __restrict__ l_shipdate_ptr,
    const int64_t* __restrict__ sorted_s_suppkey_ptr,
    int32_t date_lo,
    int32_t date_hi,
    int64_t n_suppliers,
    double* __restrict__ revenue_ptr,
    unsigned int* __restrict__ present_ptr,
    int64_t n_elements
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n_elements) {
        int32_t shipdate = l_shipdate_ptr[idx];
        
        // Filter by date window
        if (shipdate >= date_lo && shipdate < date_hi) {
            int64_t suppkey = l_suppkey_ptr[idx];
            double price = l_price_ptr[idx];
            double discount = l_discount_ptr[idx];
            
            // Compute revenue
            double rev = price * (1.0 - discount);
            
            // Binary search to find supplier index in sorted table
            int sup_idx = binary_search(sorted_s_suppkey_ptr, suppkey, n_suppliers);
            
            // Validate supplier exists
            if (sup_idx < n_suppliers && sorted_s_suppkey_ptr[sup_idx] == suppkey) {
                // Atomic add revenue to supplier bucket
                atomicAdd(&revenue_ptr[sup_idx], rev);
                // Mark supplier as present using atomicOr on unsigned int
                atomicOr(&present_ptr[sup_idx], 1u);
            }
        }
    }
}

std::vector<torch::Tensor> q15_launcher(
    torch::Tensor l_suppkey,
    torch::Tensor l_price,
    torch::Tensor l_discount,
    torch::Tensor l_shipdate,
    torch::Tensor sorted_s_suppkey,
    int32_t date_lo,
    int32_t date_hi,
    int64_t n_suppliers
) {
    // Ensure tensors are on CUDA and contiguous
    TORCH_CHECK(l_suppkey.scalar_type() == torch::kInt64, "l_suppkey must be int64");
    TORCH_CHECK(l_price.scalar_type() == torch::kFloat64, "l_price must be float64");
    TORCH_CHECK(l_discount.scalar_type() == torch::kFloat64, "l_discount must be float64");
    TORCH_CHECK(l_shipdate.scalar_type() == torch::kInt32, "l_shipdate must be int32");
    TORCH_CHECK(sorted_s_suppkey.scalar_type() == torch::kInt64, "sorted_s_suppkey must be int64");
    
    if (!l_suppkey.is_cuda()) l_suppkey = l_suppkey.cuda();
    if (!l_price.is_cuda()) l_price = l_price.cuda();
    if (!l_discount.is_cuda()) l_discount = l_discount.cuda();
    if (!l_shipdate.is_cuda()) l_shipdate = l_shipdate.cuda();
    if (!sorted_s_suppkey.is_cuda()) sorted_s_suppkey = sorted_s_suppkey.cuda();
    
    l_suppkey = l_suppkey.contiguous();
    l_price = l_price.contiguous();
    l_discount = l_discount.contiguous();
    l_shipdate = l_shipdate.contiguous();
    sorted_s_suppkey = sorted_s_suppkey.contiguous();
    
    int64_t n_elements = l_suppkey.numel();
    int blocks = (n_elements + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    // Allocate output tensors
    auto revenue = torch::zeros({n_suppliers}, torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCUDA));
    auto present = torch::zeros({n_suppliers}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
    
    // Launch kernel
    q15_kernel<<<blocks, BLOCK_SIZE>>>(
        l_suppkey.data_ptr<int64_t>(),
        l_price.data_ptr<double>(),
        l_discount.data_ptr<double>(),
        l_shipdate.data_ptr<int32_t>(),
        sorted_s_suppkey.data_ptr<int64_t>(),
        date_lo,
        date_hi,
        n_suppliers,
        revenue.data_ptr<double>(),
        present.data_ptr<unsigned int>(),
        n_elements
    );
    
    // Check for launch errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(err));
    }
    
    // Sync to ensure completion
    cudaDeviceSynchronize();
    
    return {revenue, present};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q15_launcher", &q15_launcher, "TPC-H Q15 fused filter+aggregate kernel");
}
'''

def _load_cuda():
    """Load CUDA extension at import time. Writes _CUDA_SOURCE to temp file and compiles."""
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
        extra_cuda_cflags=["-O3", "-arch=sm_90"],  # H100 = sm_90
        with_cuda=True,
        build_directory=build_dir,
    )

# Compile CUDA extension once at module import
_EXT = _load_cuda()


def _query_core(
    l_suppkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    s_suppkey: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Fused CUDA kernel for TPC-H Q15 hot path.
    
    GPU (CUDA): Single fused kernel performs:
      1. Filter lineitem by shipdate window
      2. Compute revenue = price * (1 - discount)
      3. Binary search to map suppkey → supplier table index
      4. Atomic scatter-add revenue per supplier
      5. Mark present suppliers (using atomicOr on uint32)
    
    PyTorch (host): Post-aggregation max finding, selection, sorting.
    
    Why faster: Fuses 4+ reference operations (filter, project, searchsorted, 
    scatter_add, present mask) into one memory-bound kernel pass. Reduces HBM 
    traffic and kernel launch overhead. Block coalescing ensures efficient 
    memory access patterns on H100.
    
    Returns:
        sel_idx: Indices into supplier table for max-revenue suppliers
        sel_keys: Their s_suppkey values
        sel_rev: Their total_revenue values
    """
    n_suppliers = s_suppkey.numel()
    
    # Sort supplier keys for binary search in kernel
    sorted_s, sort_idx = torch.sort(s_suppkey)
    
    # Ensure all tensors are contiguous and on CUDA
    l_suppkey = l_suppkey.contiguous().cuda()
    l_extendedprice = l_extendedprice.contiguous().cuda()
    l_discount = l_discount.contiguous().cuda()
    l_shipdate_days = l_shipdate_days.contiguous().cuda()
    sorted_s = sorted_s.contiguous().cuda()
    
    # Launch fused CUDA kernel
    revenue_t, present_t = _EXT.q15_launcher(
        l_suppkey,
        l_extendedprice,
        l_discount,
        l_shipdate_days,
        sorted_s,
        shipdate_lo_days,
        shipdate_hi_days,
        n_suppliers,
    )
    
    # Convert present from int32 to bool
    present = present_t.to(torch.bool)
    
    # Unsort revenue and present back to original supplier order
    revenue = torch.empty_like(revenue_t)
    revenue[sort_idx] = revenue_t
    
    present_unsorted = torch.empty_like(present)
    present_unsorted[sort_idx] = present
    
    # Find max revenue among present suppliers (match reference semantics)
    # Only consider suppliers that had lineitem entries in the window
    present_rev = revenue[present_unsorted]
    if present_rev.numel() == 0:
        # No suppliers in window - return empty
        return (
            torch.empty(0, dtype=torch.int64, device=s_suppkey.device),
            torch.empty(0, dtype=torch.int64, device=s_suppkey.device),
            torch.empty(0, dtype=torch.float64, device=s_suppkey.device),
        )
    
    max_rev = present_rev.max()
    
    # Select suppliers with max revenue
    sel_mask = present_unsorted & (revenue == max_rev)
    sel_idx = torch.nonzero(sel_mask, as_tuple=False).squeeze(1)
    
    # Order by s_suppkey
    if sel_idx.numel() > 0:
        sel_keys = s_suppkey[sel_idx]
        order = torch.argsort(sel_keys)
        sel_idx = sel_idx[order]
    
    return sel_idx, s_suppkey[sel_idx], revenue[sel_idx]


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
    
    Hot path (lineitem scan + revenue aggregation) runs in a **fused CUDA kernel**:
    - Single pass over lineitem columns (coalesced memory access)
    - Filter, revenue projection, supplier index mapping, and scatter-add fused
    - Block-level parallelism with atomic accumulation per supplier bucket
    - Reduces HBM traffic vs. reference's multiple tensor operations
    
    Post-aggregation (max finding, selection, string column gather) runs in PyTorch/cuDF
    since data is small after aggregation.
    
    Params:
      shipdate_lo (str): Inclusive lower bound shipdate (default "1996-01-01").
      shipdate_hi (str): Exclusive upper bound shipdate (default "1996-04-01").
    
    Returns:
      cudf.DataFrame with columns: s_suppkey, s_name, s_address, s_phone, total_revenue
    """
    df_lineitem = tables["lineitem"]
    df_supplier = tables["supplier"]

    # Convert date bounds to int32 epoch days (matches reference)
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # Prepare lineitem tensors (float64 for decimals, int32 for days)
    l_suppkey_t = torch.as_tensor(
        df_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64
    )
    l_price_t = torch.as_tensor(
        df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64
    )
    l_disc_t = torch.as_tensor(
        df_lineitem["l_discount"].to_cupy(), dtype=torch.float64
    )
    l_shipdate_days_t = torch.as_tensor(
        ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    
    # Prepare supplier tensor
    s_suppkey_t = torch.as_tensor(
        df_supplier["s_suppkey"].to_cupy(), dtype=torch.int64
    )

    # Run fused CUDA kernel + post-processing
    sel_idx_t, sel_keys_t, sel_rev_t = _query_core(
        l_suppkey_t,
        l_price_t,
        l_disc_t,
        l_shipdate_days_t,
        s_suppkey_t,
        shipdate_lo_days,
        shipdate_hi_days,
    )

    # Gather string/phone columns from cuDF supplier table using indices
    if sel_idx_t.numel() > 0:
        sel_idx_series = cudf.Series(sel_idx_t.cpu().numpy())
        supplier_sel = df_supplier.iloc[sel_idx_series].reset_index(drop=True)
    else:
        # Empty result - create empty DataFrame with correct schema
        supplier_sel = cudf.DataFrame({
            "s_suppkey": cudf.Series([], dtype="int64"),
            "s_name": cudf.Series([], dtype="object"),
            "s_address": cudf.Series([], dtype="object"),
            "s_phone": cudf.Series([], dtype="object"),
        })

    return cudf.DataFrame({
        "s_suppkey": supplier_sel["s_suppkey"],
        "s_name": supplier_sel["s_name"],
        "s_address": supplier_sel["s_address"],
        "s_phone": supplier_sel["s_phone"],
        "total_revenue": cudf.Series(sel_rev_t.cpu().numpy(), dtype="float64"),
    })
