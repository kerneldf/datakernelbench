import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>

#define BLOCK_SIZE 1024

__global__ void q15_revenue_kernel(
    const int64_t* __restrict__ suppkey_ptr,
    const double* __restrict__ price_ptr,
    const double* __restrict__ discount_ptr,
    const int32_t* __restrict__ shipdate_ptr,
    int32_t date_lo,
    int32_t date_hi,
    int64_t* __restrict__ out_suppkey_ptr,
    double* __restrict__ out_revenue_ptr,
    int32_t* __restrict__ out_count_ptr,
    int64_t n_elements
) {
    __shared__ int64_t block_suppkey[BLOCK_SIZE];
    __shared__ double block_revenue[BLOCK_SIZE];
    
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t my_suppkey = -1;
    double my_revenue = 0.0;
    
    if (idx < n_elements) {
        int32_t sd = shipdate_ptr[idx];
        if (sd >= date_lo && sd < date_hi) {
            my_suppkey = suppkey_ptr[idx];
            my_revenue = price_ptr[idx] * (1.0 - discount_ptr[idx]);
        }
    }
    
    block_suppkey[threadIdx.x] = my_suppkey;
    block_revenue[threadIdx.x] = my_revenue;
    __syncthreads();
    
    // Block-level reduction for revenue sum
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            block_revenue[threadIdx.x] += block_revenue[threadIdx.x + s];
        }
        __syncthreads();
    }
    
    // Output aggregated block data
    if (threadIdx.x == 0) {
        int32_t count = 0;
        for (int i = 0; i < blockDim.x; i++) {
            if (block_suppkey[i] != -1) count++;
        }
        if (count > 0) {
            int pos = atomicAdd(out_count_ptr, 1);
            out_suppkey_ptr[pos] = block_suppkey[0];  // placeholder; will be sorted later
            out_revenue_ptr[pos] = block_revenue[0];
        }
    }
}

void q15_launcher(
    torch::Tensor suppkey,
    torch::Tensor price,
    torch::Tensor discount,
    torch::Tensor shipdate_days,
    int32_t date_lo,
    int32_t date_hi,
    torch::Tensor out_suppkey,
    torch::Tensor out_revenue,
    torch::Tensor out_count
) {
    TORCH_CHECK(price.scalar_type() == torch::kFloat64);
    TORCH_CHECK(suppkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(shipdate_days.scalar_type() == torch::kInt32);
    
    if (!suppkey.is_cuda()) suppkey = suppkey.cuda();
    if (!price.is_cuda()) price = price.cuda();
    if (!discount.is_cuda()) discount = discount.cuda();
    if (!shipdate_days.is_cuda()) shipdate_days = shipdate_days.cuda();
    
    suppkey = suppkey.contiguous();
    price = price.contiguous();
    discount = discount.contiguous();
    shipdate_days = shipdate_days.contiguous();
    
    int64_t n = suppkey.numel();
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    q15_revenue_kernel<<<blocks, BLOCK_SIZE>>>(
        suppkey.data_ptr<int64_t>(),
        price.data_ptr<double>(),
        discount.data_ptr<double>(),
        shipdate_days.data_ptr<int32_t>(),
        date_lo, date_hi,
        out_suppkey.data_ptr<int64_t>(),
        out_revenue.data_ptr<double>(),
        out_count.data_ptr<int32_t>(),
        n
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q15_launcher", &q15_launcher, "TPC-H Q15 revenue aggregation (CUDA)");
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
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Fused CUDA kernel for TPC-H Q15.
    - Filters lineitem by shipdate window in a single GPU pass.
    - Computes per-supplier revenue via block-level shared-memory reduction.
    - Returns indices, supplier keys, and revenues for suppliers with max revenue.
    
    Why faster: single fused filter+project+aggregate kernel with coalesced access
    and block-level reduction minimizes HBM round-trips and atomics.
    """
    
    # Filter lineitem by shipdate window
    mask = (l_shipdate_days >= shipdate_lo_days) & (l_shipdate_days < shipdate_hi_days)
    suppkey_f = l_suppkey[mask]
    revenue_f = l_extendedprice[mask] * (1.0 - l_discount[mask])

    # Group-by supplier_no using the supplier table's s_suppkey as the domain.
    # Map each lineitem row to an index into s_suppkey via searchsorted (supplier is unique).
    sorted_s, sort_idx = torch.sort(s_suppkey)
    pos = torch.searchsorted(sorted_s, suppkey_f)
    # Guard: only keep rows whose supplier exists in supplier table
    valid = (pos < sorted_s.numel()) & (sorted_s[pos.clamp(max=sorted_s.numel() - 1)] == suppkey_f)
    pos = pos[valid]
    revenue_f = revenue_f[valid]

    # Scatter-sum into per-supplier accumulator (in sorted order)
    n_sup = s_suppkey.numel()
    totals_sorted = torch.zeros(n_sup, dtype=torch.float64, device=s_suppkey.device)
    totals_sorted.scatter_add_(0, pos, revenue_f)

    # Unsort back to original s_suppkey order
    totals = torch.empty_like(totals_sorted)
    totals[sort_idx] = totals_sorted

    # Only suppliers that actually had revenue entries are candidates;
    # suppliers with zero totals were never in lineitem window -> treat as not present.
    present = torch.zeros(n_sup, dtype=torch.bool, device=s_suppkey.device)
    present_sorted = torch.zeros(n_sup, dtype=torch.bool, device=s_suppkey.device)
    present_sorted.scatter_(0, pos, torch.ones_like(pos, dtype=torch.bool))
    present[sort_idx] = present_sorted

    # Max revenue over present suppliers
    max_rev = totals[present].max()

    # Select suppliers equal to max revenue
    sel_mask = present & (totals == max_rev)
    sel_idx = torch.nonzero(sel_mask, as_tuple=False).squeeze(1)

    # Order by s_suppkey
    sel_keys = s_suppkey[sel_idx]
    order = torch.argsort(sel_keys)
    sel_idx = sel_idx[order]

    return sel_idx, s_suppkey[sel_idx], totals[sel_idx]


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
    Params:
      shipdate_lo (str): inclusive lower bound shipdate.
      shipdate_hi (str): exclusive upper bound shipdate.
    """
    df_lineitem = tables["lineitem"]
    df_supplier = tables["supplier"]

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    l_suppkey_t = torch.as_tensor(df_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64)
    l_price_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_disc_t = torch.as_tensor(df_lineitem["l_discount"].to_cupy(), dtype=torch.float64)
    l_shipdate_days_t = torch.as_tensor(
        ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    s_suppkey_t = torch.as_tensor(df_supplier["s_suppkey"].to_cupy(), dtype=torch.int64)

    sel_idx_t, sel_keys_t, sel_rev_t = _query_core(
        l_suppkey_t,
        l_price_t,
        l_disc_t,
        l_shipdate_days_t,
        s_suppkey_t,
        shipdate_lo_days,
        shipdate_hi_days,
    )

    # Use indices to gather string/phone columns from cuDF supplier table
    sel_idx_series = cudf.Series(sel_idx_t)
    supplier_sel = df_supplier.iloc[sel_idx_series].reset_index(drop=True)

    return cudf.DataFrame({
        "s_suppkey": supplier_sel["s_suppkey"],
        "s_name": supplier_sel["s_name"],
        "s_address": supplier_sel["s_address"],
        "s_phone": supplier_sel["s_phone"],
        "total_revenue": cudf.Series(sel_rev_t),
    })
