import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>

#define BLOCK_SIZE 1024

__global__ void q15_filter_aggregate_kernel(
    const int64_t* __restrict__ l_suppkey,
    const double* __restrict__ l_extendedprice,
    const double* __restrict__ l_discount,
    const int32_t* __restrict__ l_shipdate_days,
    int32_t date_lo,
    int32_t date_hi,
    int64_t* __restrict__ out_suppkey,
    double* __restrict__ out_revenue,
    int32_t* __restrict__ out_count,
    int64_t n_elements
) {
    int64_t idx = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (idx < n_elements) {
        int32_t sd = l_shipdate_days[idx];
        if (sd >= date_lo && sd < date_hi) {
            int64_t suppkey = l_suppkey[idx];
            double revenue = l_extendedprice[idx] * (1.0 - l_discount[idx]);
            int out_pos = atomicAdd(out_count, 1);
            out_suppkey[out_pos] = suppkey;
            out_revenue[out_pos] = revenue;
        }
    }
}

void q15_filter_and_pack(
    torch::Tensor l_suppkey,
    torch::Tensor l_extendedprice,
    torch::Tensor l_discount,
    torch::Tensor l_shipdate_days,
    int32_t date_lo,
    int32_t date_hi,
    torch::Tensor out_suppkey,
    torch::Tensor out_revenue,
    torch::Tensor out_count
) {
    TORCH_CHECK(l_suppkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(l_extendedprice.scalar_type() == torch::kFloat64);
    TORCH_CHECK(l_discount.scalar_type() == torch::kFloat64);
    TORCH_CHECK(l_shipdate_days.scalar_type() == torch::kInt32);
    TORCH_CHECK(l_suppkey.is_cuda());
    TORCH_CHECK(out_suppkey.is_cuda());
    
    l_suppkey = l_suppkey.contiguous();
    l_extendedprice = l_extendedprice.contiguous();
    l_discount = l_discount.contiguous();
    l_shipdate_days = l_shipdate_days.contiguous();
    
    int64_t n = l_suppkey.numel();
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    q15_filter_aggregate_kernel<<<blocks, BLOCK_SIZE>>>(
        l_suppkey.data_ptr<int64_t>(),
        l_extendedprice.data_ptr<double>(),
        l_discount.data_ptr<double>(),
        l_shipdate_days.data_ptr<int32_t>(),
        date_lo,
        date_hi,
        out_suppkey.data_ptr<int64_t>(),
        out_revenue.data_ptr<double>(),
        out_count.data_ptr<int32_t>(),
        n
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q15_filter_and_pack", &q15_filter_and_pack, "TPC-H Q15 filter and pack (CUDA)");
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
    Core query logic: filter lineitem by shipdate window, aggregate revenue per supplier,
    find max revenue, select top suppliers, return in s_suppkey order.
    
    Uses CUDA kernel for filter + pack to reduce HBM bandwidth and intermediate temporaries.
    Then uses torch operations for grouping and final selection.
    """
    n_lineitem = l_suppkey.numel()
    
    # Allocate output tensors for filter+pack kernel
    # Upper bound: all rows could pass filter
    out_suppkey = torch.empty(n_lineitem, dtype=torch.int64, device=l_suppkey.device)
    out_revenue = torch.empty(n_lineitem, dtype=torch.float64, device=l_extendedprice.device)
    out_count = torch.zeros(1, dtype=torch.int32, device=l_suppkey.device)
    
    # Launch CUDA kernel to filter and pack
    _EXT.q15_filter_and_pack(
        l_suppkey,
        l_extendedprice,
        l_discount,
        l_shipdate_days,
        shipdate_lo_days,
        shipdate_hi_days,
        out_suppkey,
        out_revenue,
        out_count,
    )
    
    # Get actual count
    actual_count = int(out_count.item())
    if actual_count == 0:
        # No matching rows
        return (
            torch.empty(0, dtype=torch.int64, device=s_suppkey.device),
            torch.empty(0, dtype=torch.int64, device=s_suppkey.device),
            torch.empty(0, dtype=torch.float64, device=l_extendedprice.device),
        )
    
    # Trim to actual count
    suppkey_f = out_suppkey[:actual_count]
    revenue_f = out_revenue[:actual_count]
    
    # Group-by supplier_no using torch operations
    # We need to aggregate revenue per suppkey, then find max
    
    # Sort lineitem suppkeys for searchsorted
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
    
    # Mark suppliers that had revenue entries
    present = torch.zeros(n_sup, dtype=torch.bool, device=s_suppkey.device)
    present_sorted = torch.zeros(n_sup, dtype=torch.bool, device=s_suppkey.device)
    present_sorted.scatter_(0, pos, torch.ones_like(pos, dtype=torch.bool))
    present[sort_idx] = present_sorted
    
    # Max revenue over present suppliers
    if not present.any():
        return (
            torch.empty(0, dtype=torch.int64, device=s_suppkey.device),
            torch.empty(0, dtype=torch.int64, device=s_suppkey.device),
            torch.empty(0, dtype=torch.float64, device=l_extendedprice.device),
        )
    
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
    Uses CUDA kernel for fused filter+pack of lineitem (reduces HBM traffic and temporaries),
    then torch operations for grouping and final selection.
    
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
