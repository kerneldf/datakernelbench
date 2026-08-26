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
#include <cub/cub.cuh>
#include <stdint.h>

#define BLOCK_SIZE 1024

// Fused kernel: filter by shipdate, compute revenue = price*(1-discount),
// scatter-add into per-supplier accumulator using atomicAdd (double).
// Each thread handles one lineitem row.
__global__ void q15_filter_project_scatter(
    const int32_t* __restrict__ shipdate_ptr,   // epoch days
    const double*  __restrict__ price_ptr,
    const double*  __restrict__ discount_ptr,
    const int64_t* __restrict__ suppkey_ptr,    // l_suppkey
    int32_t date_lo,
    int32_t date_hi,
    double* __restrict__ revenue_out,           // per-supplier accumulator [n_sup]
    int8_t* __restrict__ present_out,           // per-supplier flag [n_sup]
    const int64_t* __restrict__ sup_sorted,     // sorted s_suppkey array [n_sup]
    int64_t n_sup,
    int64_t n_elements
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elements) return;

    int32_t sd = shipdate_ptr[idx];
    if (sd < date_lo || sd >= date_hi) return;

    double price    = price_ptr[idx];
    double discount = discount_ptr[idx];
    double rev      = price * (1.0 - discount);
    int64_t sk      = suppkey_ptr[idx];

    // Binary search for sk in sup_sorted
    int64_t lo = 0, hi = n_sup - 1, pos = n_sup;
    while (lo <= hi) {
        int64_t mid = (lo + hi) >> 1;
        int64_t v   = sup_sorted[mid];
        if (v == sk)      { pos = mid; break; }
        else if (v < sk)  { lo = mid + 1; }
        else              { hi = mid - 1; }
    }
    if (pos == n_sup) return;  // supplier not found

    atomicAdd(&revenue_out[pos], rev);
    present_out[pos] = 1;
}

// Kernel: compute max revenue over present suppliers.
// Uses one block with shared memory reduction.
__global__ void q15_find_max(
    const double* __restrict__ revenue,
    const int8_t* __restrict__ present,
    int64_t n_sup,
    double* __restrict__ max_out
) {
    __shared__ double sdata[BLOCK_SIZE];
    int tid = threadIdx.x;
    double my_max = -1e300;
    for (int64_t i = tid; i < n_sup; i += blockDim.x) {
        if (present[i] && revenue[i] > my_max)
            my_max = revenue[i];
    }
    sdata[tid] = my_max;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && sdata[tid + s] > sdata[tid])
            sdata[tid] = sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) *max_out = sdata[0];
}

// Launcher: performs filter+project+scatter, then find_max.
// Returns:
//   revenue_sorted: per-supplier revenue in sorted-suppkey order [n_sup]
//   present:        per-supplier presence flag [n_sup]
//   max_rev:        scalar maximum revenue
std::vector<torch::Tensor> q15_launcher(
    torch::Tensor shipdate_days,   // int32
    torch::Tensor price,           // float64
    torch::Tensor discount,        // float64
    torch::Tensor suppkey,         // int64 (lineitem)
    torch::Tensor sup_sorted,      // int64 sorted s_suppkey
    int32_t date_lo,
    int32_t date_hi
) {
    TORCH_CHECK(price.scalar_type()    == torch::kFloat64, "price must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(suppkey.scalar_type()  == torch::kInt64,   "suppkey must be int64");
    TORCH_CHECK(sup_sorted.scalar_type() == torch::kInt64, "sup_sorted must be int64");
    TORCH_CHECK(shipdate_days.scalar_type() == torch::kInt32, "shipdate must be int32");

    shipdate_days = shipdate_days.contiguous().cuda();
    price         = price.contiguous().cuda();
    discount      = discount.contiguous().cuda();
    suppkey       = suppkey.contiguous().cuda();
    sup_sorted    = sup_sorted.contiguous().cuda();

    int64_t n     = price.numel();
    int64_t n_sup = sup_sorted.numel();

    // Per-supplier revenue accumulators (in sorted order)
    auto opts_d = torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCUDA);
    auto opts_b = torch::TensorOptions().dtype(torch::kInt8).device(torch::kCUDA);
    auto revenue = torch::zeros({n_sup}, opts_d);
    auto present = torch::zeros({n_sup}, opts_b);
    auto max_out = torch::full({1}, -1e300, opts_d);

    int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    q15_filter_project_scatter<<<blocks, BLOCK_SIZE>>>(
        shipdate_days.data_ptr<int32_t>(),
        price.data_ptr<double>(),
        discount.data_ptr<double>(),
        suppkey.data_ptr<int64_t>(),
        date_lo, date_hi,
        revenue.data_ptr<double>(),
        present.data_ptr<int8_t>(),
        sup_sorted.data_ptr<int64_t>(),
        n_sup,
        n
    );

    q15_find_max<<<1, BLOCK_SIZE>>>(
        revenue.data_ptr<double>(),
        present.data_ptr<int8_t>(),
        n_sup,
        max_out.data_ptr<double>()
    );

    return {revenue, present, max_out};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q15_launcher", &q15_launcher,
          "TPC-H Q15 fused filter+project+scatter+max (CUDA)");
}
'''


def _load_cuda() -> object:
    """Compile CUDA extension once at import time."""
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
    Fused CUDA hot path for TPC-H Q15.

    What runs where:
      - GPU (CUDA kernel 1): filter lineitem rows by shipdate window,
        compute revenue = price*(1-discount), binary-search l_suppkey in
        sorted s_suppkey array, atomicAdd into per-supplier accumulator.
        One fused pass over lineitem — memory-bound on H100 HBM3.
      - GPU (CUDA kernel 2): single-block shared-memory reduction to find
        the maximum revenue over suppliers that had any revenue.
      - Host (PyTorch): sort s_suppkey, unsort results, select max-revenue
        suppliers, order by s_suppkey.

    Why faster than reference:
      - Single HBM pass for filter+project+scatter (vs. multi-step PyTorch
        masking, gather, searchsorted, scatter_add — each a separate kernel).
      - Binary search in-kernel avoids large temporary index tensors.
      - Block shared-memory reduce for max (one kernel vs. masked gather+max).
      - Fewer temporary tensors → less HBM traffic.
    """
    # Sort supplier keys once on CPU/GPU for binary search in kernel
    sorted_s, sort_idx = torch.sort(s_suppkey)

    # Launch fused CUDA kernel
    results = _EXT.q15_launcher(
        l_shipdate_days,
        l_extendedprice,
        l_discount,
        l_suppkey,
        sorted_s,
        int(shipdate_lo_days),
        int(shipdate_hi_days),
    )
    revenue_sorted: torch.Tensor = results[0]   # per-supplier rev in sorted order
    present_sorted: torch.Tensor = results[1]   # int8 flag
    max_out: torch.Tensor        = results[2]   # scalar max

    n_sup = s_suppkey.numel()

    # Unsort revenue back to original s_suppkey order
    totals = torch.empty(n_sup, dtype=torch.float64, device=s_suppkey.device)
    totals[sort_idx] = revenue_sorted

    # Unsort present flag
    present_sorted_bool = present_sorted.bool()
    present = torch.zeros(n_sup, dtype=torch.bool, device=s_suppkey.device)
    present[sort_idx] = present_sorted_bool

    # Max revenue (scalar)
    max_rev = max_out.item()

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
