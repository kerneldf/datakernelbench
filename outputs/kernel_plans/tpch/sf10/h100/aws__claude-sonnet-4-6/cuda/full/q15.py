import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

# ---------------------------------------------------------------------------
# CUDA source: fused filter→project→scatter-add per supplier
# ---------------------------------------------------------------------------
_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 1024

// ---------------------------------------------------------------------------
// Kernel 1: fused filter + revenue accumulation
//   - filters by shipdate window
//   - computes revenue = extendedprice * (1 - discount)
//   - atomically accumulates per-supplier revenue into out_revenue[suppkey_idx]
//     where suppkey_idx is the 0-based index into the sorted supplier array
//   - marks presence flag in out_present[suppkey_idx]
//
// Supplier mapping: sorted_s_suppkey is the sorted array of supplier keys.
// For each lineitem suppkey we do a binary search to find its index.
// ---------------------------------------------------------------------------
__device__ __forceinline__ int64_t binary_search(
    const int64_t* __restrict__ arr,
    int64_t n,
    int64_t val
) {
    int64_t lo = 0, hi = n;
    while (lo < hi) {
        int64_t mid = (lo + hi) >> 1;
        if (arr[mid] < val) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

__global__ void q15_scatter_kernel(
    const int64_t*  __restrict__ l_suppkey,
    const double*   __restrict__ l_extendedprice,
    const double*   __restrict__ l_discount,
    const int32_t*  __restrict__ l_shipdate,
    const int64_t*  __restrict__ sorted_s_suppkey,
    int64_t         n_lineitem,
    int64_t         n_supplier,
    int32_t         date_lo,
    int32_t         date_hi,
    double*         __restrict__ out_revenue,   // size n_supplier
    int32_t*        __restrict__ out_present    // size n_supplier (0/1)
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_lineitem) return;

    // Date filter
    int32_t sd = l_shipdate[idx];
    if (sd < date_lo || sd >= date_hi) return;

    int64_t sk = l_suppkey[idx];

    // Binary search into sorted supplier keys
    int64_t pos = binary_search(sorted_s_suppkey, n_supplier, sk);
    if (pos >= n_supplier || sorted_s_suppkey[pos] != sk) return;

    double rev = l_extendedprice[idx] * (1.0 - l_discount[idx]);
    atomicAdd(&out_revenue[pos], rev);
    // Mark present (idempotent write; no race concern for correctness since any write = 1)
    out_present[pos] = 1;
}

// ---------------------------------------------------------------------------
// Kernel 2: find maximum revenue over present suppliers (block reduce + global max)
// Uses int64 reinterpretation for atomicMax on double.
// ---------------------------------------------------------------------------
__device__ __forceinline__ unsigned long long double_to_ull(double v) {
    unsigned long long u;
    memcpy(&u, &v, sizeof(double));
    return u;
}

__device__ void atomicMaxDouble(double* addr, double val) {
    unsigned long long* addr_ull = (unsigned long long*)addr;
    unsigned long long old = *addr_ull, assumed;
    do {
        assumed = old;
        double old_val;
        memcpy(&old_val, &assumed, sizeof(double));
        if (old_val >= val) return;
        unsigned long long new_val = double_to_ull(val);
        old = atomicCAS(addr_ull, assumed, new_val);
    } while (old != assumed);
}

__global__ void q15_max_kernel(
    const double*   __restrict__ revenue,
    const int32_t*  __restrict__ present,
    int64_t         n_supplier,
    double*         __restrict__ out_max   // single double
) {
    __shared__ double sdata[BLOCK_SIZE];
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    double val = 0.0;
    if (idx < n_supplier && present[idx]) {
        val = revenue[idx];
    }
    sdata[threadIdx.x] = val;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s)
            sdata[threadIdx.x] = fmax(sdata[threadIdx.x], sdata[threadIdx.x + s]);
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        atomicMaxDouble(out_max, sdata[0]);
    }
}

// ---------------------------------------------------------------------------
// C++ launcher: returns (revenue tensor [n_supplier], present tensor [n_supplier])
// in sorted-supplier order (matching sorted_s_suppkey).
// ---------------------------------------------------------------------------
std::vector<torch::Tensor> q15_launcher(
    torch::Tensor l_suppkey,
    torch::Tensor l_extendedprice,
    torch::Tensor l_discount,
    torch::Tensor l_shipdate,
    torch::Tensor sorted_s_suppkey,
    int32_t date_lo,
    int32_t date_hi
) {
    TORCH_CHECK(l_extendedprice.scalar_type() == torch::kFloat64,
                "extendedprice must be float64");
    TORCH_CHECK(l_discount.scalar_type() == torch::kFloat64,
                "discount must be float64");
    TORCH_CHECK(l_suppkey.scalar_type() == torch::kInt64,
                "l_suppkey must be int64");
    TORCH_CHECK(sorted_s_suppkey.scalar_type() == torch::kInt64,
                "sorted_s_suppkey must be int64");
    TORCH_CHECK(l_shipdate.scalar_type() == torch::kInt32,
                "l_shipdate must be int32");

    l_suppkey       = l_suppkey.contiguous().cuda();
    l_extendedprice = l_extendedprice.contiguous().cuda();
    l_discount      = l_discount.contiguous().cuda();
    l_shipdate      = l_shipdate.contiguous().cuda();
    sorted_s_suppkey = sorted_s_suppkey.contiguous().cuda();

    int64_t n_lineitem = l_suppkey.numel();
    int64_t n_supplier = sorted_s_suppkey.numel();

    // Output buffers
    auto out_revenue = torch::zeros({n_supplier},
        torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCUDA));
    auto out_present = torch::zeros({n_supplier},
        torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));

    // Launch scatter kernel
    int blocks_scatter = (int)((n_lineitem + BLOCK_SIZE - 1) / BLOCK_SIZE);
    q15_scatter_kernel<<<blocks_scatter, BLOCK_SIZE>>>(
        l_suppkey.data_ptr<int64_t>(),
        l_extendedprice.data_ptr<double>(),
        l_discount.data_ptr<double>(),
        l_shipdate.data_ptr<int32_t>(),
        sorted_s_suppkey.data_ptr<int64_t>(),
        n_lineitem,
        n_supplier,
        date_lo,
        date_hi,
        out_revenue.data_ptr<double>(),
        out_present.data_ptr<int32_t>()
    );

    // Launch max-reduction kernel
    auto out_max = torch::zeros({1},
        torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCUDA));
    int blocks_max = (int)((n_supplier + BLOCK_SIZE - 1) / BLOCK_SIZE);
    q15_max_kernel<<<blocks_max, BLOCK_SIZE>>>(
        out_revenue.data_ptr<double>(),
        out_present.data_ptr<int32_t>(),
        n_supplier,
        out_max.data_ptr<double>()
    );

    return {out_revenue, out_present, out_max};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q15_launcher", &q15_launcher,
          "TPC-H Q15: fused shipdate filter + per-supplier revenue scatter + max (CUDA)");
}
'''


def _load_cuda() -> object:
    """Write CUDA source to a temp file and JIT-compile via torch.utils.cpp_extension.load."""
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


_EXT = _load_cuda()  # compile once at import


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
    Fused CUDA pipeline:
      1. Sort supplier keys on GPU (once, cheap for 100k).
      2. q15_scatter_kernel: coalesced lineitem scan, date filter in registers,
         binary-search supplier index, atomicAdd revenue per supplier — one HBM pass.
      3. q15_max_kernel: block shared-memory max-reduce, one atomicMax per block.
      4. CPU-side selection of winning suppliers (n_supplier=100k, trivial).

    Returns (sel_idx in original s_suppkey order, sel_keys, sel_revenues).
    """
    # Sort supplier keys to enable binary search in the CUDA kernel
    sorted_s, sort_idx = torch.sort(s_suppkey)

    # CUDA fused pass
    revenue_sorted, present_sorted, max_rev_t = _EXT.q15_launcher(
        l_suppkey,
        l_extendedprice,
        l_discount,
        l_shipdate_days,
        sorted_s,
        int(shipdate_lo_days),
        int(shipdate_hi_days),
    )

    max_rev: float = max_rev_t.item()

    # Unsort revenues and presence back to original s_suppkey order
    # sort_idx[i] = original position of the i-th sorted supplier
    n_sup = s_suppkey.numel()
    totals = torch.empty(n_sup, dtype=torch.float64, device=s_suppkey.device)
    present = torch.zeros(n_sup, dtype=torch.bool, device=s_suppkey.device)
    totals[sort_idx] = revenue_sorted
    present[sort_idx] = present_sorted.bool()

    # Select suppliers whose revenue equals the maximum
    tol = max_rev * 1e-9  # floating-point guard
    sel_mask = present & (totals >= max_rev - tol)
    sel_idx = torch.nonzero(sel_mask, as_tuple=False).squeeze(1)

    # Order by s_suppkey (ascending)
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

    Description:
      TPC-H Q15 — find supplier(s) with the maximum total revenue in a given quarter.

      Hot path (memory-bound scan over ~60M lineitem rows):
        - cuDF handles date-to-int conversion and tensor transfer.
        - CUDA q15_scatter_kernel: one fused pass — coalesced loads of 5 columns,
          date predicate in registers (no temp allocation for mask), binary-search
          supplier index, atomicAdd per block to per-supplier revenue buffer.
        - CUDA q15_max_kernel: block shared-memory max-reduction, one atomicMaxDouble
          per block into a single accumulator.
        - Python/cuDF: only gather string columns for the O(1) winning suppliers.

      Compared to the reference:
        - Eliminates multiple eager PyTorch passes (boolean mask, fancy indexing,
          searchsorted, scatter_add, max, nonzero).
        - Two CUDA kernels instead of ~10 PyTorch ops = fewer kernel launches and
          HBM round-trips for the hot 60M-row table.

    Params:
      tables      (dict): must contain 'lineitem' and 'supplier' cuDF DataFrames.
      shipdate_lo (str):  inclusive lower bound shipdate (default '1996-01-01').
      shipdate_hi (str):  exclusive upper bound shipdate (default '1996-04-01').
    """
    df_lineitem = tables["lineitem"]
    df_supplier = tables["supplier"]

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # Transfer lineitem columns to GPU tensors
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
        (df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32").to_cupy()
    )
    s_suppkey_t = torch.as_tensor(
        df_supplier["s_suppkey"].to_cupy(), dtype=torch.int64
    )

    sel_idx_t, _sel_keys_t, sel_rev_t = _query_core(
        l_suppkey_t,
        l_price_t,
        l_disc_t,
        l_shipdate_days_t,
        s_suppkey_t,
        shipdate_lo_days,
        shipdate_hi_days,
    )

    # Gather string/meta columns from cuDF supplier table (small result set)
    sel_idx_series = cudf.Series(sel_idx_t)
    supplier_sel = df_supplier.iloc[sel_idx_series].reset_index(drop=True)

    return cudf.DataFrame({
        "s_suppkey":     supplier_sel["s_suppkey"],
        "s_name":        supplier_sel["s_name"],
        "s_address":     supplier_sel["s_address"],
        "s_phone":       supplier_sel["s_phone"],
        "total_revenue": cudf.Series(sel_rev_t),
    })
