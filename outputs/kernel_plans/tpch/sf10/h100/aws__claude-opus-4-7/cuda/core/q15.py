import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 256

// Fused kernel: filter lineitem by shipdate window, compute revenue,
// and atomically scatter-sum into per-supplier totals indexed by suppkey.
// Supplier domain assumed dense in [1, n_sup] (TPC-H supplier keys are 1..SF*10000).
// We pass a base offset so totals[i] corresponds to suppkey = i + supp_lo.
__global__ void q15_fused_kernel(
    const int64_t* __restrict__ suppkey_ptr,
    const double*  __restrict__ price_ptr,
    const double*  __restrict__ discount_ptr,
    const int32_t* __restrict__ shipdate_ptr,
    int32_t date_lo,
    int32_t date_hi,
    int64_t supp_lo,
    int64_t n_sup,
    double* __restrict__ totals_ptr,
    int64_t n_elements
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elements) return;
    int32_t sd = shipdate_ptr[idx];
    if (sd >= date_lo && sd < date_hi) {
        int64_t sk = suppkey_ptr[idx];
        int64_t off = sk - supp_lo;
        if (off >= 0 && off < n_sup) {
            double rev = price_ptr[idx] * (1.0 - discount_ptr[idx]);
            atomicAdd(totals_ptr + off, rev);
        }
    }
}

torch::Tensor q15_aggregate(
    torch::Tensor suppkey,
    torch::Tensor price,
    torch::Tensor discount,
    torch::Tensor shipdate_days,
    int64_t date_lo,
    int64_t date_hi,
    int64_t supp_lo,
    int64_t n_sup
) {
    TORCH_CHECK(suppkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(price.scalar_type() == torch::kFloat64);
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64);
    TORCH_CHECK(shipdate_days.scalar_type() == torch::kInt32);

    suppkey = suppkey.contiguous();
    price = price.contiguous();
    discount = discount.contiguous();
    shipdate_days = shipdate_days.contiguous();

    auto opts = torch::TensorOptions().dtype(torch::kFloat64).device(price.device());
    auto totals = torch::zeros({n_sup}, opts);

    int64_t n = price.numel();
    if (n == 0) return totals;
    int64_t blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;

    q15_fused_kernel<<<blocks, BLOCK_SIZE>>>(
        suppkey.data_ptr<int64_t>(),
        price.data_ptr<double>(),
        discount.data_ptr<double>(),
        shipdate_days.data_ptr<int32_t>(),
        (int32_t)date_lo,
        (int32_t)date_hi,
        supp_lo,
        n_sup,
        totals.data_ptr<double>(),
        n
    );
    return totals;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q15_aggregate", &q15_aggregate, "TPC-H Q15 fused filter+groupby (CUDA)");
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
        extra_cuda_cflags=["-O3", "-arch=sm_90", "--use_fast_math"],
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
    Hot path replacement for TPC-H Q15.

    What runs where:
      * One fused CUDA kernel performs: shipdate filter -> revenue projection ->
        scatter-add into a dense per-supplier totals buffer indexed by
        (suppkey - supp_lo). This avoids the multi-pass eager Torch path
        (mask materialization, sort, searchsorted, validity mask, scatter).
      * The remaining argmax / select / sort over `n_sup` (=100k for SF=10) runs
        in PyTorch on GPU; it is tiny relative to the 60M-row lineitem scan.

    Why faster:
      * Memory-bound scan over lineitem becomes a single HBM pass.
      * No boolean mask materialization, no temporary filtered arrays, no sort.
      * Direct atomicAdd into a dense supplier-indexed accumulator (TPC-H supplier
        keys are dense in [1, SF*10000]); n_sup is small so atomic contention is
        spread across many distinct keys.
    """
    device = l_suppkey.device
    n_sup = int(s_suppkey.numel())

    # Determine dense supplier index domain. TPC-H supplier keys are dense
    # 1..n_sup, but we compute min defensively. This is a small (~100k) reduction.
    supp_lo_t = s_suppkey.min()
    supp_hi_t = s_suppkey.max()
    supp_lo = int(supp_lo_t.item())
    supp_hi = int(supp_hi_t.item())
    domain = supp_hi - supp_lo + 1

    # Fused filter+groupby kernel; totals indexed by (suppkey - supp_lo).
    totals_dense = _EXT.q15_aggregate(
        l_suppkey,
        l_extendedprice,
        l_discount,
        l_shipdate_days,
        int(shipdate_lo_days),
        int(shipdate_hi_days),
        supp_lo,
        domain,
    )

    # Map supplier table rows into the dense domain to retrieve their totals.
    s_offsets = (s_suppkey - supp_lo).to(torch.int64)
    totals = totals_dense[s_offsets]

    # A supplier is "present" iff it received at least one revenue contribution.
    # Since revenues are sums of price*(1-discount) with discount in [0,0.1] and
    # price > 0, totals are strictly positive when present.
    present = totals > 0.0

    if not bool(present.any().item()):
        # No matches: empty result preserving dtypes.
        empty_idx = torch.empty(0, dtype=torch.int64, device=device)
        empty_keys = torch.empty(0, dtype=s_suppkey.dtype, device=device)
        empty_rev = torch.empty(0, dtype=torch.float64, device=device)
        return empty_idx, empty_keys, empty_rev

    max_rev = totals[present].max()
    sel_mask = present & (totals == max_rev)
    sel_idx = torch.nonzero(sel_mask, as_tuple=False).squeeze(1)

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
