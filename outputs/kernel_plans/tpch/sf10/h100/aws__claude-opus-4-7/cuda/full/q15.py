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

// Fused kernel: filter lineitem by shipdate window, project revenue,
// and scatter-atomic-add into per-supplier totals indexed by (l_suppkey - 1).
// Supplier keys in TPC-H are dense 1..n_supplier. We use that to skip
// the searchsorted step entirely.
__global__ void q15_fused_kernel(
    const int64_t* __restrict__ suppkey_ptr,
    const double*  __restrict__ price_ptr,
    const double*  __restrict__ disc_ptr,
    const int32_t* __restrict__ shipdate_ptr,
    int32_t date_lo,
    int32_t date_hi,
    int64_t n_supplier,
    double* __restrict__ totals_ptr,   // size n_supplier
    int64_t n_elements
) {
    int64_t idx = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (idx >= n_elements) return;
    int32_t sd = shipdate_ptr[idx];
    if (sd < date_lo || sd >= date_hi) return;
    int64_t sk = suppkey_ptr[idx];
    int64_t slot = sk - 1;
    if (slot < 0 || slot >= n_supplier) return;
    double rev = price_ptr[idx] * (1.0 - disc_ptr[idx]);
    atomicAdd(totals_ptr + slot, rev);
}

torch::Tensor q15_totals_launcher(
    torch::Tensor suppkey,
    torch::Tensor price,
    torch::Tensor discount,
    torch::Tensor shipdate_days,
    int64_t date_lo,
    int64_t date_hi,
    int64_t n_supplier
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
    auto totals = torch::zeros({n_supplier}, opts);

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
        n_supplier,
        totals.data_ptr<double>(),
        n
    );
    return totals;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q15_totals_launcher", &q15_totals_launcher,
          "TPC-H Q15 fused filter+scatter-add into per-supplier totals (CUDA)");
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
        WHERE l_shipdate >= DATE :lo AND l_shipdate < DATE :hi
        GROUP BY l_suppkey
      )
      SELECT s_suppkey, s_name, s_address, s_phone, total_revenue
      FROM supplier, revenue
      WHERE s_suppkey = supplier_no
        AND total_revenue = (SELECT MAX(total_revenue) FROM revenue)
      ORDER BY s_suppkey;

    Description:
      TPC-H Q15. The hot path (~60M lineitem rows: filter shipdate window,
      project l_extendedprice*(1-l_discount), group-by l_suppkey) runs as a
      single fused CUDA kernel that scatters revenue directly into a dense
      per-supplier totals buffer indexed by (l_suppkey - 1) — TPC-H supplier
      keys are dense 1..n_supplier so no searchsorted is required. After the
      one-pass scan, the small (n_supplier=100k) reduction (max + select +
      sort) runs in PyTorch on the totals tensor, and final string columns
      are gathered through cuDF.

      Why faster than the reference:
        - One kernel launch over lineitem (no separate mask/gather/multiply
          allocations), single HBM read of needed columns.
        - Direct slot indexing (suppkey-1) replaces sort+searchsorted+scatter.
        - One double atomicAdd per surviving row; H100 atomics on shared
          regions are cheap relative to the 60M-row HBM scan, which is the
          memory-bound bottleneck.

    Params:
      shipdate_lo (str): inclusive lower bound shipdate.
      shipdate_hi (str): exclusive upper bound shipdate.
    """
    df_lineitem = tables["lineitem"]
    df_supplier = tables["supplier"]

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # Tensorize lineitem hot columns
    l_suppkey_t = torch.as_tensor(df_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64)
    l_price_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_disc_t = torch.as_tensor(df_lineitem["l_discount"].to_cupy(), dtype=torch.float64)
    l_shipdate_days_t = torch.as_tensor(
        ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )

    s_suppkey_t = torch.as_tensor(df_supplier["s_suppkey"].to_cupy(), dtype=torch.int64)

    # Determine slot domain. TPC-H supplier keys are dense 1..N, but be safe
    # by sizing to max(s_suppkey).
    n_supplier = int(s_suppkey_t.max().item())

    totals_by_slot = _EXT.q15_totals_launcher(
        l_suppkey_t,
        l_price_t,
        l_disc_t,
        l_shipdate_days_t,
        int(shipdate_lo_days),
        int(shipdate_hi_days),
        int(n_supplier),
    )  # shape [n_supplier], slot i corresponds to suppkey (i+1)

    # For each supplier in the supplier table, look up its total at slot s_suppkey-1.
    slot_idx = (s_suppkey_t - 1).clamp(min=0, max=n_supplier - 1)
    totals = totals_by_slot[slot_idx]

    # Present = received any revenue in window.
    present = totals > 0.0
    if not bool(present.any().item()):
        # No matching rows -> empty result with correct schema.
        empty_idx = torch.empty(0, dtype=torch.int64, device=s_suppkey_t.device)
        sel_idx_series = cudf.Series(empty_idx)
        supplier_sel = df_supplier.iloc[sel_idx_series].reset_index(drop=True)
        return cudf.DataFrame({
            "s_suppkey": supplier_sel["s_suppkey"],
            "s_name": supplier_sel["s_name"],
            "s_address": supplier_sel["s_address"],
            "s_phone": supplier_sel["s_phone"],
            "total_revenue": cudf.Series(
                torch.empty(0, dtype=torch.float64, device=s_suppkey_t.device)
            ),
        })

    max_rev = totals[present].max()
    sel_mask = present & (totals == max_rev)
    sel_idx = torch.nonzero(sel_mask, as_tuple=False).squeeze(1)

    sel_keys = s_suppkey_t[sel_idx]
    order = torch.argsort(sel_keys)
    sel_idx = sel_idx[order]
    sel_rev = totals[sel_idx]

    sel_idx_series = cudf.Series(sel_idx)
    supplier_sel = df_supplier.iloc[sel_idx_series].reset_index(drop=True)

    return cudf.DataFrame({
        "s_suppkey": supplier_sel["s_suppkey"],
        "s_name": supplier_sel["s_name"],
        "s_address": supplier_sel["s_address"],
        "s_phone": supplier_sel["s_phone"],
        "total_revenue": cudf.Series(sel_rev),
    })
