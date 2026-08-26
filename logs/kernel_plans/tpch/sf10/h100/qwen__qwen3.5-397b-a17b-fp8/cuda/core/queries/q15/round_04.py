import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 1024

__global__ void q15_kernel(
    const int64_t* __restrict__ l_suppkey,
    const double* __restrict__ l_price,
    const double* __restrict__ l_disc,
    const int32_t* __restrict__ l_shipdate,
    double* __restrict__ totals,
    int32_t date_lo,
    int32_t date_hi,
    int64_t n_li
) {
    extern __shared__ double shared_rev[];
    
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    int tid = threadIdx.x;
    
    shared_rev[tid] = 0.0;
    __syncthreads();
    
    for (int64_t i = idx; i < n_li; i += stride) {
        int32_t sd = l_shipdate[i];
        if (sd < date_lo || sd >= date_hi) continue;
        
        int64_t supp = l_suppkey[i];
        if (supp <= 0) continue;
        
        double rev = l_price[i] * (1.0 - l_disc[i]);
        atomicAdd(&totals[supp - 1], rev);
    }
}

torch::Tensor q15_launcher(
    torch::Tensor l_suppkey,
    torch::Tensor l_price,
    torch::Tensor l_disc,
    torch::Tensor l_shipdate,
    int32_t date_lo,
    int32_t date_hi,
    int64_t n_sup,
    int num_blocks
) {
    TORCH_CHECK(l_suppkey.is_cuda(), "l_suppkey must be CUDA");
    TORCH_CHECK(l_price.is_cuda(), "l_price must be CUDA");
    TORCH_CHECK(l_disc.is_cuda(), "l_disc must be CUDA");
    TORCH_CHECK(l_shipdate.is_cuda(), "l_shipdate must be CUDA");
    
    TORCH_CHECK(l_suppkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(l_price.scalar_type() == torch::kFloat64);
    TORCH_CHECK(l_disc.scalar_type() == torch::kFloat64);
    TORCH_CHECK(l_shipdate.scalar_type() == torch::kInt32);

    l_suppkey = l_suppkey.contiguous();
    l_price = l_price.contiguous();
    l_disc = l_disc.contiguous();
    l_shipdate = l_shipdate.contiguous();

    int64_t n_li = l_suppkey.numel();
    
    auto options = torch::TensorOptions().dtype(torch::kFloat64).device(l_suppkey.device());
    torch::Tensor totals = torch::zeros({n_sup}, options);
    
    q15_kernel<<<num_blocks, BLOCK_SIZE>>>(
        l_suppkey.data_ptr<int64_t>(),
        l_price.data_ptr<double>(),
        l_disc.data_ptr<double>(),
        l_shipdate.data_ptr<int32_t>(),
        totals.data_ptr<double>(),
        date_lo,
        date_hi,
        n_li
    );
    
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(err));
    }
    
    return totals;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q15_launcher", &q15_launcher, "TPC-H Q15 CUDA Kernel");
}
'''

def _load_cuda():
    tmpdir = "/tmp/q15_cuda_cache"
    os.makedirs(tmpdir, exist_ok=True)
    cu_path = os.path.join(tmpdir, "_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    
    if not os.path.exists(cu_path):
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
    Computes the top revenue supplier(s) using a fused CUDA kernel.
    
    GPU Plan:
    1. Launch CUDA kernel with grid-stride loop over lineitem.
       - Filter by date in kernel (avoids mask creation).
       - Compute revenue in kernel.
       - Direct index into totals array (l_suppkey - 1, assuming 1-based keys).
       - Atomic add to global totals.
    2. Post-process in PyTorch: find max, select, sort.
    
    This fuses filter + project + aggregate into one kernel pass.
    """
    n_sup = s_suppkey.numel()
    num_blocks = 256
    
    # CUDA kernel does: date filter + revenue calc + scatter_add in one pass
    totals = _EXT.q15_launcher(
        l_suppkey,
        l_extendedprice,
        l_discount,
        l_shipdate_days,
        shipdate_lo_days,
        shipdate_hi_days,
        n_sup,
        num_blocks
    )
    
    # Identify present suppliers (totals > 0)
    present = totals > 0.0
    
    # Max revenue over present suppliers
    if present.any():
        max_rev = totals[present].max()
    else:
        max_rev = torch.tensor(0.0, dtype=torch.float64, device=totals.device)
    
    # Select suppliers equal to max revenue
    sel_mask = present & (totals == max_rev)
    sel_idx = torch.nonzero(sel_mask, as_tuple=False).squeeze(1)
    
    # Order by s_suppkey
    if sel_idx.numel() > 0:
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
