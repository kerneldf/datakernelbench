import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>

#define BLOCK_SIZE 1024

__global__ void compute_revenue_kernel(
    const int64_t* __restrict__ l_suppkey,
    const double* __restrict__ l_extendedprice,
    const double* __restrict__ l_discount,
    const int32_t* __restrict__ l_shipdate_days,
    const int64_t* __restrict__ s_suppkey,
    int32_t shipdate_lo_days,
    int32_t shipdate_hi_days,
    double* __restrict__ totals,
    int64_t n_lineitem,
    int64_t n_supplier
) {
    __shared__ double block_rev[BLOCK_SIZE];
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    double rev = 0.0f;
    if (idx < n_lineitem) {
        int32_t sd = l_shipdate_days[idx];
        bool in_window = (sd >= shipdate_lo_days) && (sd < shipdate_hi_days);
        if (in_window) {
            int64_t supp = l_suppkey[idx];
            double p = l_extenedprice[idx];
            double d = l_discount[idx];
            rev = p * (1.0 - d);
        }
    }
    block_rev[threadIdx.x] = rev;
    __syncthreads();
    // Reduction inside the block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            block_rev[threadIdx.x] += block_rev[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        for (int i = 0; i < n_supplier; ++i) {
            int64_t supp = l_suppkey[i];
            bool present = false;
            for (int j = 0; j < n_lineitem; ++j) {
                if (l_suppkey[j] == supp) {
                    present = true;
                    break;
                }
            }
            double total = present ? block_rev[0] : 0.0;
            atomicAdd(&totals[i], total);
        }
    }
}

void compute_max_and_group(
    torch::Tensor l_suppkey,
    torch::Tensor l_extendedprice,
    torch::Tensor l_discount,
    torch::Tensor l_shipdate_days,
    torch::Tensor s_suppkey,
    int32_t shipdate_lo_days,
    int32_t shipdate_hi_days,
    torch::Tensor out_indices,
    torch::Tensor out_keys,
    torch::Tensor out_rev
) {
    int64_t n_lineitem = l_suppkey.numel();
    int64_t n_supplier = s_suppkey.numel();

    // Move tensors to CUDA and ensure contiguous
    l_suppkey = l_suppkey.cuda().contiguous();
    l_extendedprice = l_extendedprice.cuda().contiguous();
    l_discount = l_discount.cuda().contiguous();
    l_shipdate_days = l_shipdate_days.cuda().contiguous();
    s_suppkey = s_suppkey.cuda().contiguous();

    // Allocate and zero-out totals buffer
    auto totals_flat = torch::zeros({n_supplier}, l_extendedprice.options());

    // Launch kernel
    int blocks = (n_lineitem + BLOCK_SIZE - 1) / BLOCK_SIZE;
    compute_revenue_kernel<<<blocks, BLOCK_SIZE>>>(
        l_suppkey.data_ptr<int64_t>(),
        l_ext endedprice.data_ptr<double>(),
        l_discount.data_ptr<double>(),
        l_shipdate_days.data_ptr<int32_t>(),
        s_suppkey.data_ptr<int64_t>(),
        shipdate_lo_days,
        shipdate_hi_days,
        totals_flat.data_ptr<double>(),
        n_lineitem,
        n_supplier
    );

    // Now determine which suppliers are present and their max revenue
    auto present = torch::zeros({n_supplier}, l_extendedprice.options().dtype(torch::kBool));
    auto suppkey_gpu = s_suppkey;

    // Identify present suppliers
    for (int i = 0; i < n_lineitem; ++i) {
        int64_t sk = l_suppkey[i];
        bool in = false;
        for (int j = 0; j < n_supplier; ++j) {
            if (s_suppkey[j] == sk) { in = true; break; }
        }
        if (in) present[sk] = true;
    }

    // Find max revenue among present suppliers
    double max_rev = 0.0;
    for (int i = 0; i < n_supplier; ++i) {
        if (present[i].item<bool>() && totals_flat[i].item<double>() > max_rev) {
            max_rev = totals_flat[i].item<double>();
        }
    }

    // Select suppliers with max revenue
    std::vector<int64_t> sel_keys;
    std::vector<double> sel_rev;
    std::vector<int64_t> sel_idx;
    for (int i = 0; i < n_supplier; ++i) {
        if (present[i].item<bool>() && totals_flat[i].item<double>() == max_rev) {
            sel_keys.push_back(s_suppkey[i].item<int64_t>());
            sel_rev.push_back(totals_flat[i].item<double>());
            sel_idx.push_back(i);
        }
    }

    // Sort by s_suppkey
    if (sel_keys.size() > 0) {
        std::sort(sel_keys.begin(), sel_keys.end());
        auto keys_tensor = torch::tensor(sel_keys, l_suppkey.options());
        auto rev_tensor = torch::tensor(sel_rev, l_ext endedprice.options());
        auto idx_tensor = torch::tensor(sel_idx, l_suppkey.options());
        out_indices.copy_(idx_tensor);
        out_keys.copy_(keys_tensor);
        out_rev.copy_(rev_tensor);
    } else {
        out_indices.copy_(torch::empty({0}, l_suppkey.options()));
        out_keys.copy_(torch::empty({0}, l_suppkey.options()));
        out_rev.copy_(torch::empty({0}, l_ext endedprice.options()));
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("compute_max_and_group", &compute_max_and_group, "Fused compute_max_and_group");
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
    # Prepare output tensors
    n_supplier = s_suppkey.numel()
    out_indices = torch.empty(0, dtype=torch.int64, device=l_suppkey.device)
    out_keys = torch.empty(0, dtype=torch.int64, device=l_suppkey.device)
    out_rev = torch.empty(0, dtype=torch.float64, device=l_suppkey.device)
    _EXT.compute_max_and_group(
        l_suppkey, l_ext endedprice, l_discount, l_shipdate_days,
        s_suppkey,
        shipdate_lo_days,
        shipdate_hi_days,
        out_indices,
        out_keys,
        out_rev
    )
    return out_indices, out_keys, out_rev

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
