import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>

#define BLOCK_SIZE 1024

__global__ void q20_filter_and_aggregate(
    const int64_t* __restrict__ l_partkey_ptr,
    const int64_t* __restrict__ l_suppkey_ptr,
    const double* __restrict__ l_quantity_ptr,
    const int64_t* __restrict__ ps_partkey_ptr,
    const int64_t* __restrict__ ps_suppkey_ptr,
    const int64_t* __restrict__ ps_availqty_ptr,
    int64_t n_ps,
    int64_t n_li,
    double* __restrict__ ps_sum_qty_ptr
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n_li) {
        int64_t partkey = l_partkey_ptr[idx];
        int64_t suppkey = l_suppkey_ptr[idx];
        double qty = l_quantity_ptr[idx];
        
        // Find matching (ps_partkey, ps_suppkey) and accumulate
        for (int64_t ps_idx = 0; ps_idx < n_ps; ps_idx++) {
            if (ps_partkey_ptr[ps_idx] == partkey && ps_suppkey_ptr[ps_idx] == suppkey) {
                atomicAdd(&ps_sum_qty_ptr[ps_idx], qty);
                break;
            }
        }
    }
}

__global__ void q20_filter_partsupp(
    const int64_t* __restrict__ ps_availqty_ptr,
    const double* __restrict__ ps_sum_qty_ptr,
    const int64_t* __restrict__ ps_suppkey_ptr,
    int64_t n_ps,
    int64_t* __restrict__ qualifying_suppkeys_ptr,
    int64_t* __restrict__ count_ptr
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n_ps) {
        double availqty = (double)ps_availqty_ptr[idx];
        double sum_qty = ps_sum_qty_ptr[idx];
        
        if (sum_qty > 0.0 && availqty > 0.5 * sum_qty) {
            int64_t pos = atomicAdd(count_ptr, 1LL);
            qualifying_suppkeys_ptr[pos] = ps_suppkey_ptr[idx];
        }
    }
}

__global__ void q20_filter_suppliers(
    const int64_t* __restrict__ s_suppkey_ptr,
    const int64_t* __restrict__ s_row_idx_ptr,
    const int64_t* __restrict__ qual_supp_ptr,
    int64_t n_suppliers,
    int64_t n_qual_supp,
    int64_t* __restrict__ result_row_idx_ptr,
    int64_t* __restrict__ result_count_ptr
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n_suppliers) {
        int64_t suppkey = s_suppkey_ptr[idx];
        bool found = false;
        
        for (int64_t i = 0; i < n_qual_supp; i++) {
            if (qual_supp_ptr[i] == suppkey) {
                found = true;
                break;
            }
        }
        
        if (found) {
            int64_t pos = atomicAdd(result_count_ptr, 1LL);
            result_row_idx_ptr[pos] = s_row_idx_ptr[idx];
        }
    }
}

torch::Tensor q20_launcher(
    torch::Tensor l_partkey,
    torch::Tensor l_suppkey,
    torch::Tensor l_quantity,
    torch::Tensor ps_partkey,
    torch::Tensor ps_suppkey,
    torch::Tensor ps_availqty,
    torch::Tensor s_suppkey,
    torch::Tensor s_row_idx
) {
    TORCH_CHECK(l_partkey.is_cuda() && l_suppkey.is_cuda() && l_quantity.is_cuda());
    TORCH_CHECK(ps_partkey.is_cuda() && ps_suppkey.is_cuda() && ps_availqty.is_cuda());
    TORCH_CHECK(s_suppkey.is_cuda() && s_row_idx.is_cuda());
    
    l_partkey = l_partkey.contiguous();
    l_suppkey = l_suppkey.contiguous();
    l_quantity = l_quantity.contiguous();
    ps_partkey = ps_partkey.contiguous();
    ps_suppkey = ps_suppkey.contiguous();
    ps_availqty = ps_availqty.contiguous();
    s_suppkey = s_suppkey.contiguous();
    s_row_idx = s_row_idx.contiguous();
    
    int64_t n_li = l_partkey.numel();
    int64_t n_ps = ps_partkey.numel();
    int64_t n_supp = s_suppkey.numel();
    
    auto ps_sum_qty = torch::zeros({n_ps}, torch::TensorOptions().dtype(torch::kFloat64).device(l_partkey.device()));
    
    {
        int blocks = (n_li + BLOCK_SIZE - 1) / BLOCK_SIZE;
        q20_filter_and_aggregate<<<blocks, BLOCK_SIZE>>>(
            l_partkey.data_ptr<int64_t>(),
            l_suppkey.data_ptr<int64_t>(),
            l_quantity.data_ptr<double>(),
            ps_partkey.data_ptr<int64_t>(),
            ps_suppkey.data_ptr<int64_t>(),
            ps_availqty.data_ptr<int64_t>(),
            n_ps,
            n_li,
            ps_sum_qty.data_ptr<double>()
        );
    }
    
    auto qual_count = torch::zeros({1}, torch::TensorOptions().dtype(torch::kInt64).device(l_partkey.device()));
    auto qualifying_suppkeys = torch::zeros({n_ps}, torch::TensorOptions().dtype(torch::kInt64).device(l_partkey.device()));
    
    {
        int blocks = (n_ps + BLOCK_SIZE - 1) / BLOCK_SIZE;
        q20_filter_partsupp<<<blocks, BLOCK_SIZE>>>(
            ps_availqty.data_ptr<int64_t>(),
            ps_sum_qty.data_ptr<double>(),
            ps_suppkey.data_ptr<int64_t>(),
            n_ps,
            qualifying_suppkeys.data_ptr<int64_t>(),
            qual_count.data_ptr<int64_t>()
        );
    }
    
    int64_t n_qual_supp = qual_count.item<int64_t>();
    auto qual_supp_compact = qualifying_suppkeys.slice(0, 0, n_qual_supp);
    
    auto result_row_count = torch::zeros({1}, torch::TensorOptions().dtype(torch::kInt64).device(l_partkey.device()));
    auto result_row_idx = torch::zeros({n_supp}, torch::TensorOptions().dtype(torch::kInt64).device(l_partkey.device()));
    
    {
        int blocks = (n_supp + BLOCK_SIZE - 1) / BLOCK_SIZE;
        q20_filter_suppliers<<<blocks, BLOCK_SIZE>>>(
            s_suppkey.data_ptr<int64_t>(),
            s_row_idx.data_ptr<int64_t>(),
            qual_supp_compact.data_ptr<int64_t>(),
            n_supp,
            n_qual_supp,
            result_row_idx.data_ptr<int64_t>(),
            result_row_count.data_ptr<int64_t>()
        );
    }
    
    int64_t n_result = result_row_count.item<int64_t>();
    return result_row_idx.slice(0, 0, n_result);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q20_launcher", &q20_launcher, "TPC-H Q20 supplier filtering (CUDA)");
}
'''

def _load_cuda() -> object:
    """Load CUDA extension for Q20."""
    tmpdir = tempfile.mkdtemp(prefix="q20_cuda_")
    cu_path = os.path.join(tmpdir, "_q20_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q20_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()

def _launch_q20(
    l_partkey_t: torch.Tensor,
    l_suppkey_t: torch.Tensor,
    l_quantity_t: torch.Tensor,
    ps_partkey_t: torch.Tensor,
    ps_suppkey_t: torch.Tensor,
    ps_availqty_t: torch.Tensor,
    s_suppkey_t: torch.Tensor,
    s_row_idx_t: torch.Tensor,
) -> torch.Tensor:
    """Launch CUDA kernels for Q20 filtering."""
    return _EXT.q20_launcher(
        l_partkey_t, l_suppkey_t, l_quantity_t,
        ps_partkey_t, ps_suppkey_t, ps_availqty_t,
        s_suppkey_t, s_row_idx_t,
    )

def _query_core(
    l_partkey: torch.Tensor,
    l_suppkey: torch.Tensor,
    l_quantity: torch.Tensor,
    ps_partkey: torch.Tensor,
    ps_suppkey: torch.Tensor,
    ps_availqty: torch.Tensor,
    s_suppkey: torch.Tensor,
    s_row_idx: torch.Tensor,
) -> torch.Tensor:
    """
    Fused CUDA kernel for TPC-H Q20 core logic.
    
    Performs three stages on GPU:
    1. Aggregate l_quantity by (l_partkey, l_suppkey) → ps_sum_qty
    2. Filter partsupp where ps_availqty > 0.5 * sum(l_quantity)
    3. Filter suppliers where s_suppkey IN qualifying suppkeys
    
    Returns row indices into supplier table for matching rows.
    """
    return _launch_q20(
        l_partkey, l_suppkey, l_quantity,
        ps_partkey, ps_suppkey, ps_availqty,
        s_suppkey, s_row_idx,
    )

def run_query(
    tables: dict[str, cudf.DataFrame],
    name_prefix: str = "forest",
    nation_name: str = "CANADA",
    shipdate_lo: str = "1994-01-01",
    shipdate_hi: str = "1995-01-01",
) -> cudf.DataFrame:
    """
    SQL: SELECT s_name, s_address FROM supplier, nation WHERE s_suppkey IN (
            SELECT ps_suppkey FROM partsupp WHERE ps_partkey IN (
                SELECT p_partkey FROM part WHERE p_name LIKE 'forest%')
            AND ps_availqty > (SELECT 0.5 * sum(l_quantity) FROM lineitem
                               WHERE l_partkey = ps_partkey AND l_suppkey = ps_suppkey
                               AND l_shipdate >= DATE '1994-01-01'
                               AND l_shipdate <  DATE '1995-01-01'))
          AND s_nationkey = n_nationkey AND n_name = 'CANADA'
          ORDER BY s_name;
    
    Description: TPC-H Q20 — finds suppliers in a specific nation who have excess inventory
                 of parts whose name starts with a given prefix during a date range.
                 
                 Pipeline:
                 1. cuDF: filter part by name prefix, filter partsupp by partkey, 
                    filter lineitem by shipdate range, filter supplier by nation.
                 2. CUDA (fused kernels): aggregate lineitem quantities by (partkey, suppkey),
                    filter partsupp by availability threshold, filter suppliers by qualifying keys.
                 3. cuDF: gather result columns and sort.
    
    Params:
        name_prefix (str): prefix filter for p_name (LIKE '<prefix>%').
        nation_name (str): nation filter for supplier's nation.
        shipdate_lo (str): inclusive lower bound on l_shipdate.
        shipdate_hi (str): exclusive upper bound on l_shipdate.
    
    Returns:
        cudf.DataFrame with columns [s_name, s_address] sorted by s_name.
    """
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]
    df_partsupp = tables["partsupp"]
    df_part = tables["part"]
    df_lineitem = tables["lineitem"]

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    part_mask = df_part["p_name"].str.startswith(name_prefix)
    filtered_part = df_part[part_mask][["p_partkey"]]

    filtered_partsupp = df_partsupp.merge(
        filtered_part, left_on="ps_partkey", right_on="p_partkey", how="inner"
    )[["ps_partkey", "ps_suppkey", "ps_availqty"]]

    l_shipdate_days = (df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")
    li_mask = (l_shipdate_days >= shipdate_lo_days) & (l_shipdate_days < shipdate_hi_days)
    filtered_lineitem = df_lineitem[li_mask][["l_partkey", "l_suppkey", "l_quantity"]]

    nation_filtered = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supplier_in_nation = df_supplier.merge(
        nation_filtered, left_on="s_nationkey", right_on="n_nationkey", how="inner"
    ).reset_index(drop=True)

    s_row_idx_series = cudf.Series(range(len(supplier_in_nation))).astype("int64")

    l_partkey_t = torch.as_tensor(filtered_lineitem["l_partkey"].to_cupy(), dtype=torch.int64)
    l_suppkey_t = torch.as_tensor(filtered_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(filtered_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)

    ps_partkey_t = torch.as_tensor(filtered_partsupp["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_suppkey_t = torch.as_tensor(filtered_partsupp["ps_suppkey"].to_cupy(), dtype=torch.int64)
    ps_availqty_t = torch.as_tensor(filtered_partsupp["ps_availqty"].to_cupy(), dtype=torch.int64)

    s_suppkey_t = torch.as_tensor(supplier_in_nation["s_suppkey"].to_cupy(), dtype=torch.int64)
    s_row_idx_t = torch.as_tensor(s_row_idx_series.to_cupy(), dtype=torch.int64)

    selected_idx_t = _query_core(
        l_partkey_t, l_suppkey_t, l_quantity_t,
        ps_partkey_t, ps_suppkey_t, ps_availqty_t,
        s_suppkey_t, s_row_idx_t,
    )

    selected_idx_cudf = cudf.Series(selected_idx_t)
    result = supplier_in_nation.iloc[selected_idx_cudf.to_pandas().tolist()][["s_name", "s_address"]]
    result = result.sort_values("s_name").reset_index(drop=True)
    return result
