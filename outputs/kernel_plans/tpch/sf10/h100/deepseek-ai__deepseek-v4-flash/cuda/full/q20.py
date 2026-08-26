import os
import tempfile
import torch
import cudf
import pandas as pd
import numpy as np
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cstdint>

#define BLOCK_SIZE 1024

__global__ void q20_filter_agg_kernel(
    const int64_t* __restrict__ l_partkey_ptr,
    const int64_t* __restrict__ l_suppkey_ptr,
    const double* __restrict__ l_quantity_ptr,
    const int64_t* __restrict__ ps_partkey_ptr,
    const int64_t* __restrict__ ps_suppkey_ptr,
    const int64_t* __restrict__ ps_availqty_ptr,
    int64_t n_li,
    int64_t n_ps,
    int64_t num_groups,
    int64_t* __restrict__ group_id_ptr,
    double* __restrict__ sum_qty_ptr,
    int64_t* __restrict__ qual_suppkey_ptr,
    int32_t* __restrict__ qual_count_ptr
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n_li + n_ps) {
        int64_t partkey, suppkey;
        bool is_li = idx < n_li;
        if (is_li) {
            partkey = l_partkey_ptr[idx];
            suppkey = l_suppkey_ptr[idx];
        } else {
            int64_t ps_idx = idx - n_li;
            partkey = ps_partkey_ptr[ps_idx];
            suppkey = ps_suppkey_ptr[ps_idx];
        }
        uint64_t hash_val = (uint64_t)partkey * 6364136223846793005ULL + (uint64_t)suppkey;
        int64_t group = (int64_t)(hash_val % (uint64_t)num_groups);
        group_id_ptr[idx] = group;
    }
    
    __syncthreads();
    
    if (idx < n_li) {
        int64_t gid = group_id_ptr[idx];
        double qty = l_quantity_ptr[idx];
        atomicAdd(&sum_qty_ptr[gid], qty);
    }
    
    __syncthreads();
    
    if (idx >= n_li && idx < n_li + n_ps) {
        int64_t ps_idx = idx - n_li;
        int64_t gid = group_id_ptr[idx];
        double sum = sum_qty_ptr[gid];
        // Use double for availability as well to avoid overflow
        double avail = (double)ps_availqty_ptr[ps_idx];
        if (avail > 0.5 * sum && sum > 0.0) {
            int64_t suppkey = ps_suppkey_ptr[ps_idx];
            int32_t count = atomicAdd(qual_count_ptr, 1);
            qual_suppkey_ptr[count] = suppkey;
        }
    }
}

__global__ void dedup_suppkeys_kernel(
    const int64_t* __restrict__ in_suppkey_ptr,
    int32_t n_input,
    int64_t* __restrict__ out_unique_ptr,
    int32_t* __restrict__ out_count_ptr
) {
    __shared__ int64_t cache[BLOCK_SIZE];
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n_input) {
        int64_t key = in_suppkey_ptr[idx];
        bool is_dup = false;
        // For small n_input, linear scan (n_input <= n_ps typically ~few thousand)
        for (int32_t j = 0; j < idx; j++) {
            if (in_suppkey_ptr[j] == key) {
                is_dup = true;
                break;
            }
        }
        if (!is_dup) {
            int32_t pos = atomicAdd(out_count_ptr, 1);
            out_unique_ptr[pos] = key;
        }
    }
}

__global__ void filter_suppliers_kernel(
    const int64_t* __restrict__ s_suppkey_ptr,
    const int64_t* __restrict__ s_row_idx_ptr,
    const int64_t* __restrict__ qual_suppkey_ptr,
    int32_t qual_count,
    int64_t n_suppliers,
    int64_t* __restrict__ out_row_idx_ptr,
    int32_t* __restrict__ out_count_ptr
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n_suppliers) {
        int64_t my_suppkey = s_suppkey_ptr[idx];
        bool matched = false;
        for (int32_t q = 0; q < qual_count; q++) {
            if (qual_suppkey_ptr[q] == my_suppkey) {
                matched = true;
                break;
            }
        }
        if (matched) {
            int32_t pos = atomicAdd(out_count_ptr, 1);
            out_row_idx_ptr[pos] = s_row_idx_ptr[idx];
        }
    }
}

std::tuple<torch::Tensor, int32_t> q20_launcher(
    torch::Tensor l_partkey,
    torch::Tensor l_suppkey,
    torch::Tensor l_quantity,
    torch::Tensor ps_partkey,
    torch::Tensor ps_suppkey,
    torch::Tensor ps_availqty,
    torch::Tensor s_suppkey,
    torch::Tensor s_row_idx,
    int64_t n_li,
    int64_t n_ps,
    int64_t num_groups,
    int64_t n_suppliers
) {
    auto to_cuda_contig = [](torch::Tensor t) -> torch::Tensor {
        if (!t.is_cuda()) t = t.cuda();
        return t.contiguous();
    };
    
    l_partkey = to_cuda_contig(l_partkey);
    l_suppkey = to_cuda_contig(l_suppkey);
    l_quantity = to_cuda_contig(l_quantity);
    ps_partkey = to_cuda_contig(ps_partkey);
    ps_suppkey = to_cuda_contig(ps_suppkey);
    ps_availqty = to_cuda_contig(ps_availqty);
    s_suppkey = to_cuda_contig(s_suppkey);
    s_row_idx = to_cuda_contig(s_row_idx);
    
    auto group_ids = torch::empty({n_li + n_ps}, torch::dtype(torch::kInt64).device(torch::kCUDA));
    auto sum_qty = torch::zeros({num_groups}, torch::dtype(torch::kFloat64).device(torch::kCUDA));
    auto qual_suppkey = torch::empty({n_ps}, torch::dtype(torch::kInt64).device(torch::kCUDA));
    auto qual_count = torch::zeros({1}, torch::dtype(torch::kInt32).device(torch::kCUDA));
    
    int total_rows = n_li + n_ps;
    int blocks = (total_rows + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    q20_filter_agg_kernel<<<blocks, BLOCK_SIZE>>>(
        l_partkey.data_ptr<int64_t>(),
        l_suppkey.data_ptr<int64_t>(),
        l_quantity.data_ptr<double>(),
        ps_partkey.data_ptr<int64_t>(),
        ps_suppkey.data_ptr<int64_t>(),
        ps_availqty.data_ptr<int64_t>(),
        n_li, n_ps, num_groups,
        group_ids.data_ptr<int64_t>(),
        sum_qty.data_ptr<double>(),
        qual_suppkey.data_ptr<int64_t>(),
        qual_count.data_ptr<int32_t>()
    );
    
    int32_t h_qual_count;
    cudaMemcpy(&h_qual_count, qual_count.data_ptr<int32_t>(), sizeof(int32_t), cudaMemcpyDeviceToHost);
    
    // Deduplicate qualified suppkeys
    auto unique_qual = torch::empty({h_qual_count}, torch::dtype(torch::kInt64).device(torch::kCUDA));
    auto unique_count = torch::zeros({1}, torch::dtype(torch::kInt32).device(torch::kCUDA));
    
    if (h_qual_count > 0) {
        int dedup_blocks = (h_qual_count + BLOCK_SIZE - 1) / BLOCK_SIZE;
        dedup_suppkeys_kernel<<<dedup_blocks, BLOCK_SIZE>>>(
            qual_suppkey.data_ptr<int64_t>(),
            h_qual_count,
            unique_qual.data_ptr<int64_t>(),
            unique_count.data_ptr<int32_t>()
        );
    }
    
    int32_t h_unique_count;
    cudaMemcpy(&h_unique_count, unique_count.data_ptr<int32_t>(), sizeof(int32_t), cudaMemcpyDeviceToHost);
    
    // Filter suppliers
    auto out_row_idx = torch::empty({n_suppliers}, torch::dtype(torch::kInt64).device(torch::kCUDA));
    auto out_count = torch::zeros({1}, torch::dtype(torch::kInt32).device(torch::kCUDA));
    
    if (h_unique_count > 0) {
        int supplier_blocks = (n_suppliers + BLOCK_SIZE - 1) / BLOCK_SIZE;
        filter_suppliers_kernel<<<supplier_blocks, BLOCK_SIZE>>>(
            s_suppkey.data_ptr<int64_t>(),
            s_row_idx.data_ptr<int64_t>(),
            unique_qual.data_ptr<int64_t>(),
            h_unique_count,
            n_suppliers,
            out_row_idx.data_ptr<int64_t>(),
            out_count.data_ptr<int32_t>()
        );
    }
    
    int32_t h_out_count;
    cudaMemcpy(&h_out_count, out_count.data_ptr<int32_t>(), sizeof(int32_t), cudaMemcpyDeviceToHost);
    
    auto result = torch::zeros({std::max(h_out_count, (int32_t)0)}, torch::dtype(torch::kInt64).device(torch::kCUDA));
    if (h_out_count > 0) {
        result = out_row_idx.slice(0, 0, h_out_count).clone();
    }
    
    return {result, h_out_count};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q20_launcher", &q20_launcher, "TPC-H Q20 filter + aggregation (CUDA)");
}
'''

def _load_cuda():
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
        verbose=False,
    )

_EXT = _load_cuda()

def _get_unique_pairs_count(
    ps_partkey: torch.Tensor,
    ps_suppkey: torch.Tensor,
    l_partkey: torch.Tensor,
    l_suppkey: torch.Tensor,
) -> int:
    """Compute number of unique (partkey, suppkey) pairs using GPU."""
    # Combine keys into single int64: partkey in upper 32 bits, suppkey in lower 32 bits
    combine_ps = (ps_partkey.to(torch.int64) << 32) | (ps_suppkey.to(torch.int64) & 0xFFFFFFFF)
    combine_li = (l_partkey.to(torch.int64) << 32) | (l_suppkey.to(torch.int64) & 0xFFFFFFFF)
    combined = torch.cat([combine_ps, combine_li])
    unique_keys = torch.unique(combined)
    return unique_keys.shape[0] * 2  # Oversize to reduce collisions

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
    Core query logic using fused CUDA kernel.
    """
    n_li = l_partkey.shape[0]
    n_ps = ps_partkey.shape[0]
    n_suppliers = s_suppkey.shape[0]
    
    # Compute number of unique groups (oversized hash table)
    num_groups = _get_unique_pairs_count(ps_partkey, ps_suppkey, l_partkey, l_suppkey)
    
    # Ensure contiguous on CPU (kernel will move to GPU)
    def _ensure(t):
        return t.contiguous()
    
    l_partkey = _ensure(l_partkey)
    l_suppkey = _ensure(l_suppkey)
    l_quantity = _ensure(l_quantity)
    ps_partkey = _ensure(ps_partkey)
    ps_suppkey = _ensure(ps_suppkey)
    ps_availqty = _ensure(ps_availqty)
    s_suppkey = _ensure(s_suppkey)
    s_row_idx = _ensure(s_row_idx)
    
    result_indices, count = _EXT.q20_launcher(
        l_partkey, l_suppkey, l_quantity,
        ps_partkey, ps_suppkey, ps_availqty,
        s_suppkey, s_row_idx,
        n_li, n_ps, int(num_groups), n_suppliers
    )
    
    return result_indices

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
                 Uses cuDF for string matching, joins, and small dimension filtering,
                 then a fused CUDA kernel for the hot path: lineitem aggregation + 
                 partsupp filtering against aggregated quantities.
    
    Params:
        name_prefix (str): prefix filter for p_name (LIKE '<prefix>%').
        nation_name (str): nation filter for supplier's nation.
        shipdate_lo (str): inclusive lower bound on l_shipdate.
        shipdate_hi (str): exclusive upper bound on l_shipdate.
    """
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]
    df_partsupp = tables["partsupp"]
    df_part = tables["part"]
    df_lineitem = tables["lineitem"]
    
    # Convert date parameters to epoch days (int32)
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)
    
    # --- Filter part by p_name LIKE 'prefix%' ---
    part_mask = df_part["p_name"].str.startswith(name_prefix)
    filtered_part = df_part[part_mask][["p_partkey"]]
    
    # --- Filter partsupp by ps_partkey IN filtered_part ---
    filtered_partsupp = df_partsupp.merge(
        filtered_part, left_on="ps_partkey", right_on="p_partkey", how="inner"
    )[["ps_partkey", "ps_suppkey", "ps_availqty"]]
    
    # --- Filter lineitem by shipdate range ---
    l_shipdate_days = (df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")
    li_mask = (l_shipdate_days >= shipdate_lo_days) & (l_shipdate_days < shipdate_hi_days)
    filtered_lineitem = df_lineitem[li_mask][["l_partkey", "l_suppkey", "l_quantity"]]
    
    # --- Filter supplier by nation = CANADA ---
    nation_filtered = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supplier_in_nation = df_supplier.merge(
        nation_filtered, left_on="s_nationkey", right_on="n_nationkey", how="inner"
    ).reset_index(drop=True)
    
    # Add a row index column so we can recover s_name / s_address by tensor index
    s_row_idx_series = cudf.Series(range(len(supplier_in_nation))).astype("int64")
    
    # Convert tensors (keep on CPU for now; kernel will move to GPU)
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
    
    # Materialize result via gather on cuDF side
    if selected_idx_t.shape[0] == 0:
        return cudf.DataFrame(columns=["s_name", "s_address"], dtype="object")
    
    selected_idx_cudf = cudf.Series(selected_idx_t.cpu().numpy())
    result = supplier_in_nation.iloc[selected_idx_cudf.to_pandas().tolist()][["s_name", "s_address"]]
    result = result.sort_values("s_name").reset_index(drop=True)
    return result
