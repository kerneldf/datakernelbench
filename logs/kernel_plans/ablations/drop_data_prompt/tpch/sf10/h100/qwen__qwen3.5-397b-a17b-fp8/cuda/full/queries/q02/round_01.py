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

#define BLOCK_SIZE 512

__global__ void filter_kernel(
    const double* __restrict__ supplycost,
    const double* __restrict__ min_cost,
    int64_t* __restrict__ valid_indices,
    int* __restrict__ count_out,
    int64_t n
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    // Exact equality check as per reference logic (ps_supplycost == min_supplycost)
    if (supplycost[idx] == min_cost[idx]) {
        int pos = atomicAdd(count_out, 1);
        valid_indices[pos] = idx;
    }
}

std::vector<at::Tensor> q2_launcher(
    at::Tensor supplycost,
    at::Tensor min_cost,
    int64_t n
) {
    TORCH_CHECK(supplycount.is_cuda(), "supplycost must be CUDA");
    TORCH_CHECK(min_cost.is_cuda(), "min_cost must be CUDA");
    TORCH_CHECK(supplycost.scalar_type() == at::kDouble, "supplycost must be Float64");
    TORCH_CHECK(min_cost.scalar_type() == at::kDouble, "min_cost must be Float64");
    TORCH_CHECK(supplycost.numel() == n, "size mismatch supplycost");
    TORCH_CHECK(min_cost.numel() == n, "size mismatch min_cost");

    auto options = supplycost.options();
    // Output buffer for indices (max size n)
    auto valid_indices = torch::empty({n}, options.dtype(torch::kInt64));
    // Device counter for atomic increments
    auto count_dev = torch::zeros({1}, options.dtype(torch::kInt32));

    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    filter_kernel<<<blocks, BLOCK_SIZE>>>(
        supplycost.data_ptr<double>(),
        min_cost.data_ptr<double>(),
        valid_indices.data_ptr<int64_t>(),
        count_dev.data_ptr<int>(),
        n
    );

    // Copy count back to host
    auto count_host = count_dev.cpu();
    
    return {valid_indices, count_host};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q2_launcher", &q2_launcher, "Q2 Filter Kernel");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q2_cuda_")
    cu_path = os.path.join(tmpdir, "_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q2_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )

_EXT = _load_cuda()

def run_query(
    tables: dict[str, cudf.DataFrame],
    size_val: int = 15,
    type_suffix: str = "BRASS",
    region_name: str = "EUROPE",
    limit: int = 100,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT s_acctbal, s_name, n_name, p_partkey, p_mfgr, s_address, s_phone, s_comment
        FROM part, supplier, partsupp, nation, region
        WHERE p_partkey = ps_partkey AND s_suppkey = ps_suppkey AND p_size = 15
          AND p_type LIKE '%BRASS' AND s_nationkey = n_nationkey
          AND n_regionkey = r_regionkey AND r_name = 'EUROPE'
          AND ps_supplycost = (SELECT min(ps_supplycost) FROM partsupp, supplier, nation, region
                               WHERE p_partkey = ps_partkey AND s_suppkey = ps_suppkey
                                 AND s_nationkey = n_nationkey AND n_regionkey = r_regionkey
                                 AND r_name = 'EUROPE')
        ORDER BY s_acctbal DESC, n_name, s_name, p_partkey
        LIMIT 100;
    Description: TPC-H Q2. Optimized with CUDA for final filtering and Torch for numeric sorting.
                 Dimension tables filtered in cuDF. Joins performed in cuDF.
                 Min-cost calculation in cuDF.
                 Final equality filter (supplycost == min_cost) executed in CUDA kernel to avoid 
                 cuDF boolean indexing overhead on large intermediate tables.
                 Numeric sorting executed in Torch on compacted data (multi-key stable sort).
                 String columns projected only for top-K rows to minimize memory movement.
    Params:
        size_val (int): part size filter.
        type_suffix (str): suffix for p_type LIKE match.
        region_name (str): region filter literal.
        limit (int): number of rows to return.
    """
    df_part = tables["part"]
    df_supplier = tables["supplier"]
    df_partsupp = tables["partsupp"]
    df_nation = tables["nation"]
    df_region = tables["region"]

    # 1. Filter Region
    region_mask = df_region["r_name"] == region_name
    eu_region_keys = df_region.loc[region_mask, "r_regionkey"]

    # 2. Filter Nation
    nation_eu = df_nation[df_nation["n_regionkey"].isin(eu_region_keys)]
    nation_eu = nation_eu[["n_nationkey", "n_name"]].reset_index(drop=True)

    # 3. Filter Supplier
    eu_nation_keys = nation_eu["n_nationkey"]
    supp_eu = df_supplier[df_supplier["s_nationkey"].isin(eu_nation_keys)]
    supp_eu = supp_eu[["s_suppkey", "s_name", "s_address", "s_phone", "s_acctbal", "s_comment", "s_nationkey"]].reset_index(drop=True)

    # 4. Filter Part
    parts_f = df_part[(df_part["p_size"] == size_val) & (df_part["p_type"].str.endswith(type_suffix))]
    parts_f = parts_f[["p_partkey", "p_mfgr"]].reset_index(drop=True)

    # 5. Join Partsupp + Part
    ps_part = df_partsupp.merge(parts_f, left_on="ps_partkey", right_on="p_partkey", how="inner")

    # 6. Join + Supplier
    ps_part_supp = ps_part.merge(supp_eu, left_on="ps_suppkey", right_on="s_suppkey", how="inner")

    # 7. Join + Nation (for n_name)
    candidates = ps_part_supp.merge(nation_eu, left_on="s_nationkey", right_on="n_nationkey", how="inner")
    
    # 8. Compute Min Cost per ps_partkey
    min_cost_df = candidates.groupby("ps_partkey", as_index=False)["ps_supplycost"].min()
    min_cost_df = min_cost_df.rename(columns={"ps_supplycost": "min_supplycost"})

    # 9. Merge Min Cost back
    candidates = candidates.merge(min_cost_df, on="ps_partkey", how="inner")
    
    # Reset index for clean iloc mapping to tensor indices
    candidates = candidates.reset_index(drop=True)
    n_rows = len(candidates)
    
    if n_rows == 0:
        return cudf.DataFrame(columns=["s_acctbal", "s_name", "n_name", "p_partkey", "p_mfgr", "s_address", "s_phone", "s_comment"])

    # 10. Prepare Tensors for CUDA
    # Convert strings to category codes for sorting in Torch
    candidates["n_name_cat"] = candidates["n_name"].astype("category").cat.codes.astype("int32")
    candidates["s_name_cat"] = candidates["s_name"].astype("category").cat.codes.astype("int32")
    
    supplycost_t = torch.as_tensor(candidates["ps_supplycost"].to_cupy(), dtype=torch.float64)
    min_cost_t = torch.as_tensor(candidates["min_supplycost"].to_cupy(), dtype=torch.float64)
    acctbal_t = torch.as_tensor(candidates["s_acctbal"].to_cupy(), dtype=torch.float64)
    n_code_t = torch.as_tensor(candidates["n_name_cat"].to_cupy(), dtype=torch.int32)
    s_code_t = torch.as_tensor(candidates["s_name_cat"].to_cupy(), dtype=torch.int32)
    pkey_t = torch.as_tensor(candidates["ps_partkey"].to_cupy(), dtype=torch.int64)
    
    # 11. CUDA Filter (supplycost == min_cost)
    valid_indices_t, count_t = _EXT.q2_launcher(supplycost_t, min_cost_t, n_rows)
    valid_count = int(count_t.item())
    
    if valid_count == 0:
        return cudf.DataFrame(columns=["s_acctbal", "s_name", "n_name", "p_partkey", "p_mfgr", "s_address", "s_phone", "s_comment"])

    valid_indices_t = valid_indices_t[:valid_count].contiguous()
    
    # 12. Gather Valid Rows to Torch Tensors
    acctbal_valid = acctbal_t[valid_indices_t]
    n_code_valid = n_code_t[valid_indices_t]
    s_code_valid = s_code_t[valid_indices_t]
    pkey_valid = pkey_t[valid_indices_t]
    
    # 13. Sort in Torch (Multi-key Lexsort via stable argsort)
    # Order: s_acctbal DESC, n_name ASC, s_name ASC, p_partkey ASC
    # Sort from least significant to most significant
    sort_idx = torch.arange(valid_count, dtype=torch.int64, device=acctbal_valid.device)
    
    # 1. p_partkey ASC
    sort_idx = sort_idx[torch.argsort(pkey_valid[sort_idx], stable=True)]
    # 2. s_name ASC
    sort_idx = sort_idx[torch.argsort(s_code_valid[sort_idx], stable=True)]
    # 3. n_name ASC
    sort_idx = sort_idx[torch.argsort(n_code_valid[sort_idx], stable=True)]
    # 4. s_acctbal DESC
    sort_idx = sort_idx[torch.argsort(acctbal_valid[sort_idx], stable=True, descending=True)]
    
    # 14. Select Top K
    k = min(limit, valid_count)
    final_sort_idx = sort_idx[:k]
    
    # Map back to original candidates indices
    final_candidates_idx = valid_indices_t[final_sort_idx].cpu().numpy()
    
    # 15. Construct Final DataFrame
    final_df = candidates.iloc[final_candidates_idx].reset_index(drop=True)
    
    result = cudf.DataFrame()
    result["s_acctbal"] = final_df["s_acctbal"]
    result["s_name"] = final_df["s_name"]
    result["n_name"] = final_df["n_name"]
    result["p_partkey"] = final_df["ps_partkey"]
    result["p_mfgr"] = final_df["p_mfgr"]
    result["s_address"] = final_df["s_address"]
    result["s_phone"] = final_df["s_phone"]
    result["s_comment"] = final_df["s_comment"]
    
    return result
