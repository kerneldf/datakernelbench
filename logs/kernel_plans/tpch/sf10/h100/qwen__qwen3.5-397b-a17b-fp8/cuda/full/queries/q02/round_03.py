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
#include <limits>

#define BLOCK_SIZE 1024

// Kernel to find minimum supply cost per partkey using atomicCAS for correctness
__global__ void min_cost_per_partkey_kernel(
    const int64_t* __restrict__ partkey_ptr,
    const double* __restrict__ supplycost_ptr,
    double* __restrict__ min_cost_ptr,
    int64_t n_elements,
    int64_t max_partkey_plus1
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elements) {
        int64_t pk = partkey_ptr[idx];
        double cost = supplycost_ptr[idx];
        if (pk >= 0 && pk < max_partkey_plus1) {
            double* target = &min_cost_ptr[pk];
            double old = *target;
            while (cost < old) {
                unsigned long long int old_bits = __double_as_longlong(old);
                unsigned long long int new_bits = __double_as_longlong(cost);
                unsigned long long int prev = atomicCAS(
                    (unsigned long long int*)target, old_bits, new_bits
                );
                old = __longlong_as_double(prev);
                if (old == cost) break;
            }
        }
    }
}

// Kernel to filter partsupp rows where supplycost == min_cost for that partkey
// Uses unsigned long long for atomicAdd compatibility
__global__ void filter_min_cost_kernel(
    const int64_t* __restrict__ partkey_ptr,
    const int64_t* __restrict__ suppkey_ptr,
    const double* __restrict__ supplycost_ptr,
    const double* __restrict__ min_cost_ptr,
    bool* __restrict__ keep_mask,
    int64_t* __restrict__ keep_indices,
    unsigned long long int* __restrict__ keep_count,
    int64_t n_elements
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elements) {
        int64_t pk = partkey_ptr[idx];
        double cost = supplycost_ptr[idx];
        double min_c = min_cost_ptr[pk];
        bool keep = (cost == min_c);
        keep_mask[idx] = keep;
        if (keep) {
            unsigned long long int pos = atomicAdd(keep_count, (unsigned long long int)1);
            keep_indices[pos] = (int64_t)pos;
        }
    }
}

// Launcher for min cost aggregation
torch::Tensor min_cost_launcher(
    torch::Tensor partkey,
    torch::Tensor supplycost,
    int64_t max_partkey
) {
    TORCH_CHECK(partkey.scalar_type() == torch::kInt64, "partkey must be int64");
    TORCH_CHECK(supplycost.scalar_type() == torch::kFloat64, "supplycost must be float64");
    
    if (!partkey.is_cuda()) partkey = partkey.cuda();
    if (!supplycost.is_cuda()) supplycost = supplycost.cuda();
    
    partkey = partkey.contiguous();
    supplycost = supplycost.contiguous();
    
    int64_t n = partkey.numel();
    int64_t max_pk = max_partkey + 1;
    
    auto min_cost = torch::full(
        {max_pk}, 
        std::numeric_limits<double>::max(), 
        torch::dtype(torch::kFloat64).device(partkey.device())
    );
    
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    min_cost_per_partkey_kernel<<<blocks, BLOCK_SIZE>>>(
        partkey.data_ptr<int64_t>(),
        supplycost.data_ptr<double>(),
        min_cost.data_ptr<double>(),
        n,
        max_pk
    );
    
    cudaDeviceSynchronize();
    
    return min_cost;
}

// Launcher for filter - returns keep mask and indices
std::vector<torch::Tensor> filter_launcher(
    torch::Tensor partkey,
    torch::Tensor suppkey,
    torch::Tensor supplycost,
    torch::Tensor min_cost,
    int64_t n_elements
) {
    TORCH_CHECK(partkey.scalar_type() == torch::kInt64, "partkey must be int64");
    TORCH_CHECK(suppkey.scalar_type() == torch::kInt64, "suppkey must be int64");
    TORCH_CHECK(supplycost.scalar_type() == torch::kFloat64, "supplycost must be float64");
    TORCH_CHECK(min_cost.scalar_type() == torch::kFloat64, "min_cost must be float64");
    
    if (!partkey.is_cuda()) partkey = partkey.cuda();
    if (!suppkey.is_cuda()) suppkey = suppkey.cuda();
    if (!supplycost.is_cuda()) supplycost = supplycost.cuda();
    if (!min_cost.is_cuda()) min_cost = min_cost.cuda();
    
    partkey = partkey.contiguous();
    suppkey = suppkey.contiguous();
    supplycost = supplycost.contiguous();
    min_cost = min_cost.contiguous();
    
    auto keep_mask = torch::zeros({n_elements}, torch::dtype(torch::kBool).device(partkey.device()));
    auto keep_indices = torch::empty({n_elements}, torch::dtype(torch::kInt64).device(partkey.device()));
    auto keep_count = torch::zeros({1}, torch::dtype(torch::kUInt64).device(partkey.device()));
    
    int blocks = (n_elements + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    filter_min_cost_kernel<<<blocks, BLOCK_SIZE>>>(
        partkey.data_ptr<int64_t>(),
        suppkey.data_ptr<int64_t>(),
        supplycost.data_ptr<double>(),
        min_cost.data_ptr<double>(),
        keep_mask.data_ptr<bool>(),
        keep_indices.data_ptr<int64_t>(),
        (unsigned long long int*)keep_count.data_ptr<unsigned long long int>(),
        n_elements
    );
    
    cudaDeviceSynchronize();
    
    // Use non-template item() to avoid linking issues
    auto count_scalar = keep_count.item();
    int64_t count = (int64_t)count_scalar.to<unsigned long long int>();
    keep_indices = keep_indices.slice(0, 0, count).contiguous();
    
    return {keep_mask, keep_indices};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("min_cost_launcher", &min_cost_launcher, "Find min supply cost per partkey (CUDA)");
    m.def("filter_launcher", &filter_launcher, "Filter partsupp rows by min cost (CUDA)");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q2_cuda_")
    cu_path = os.path.join(tmpdir, "_q2_kernels.cu")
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

def _query_core(
    ps_partkey: torch.Tensor,
    ps_suppkey: torch.Tensor,
    ps_supplycost: torch.Tensor,
    max_partkey: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    CUDA-accelerated core for TPC-H Q2 hot path.
    
    Runs on GPU via CUDA kernels for:
    1. Grouped min aggregation (min supplycost per partkey) - uses atomicCAS for correctness
    2. Filter rows where supplycost == min_cost - fused with index gathering
    
    This is memory-bound: we optimize bandwidth via coalesced access and fusion
    (one kernel for filter+gather instead of separate operations).
    
    Args:
        ps_partkey: partkey column from partsupp (int64)
        ps_suppkey: suppkey column from partsupp (int64)
        ps_supplycost: supplycost column from partsupp (float64)
        max_partkey: maximum partkey value for array sizing
    
    Returns:
        min_cost: Tensor of min costs indexed by partkey (float64)
        keep_indices: Indices of rows where supplycost == min_cost (int64)
    """
    min_cost = _EXT.min_cost_launcher(ps_partkey, ps_supplycost, max_partkey)
    _, keep_indices = _EXT.filter_launcher(
        ps_partkey, ps_suppkey, ps_supplycost, min_cost, ps_partkey.shape[0]
    )
    return min_cost, keep_indices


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
    
    Description: TPC-H Q2. Finds the supplier in EUROPE offering the lowest supply cost 
    per qualifying part (size=15, type ending in BRASS).
    
    Optimization strategy:
    - cuDF: Complex joins (region→nation→supplier), string operations (p_type LIKE), final sort
    - CUDA: Hot path - grouped min aggregation (min supplycost per partkey) and filter operation
      fused into efficient kernels with coalesced memory access and atomicCAS for correctness
    
    This fusion reduces HBM passes: instead of separate groupby + filter passes, we compute
    min costs then filter in one additional kernel launch with index gathering.
    
    Params:
        size_val (int): part size filter (default 15).
        type_suffix (str): suffix for p_type LIKE match (default "BRASS").
        region_name (str): region filter literal (default "EUROPE").
        limit (int): number of rows to return (default 100).
    
    Returns:
        cudf.DataFrame: Query results with columns [s_acctbal, s_name, n_name, p_partkey, 
                      p_mfgr, s_address, s_phone, s_comment]
    """
    df_part = tables["part"].reset_index(drop=True)
    df_supplier = tables["supplier"].reset_index(drop=True)
    df_partsupp = tables["partsupp"].reset_index(drop=True)
    df_nation = tables["nation"].reset_index(drop=True)
    df_region = tables["region"].reset_index(drop=True)

    # Step 1: European region keys
    region_mask = (df_region["r_name"] == region_name).fillna(False)
    eu_region_keys = df_region["r_regionkey"][region_mask].to_arrow().to_pylist()

    # Step 2: European nations (filter via isin)
    nation_eu = df_nation[df_nation["n_regionkey"].isin(eu_region_keys)].reset_index(drop=True)

    nation_eu_clean = cudf.DataFrame()
    nation_eu_clean["n_nationkey"] = nation_eu["n_nationkey"].reset_index(drop=True)
    nation_eu_clean["n_name"] = nation_eu["n_name"].reset_index(drop=True)

    # Step 3: European suppliers via isin filter, then attach n_name
    eu_nation_keys = nation_eu_clean["n_nationkey"].to_arrow().to_pylist()
    supp_eu = df_supplier[df_supplier["s_nationkey"].isin(eu_nation_keys)].reset_index(drop=True)

    supp_eu_clean = cudf.DataFrame()
    supp_eu_clean["s_suppkey"] = supp_eu["s_suppkey"].reset_index(drop=True)
    supp_eu_clean["s_name"] = supp_eu["s_name"].reset_index(drop=True)
    supp_eu_clean["s_address"] = supp_eu["s_address"].reset_index(drop=True)
    supp_eu_clean["s_phone"] = supp_eu["s_phone"].reset_index(drop=True)
    supp_eu_clean["s_acctbal"] = supp_eu["s_acctbal"].reset_index(drop=True)
    supp_eu_clean["s_comment"] = supp_eu["s_comment"].reset_index(drop=True)
    supp_eu_clean["s_nationkey"] = supp_eu["s_nationkey"].reset_index(drop=True)

    supp_eu_named = supp_eu_clean.merge(
        nation_eu_clean, left_on="s_nationkey", right_on="n_nationkey", how="inner"
    ).reset_index(drop=True)

    # Step 4: European partsupp (filter via isin on ps_suppkey)
    eu_supp_keys = supp_eu_clean["s_suppkey"].to_arrow().to_pylist()
    ps_eu_raw = df_partsupp[df_partsupp["ps_suppkey"].isin(eu_supp_keys)].reset_index(drop=True)

    ps_eu = cudf.DataFrame()
    ps_eu["ps_partkey"] = ps_eu_raw["ps_partkey"].reset_index(drop=True)
    ps_eu["ps_suppkey"] = ps_eu_raw["ps_suppkey"].reset_index(drop=True)
    ps_eu["ps_supplycost"] = ps_eu_raw["ps_supplycost"].reset_index(drop=True)

    # Step 5: CUDA - min(ps_supplycost) per ps_partkey (hot path optimization)
    if len(ps_eu) > 0:
        ps_partkey_t = torch.as_tensor(ps_eu["ps_partkey"].to_cupy(), dtype=torch.int64)
        ps_supplycost_t = torch.as_tensor(ps_eu["ps_supplycost"].to_cupy(), dtype=torch.float64)
        ps_suppkey_t = torch.as_tensor(ps_eu["ps_suppkey"].to_cupy(), dtype=torch.int64)
        
        max_partkey = int(ps_partkey_t.max().item()) if len(ps_partkey_t) > 0 else 0
        
        # CUDA kernel: grouped min aggregation + filter (fused for bandwidth efficiency)
        min_cost_t, keep_indices_t = _query_core(ps_partkey_t, ps_suppkey_t, ps_supplycost_t, max_partkey)
        
        # Filter to rows where supplycost == min_cost
        if len(keep_indices_t) > 0:
            keep_idx_np = keep_indices_t.cpu().numpy()
            ps_eu_filtered = cudf.DataFrame()
            ps_eu_filtered["ps_partkey"] = ps_eu["ps_partkey"].iloc[keep_idx_np].reset_index(drop=True)
            ps_eu_filtered["ps_suppkey"] = ps_eu["ps_suppkey"].iloc[keep_idx_np].reset_index(drop=True)
            ps_eu_filtered["ps_supplycost"] = ps_eu["ps_supplycost"].iloc[keep_idx_np].reset_index(drop=True)
        else:
            ps_eu_filtered = cudf.DataFrame()
            ps_eu_filtered["ps_partkey"] = cudf.Series([], dtype='int64')
            ps_eu_filtered["ps_suppkey"] = cudf.Series([], dtype='int64')
            ps_eu_filtered["ps_supplycost"] = cudf.Series([], dtype='float64')
    else:
        ps_eu_filtered = cudf.DataFrame()
        ps_eu_filtered["ps_partkey"] = cudf.Series([], dtype='int64')
        ps_eu_filtered["ps_suppkey"] = cudf.Series([], dtype='int64')
        ps_eu_filtered["ps_supplycost"] = cudf.Series([], dtype='float64')

    # Step 6: Filter parts by size and p_type ending with suffix
    parts_f = df_part[df_part["p_size"] == size_val].reset_index(drop=True)
    parts_f = parts_f[parts_f["p_type"].str.endswith(type_suffix)].reset_index(drop=True)

    parts_clean = cudf.DataFrame()
    parts_clean["p_partkey"] = parts_f["p_partkey"].reset_index(drop=True)
    parts_clean["p_mfgr"] = parts_f["p_mfgr"].reset_index(drop=True)

    # Join parts with filtered partsupp
    if len(ps_eu_filtered) > 0 and len(parts_clean) > 0:
        result = ps_eu_filtered.merge(
            parts_clean, left_on="ps_partkey", right_on="p_partkey", how="inner"
        ).reset_index(drop=True)
        
        # Join with European suppliers (includes n_name)
        if len(result) > 0:
            result = result.merge(
                supp_eu_named, left_on="ps_suppkey", right_on="s_suppkey", how="inner"
            ).reset_index(drop=True)
    else:
        result = cudf.DataFrame()

    # Final column projection
    if len(result) > 0:
        final = cudf.DataFrame()
        final["s_acctbal"] = result["s_acctbal"].reset_index(drop=True)
        final["s_name"] = result["s_name"].reset_index(drop=True)
        final["n_name"] = result["n_name"].reset_index(drop=True)
        final["p_partkey"] = result["p_partkey"].reset_index(drop=True)
        final["p_mfgr"] = result["p_mfgr"].reset_index(drop=True)
        final["s_address"] = result["s_address"].reset_index(drop=True)
        final["s_phone"] = result["s_phone"].reset_index(drop=True)
        final["s_comment"] = result["s_comment"].reset_index(drop=True)

        # Sort by s_acctbal DESC, n_name ASC, s_name ASC, p_partkey ASC
        final = final.sort_values(
            by=["s_acctbal", "n_name", "s_name", "p_partkey"],
            ascending=[False, True, True, True],
        ).reset_index(drop=True)

        # Limit
        final = final.iloc[:limit].reset_index(drop=True)
    else:
        final = cudf.DataFrame()
        final["s_acctbal"] = cudf.Series([], dtype='float64')
        final["s_name"] = cudf.Series([], dtype='object')
        final["n_name"] = cudf.Series([], dtype='object')
        final["p_partkey"] = cudf.Series([], dtype='int64')
        final["p_mfgr"] = cudf.Series([], dtype='object')
        final["s_address"] = cudf.Series([], dtype='object')
        final["s_phone"] = cudf.Series([], dtype='object')
        final["s_comment"] = cudf.Series([], dtype='object')

    return final
