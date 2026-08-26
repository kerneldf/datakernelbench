import os
import tempfile
import torch
import cudf
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 1024

__device__ double atomicMinDouble(double* address, double val) {
    unsigned long long int* address_as_ull = (unsigned long long int*)address;
    unsigned long long int old = *address_as_ull, assumed;
    do {
        assumed = old;
        if (__longlong_as_double(assumed) <= val) break;
        old = atomicCAS(address_as_ull, assumed, __double_as_longlong(val));
    } while (assumed != old);
    return __longlong_as_double(old);
}

__global__ void compute_mins_kernel(
    const int64_t* __restrict__ partkeys,
    const double* __restrict__ costs,
    double* __restrict__ d_mins,
    int64_t n
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        int64_t pk = partkeys[idx];
        double c = costs[idx];
        atomicMinDouble(&d_mins[pk], c);
    }
}

__global__ void filter_indices_kernel(
    const int64_t* __restrict__ partkeys,
    const double* __restrict__ costs,
    const double* __restrict__ d_mins,
    int64_t* __restrict__ out_indices,
    int* __restrict__ d_count,
    int64_t n
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        int64_t pk = partkeys[idx];
        double c = costs[idx];
        if (c == d_mins[pk]) {
            int pos = atomicAdd(d_count, 1);
            out_indices[pos] = idx;
        }
    }
}

int q2_launcher(
    torch::Tensor partkeys,
    torch::Tensor costs,
    torch::Tensor d_mins,
    torch::Tensor out_indices,
    torch::Tensor d_count
) {
    TORCH_CHECK(partkeys.is_cuda(), "partkeys must be CUDA");
    TORCH_CHECK(costs.is_cuda(), "costs must be CUDA");
    TORCH_CHECK(d_mins.is_cuda(), "d_mins must be CUDA");
    TORCH_CHECK(out_indices.is_cuda(), "out_indices must be CUDA");
    TORCH_CHECK(d_count.is_cuda(), "d_count must be CUDA");
    
    TORCH_CHECK(partkeys.scalar_type() == torch::kInt64);
    TORCH_CHECK(costs.scalar_type() == torch::kFloat64);
    TORCH_CHECK(d_mins.scalar_type() == torch::kFloat64);
    TORCH_CHECK(out_indices.scalar_type() == torch::kInt64);
    TORCH_CHECK(d_count.scalar_type() == torch::kInt32);

    partkeys = partkeys.contiguous();
    costs = costs.contiguous();
    d_mins = d_mins.contiguous();
    out_indices = out_indices.contiguous();
    d_count = d_count.contiguous();

    int64_t n = partkeys.numel();
    if (n == 0) {
        return 0;
    }

    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;

    // Initialize d_count to 0
    cudaMemset(d_count.data_ptr<int>(), 0, sizeof(int));

    // Pass 1: Compute mins
    compute_mins_kernel<<<blocks, BLOCK_SIZE>>>(
        partkeys.data_ptr<int64_t>(),
        costs.data_ptr<double>(),
        d_mins.data_ptr<double>(),
        n
    );
    cudaDeviceSynchronize();

    // Pass 2: Filter indices
    filter_indices_kernel<<<blocks, BLOCK_SIZE>>>(
        partkeys.data_ptr<int64_t>(),
        costs.data_ptr<double>(),
        d_mins.data_ptr<double>(),
        out_indices.data_ptr<int64_t>(),
        d_count.data_ptr<int>(),
        n
    );
    cudaDeviceSynchronize();

    int count = 0;
    cudaMemcpy(&count, d_count.data_ptr<int>(), sizeof(int), cudaMemcpyDeviceToHost);
    return count;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q2_launcher", &q2_launcher, "TPC-H Q2 Min Cost Filter (CUDA)");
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
    )

_EXT = _load_cuda()

def _query_core(
    partkeys: torch.Tensor,
    costs: torch.Tensor,
    max_partkey: int,
) -> torch.Tensor:
    """
    CUDA-accelerated filter: keeps rows where cost == min(cost) per partkey.
    Returns indices of valid rows.
    """
    n = partkeys.shape[0]
    if n == 0:
        return torch.empty((0,), dtype=torch.int64, device='cpu')
    
    # d_mins initialized to large value
    d_mins = torch.full((max_partkey + 2,), 1e18, dtype=torch.float64, device='cuda')
    out_indices = torch.empty((n,), dtype=torch.int64, device='cuda')
    d_count = torch.zeros((1,), dtype=torch.int32, device='cuda')
    
    count = _EXT.q2_launcher(partkeys, costs, d_mins, out_indices, d_count)
    
    # Copy valid indices to CPU for cuDF iloc
    valid_indices = out_indices[:count].cpu()
    return valid_indices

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
    Description: TPC-H Q2. Finds the supplier in EUROPE offering the lowest supply cost per qualifying part.
                 Uses cuDF for joins/string filters and CUDA for the min-cost-per-part aggregation/filter.
    Params:
        size_val (int): part size filter.
        type_suffix (str): suffix for p_type LIKE match.
        region_name (str): region filter literal.
        limit (int): number of rows to return.
    """
    df_part = tables["part"].reset_index(drop=True)
    df_supplier = tables["supplier"].reset_index(drop=True)
    df_partsupp = tables["partsupp"].reset_index(drop=True)
    df_nation = tables["nation"].reset_index(drop=True)
    df_region = tables["region"].reset_index(drop=True)

    # Step 1: European region keys
    region_mask = (df_region["r_name"] == region_name).fillna(False)
    eu_region_keys = df_region["r_regionkey"][region_mask].to_arrow().to_pylist()

    # Step 2: European nations
    nation_eu = df_nation[df_nation["n_regionkey"].isin(eu_region_keys)].reset_index(drop=True)
    nation_eu_clean = cudf.DataFrame()
    nation_eu_clean["n_nationkey"] = nation_eu["n_nationkey"].reset_index(drop=True)
    nation_eu_clean["n_name"] = nation_eu["n_name"].reset_index(drop=True)

    # Step 3: European suppliers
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

    # Step 4: European partsupp
    eu_supp_keys = supp_eu_clean["s_suppkey"].to_arrow().to_pylist()
    ps_eu_raw = df_partsupp[df_partsupp["ps_suppkey"].isin(eu_supp_keys)].reset_index(drop=True)
    ps_eu = cudf.DataFrame()
    ps_eu["ps_partkey"] = ps_eu_raw["ps_partkey"].reset_index(drop=True)
    ps_eu["ps_suppkey"] = ps_eu_raw["ps_suppkey"].reset_index(drop=True)
    ps_eu["ps_supplycost"] = ps_eu_raw["ps_supplycost"].reset_index(drop=True)

    # Step 5: Filter parts
    parts_f = df_part[df_part["p_size"] == size_val].reset_index(drop=True)
    parts_f = parts_f[parts_f["p_type"].str.endswith(type_suffix)].reset_index(drop=True)
    parts_clean = cudf.DataFrame()
    parts_clean["p_partkey"] = parts_f["p_partkey"].reset_index(drop=True)
    parts_clean["p_mfgr"] = parts_f["p_mfgr"].reset_index(drop=True)

    # Step 6: Join ps_eu + parts (candidates)
    # We need ps_partkey, ps_supplycost, p_mfgr, and supplier info (s_acctbal, s_name, n_name, etc.)
    # Join ps_eu with parts_clean
    cand_ps_part = ps_eu.merge(parts_clean, left_on="ps_partkey", right_on="p_partkey", how="inner").reset_index(drop=True)
    
    # Join with supplier info (supp_eu_named)
    # cand_ps_part has ps_suppkey
    candidates = cand_ps_part.merge(
        supp_eu_named, left_on="ps_suppkey", right_on="s_suppkey", how="inner"
    ).reset_index(drop=True)

    if len(candidates) == 0:
        return cudf.DataFrame(columns=["s_acctbal", "s_name", "n_name", "p_partkey", "p_mfgr", "s_address", "s_phone", "s_comment"])

    # Step 7: CUDA Filter (Min Cost per Part)
    partkeys_t = torch.as_tensor(candidates["ps_partkey"].to_cupy(), dtype=torch.int64)
    costs_t = torch.as_tensor(candidates["ps_supplycost"].to_cupy(), dtype=torch.float64)
    
    max_pk = int(partkeys_t.max().item()) if len(partkeys_t) > 0 else 0
    
    valid_indices = _query_core(partkeys_t, costs_t, max_pk)
    
    if len(valid_indices) == 0:
        return cudf.DataFrame(columns=["s_acctbal", "s_name", "n_name", "p_partkey", "p_mfgr", "s_address", "s_phone", "s_comment"])

    # Step 8: Filter candidates
    candidates = candidates.iloc[valid_indices.cpu().numpy()].reset_index(drop=True)

    # Step 9: Sort and Limit
    candidates = candidates.sort_values(
        by=["s_acctbal", "n_name", "s_name", "p_partkey"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)
    
    candidates = candidates.iloc[:limit].reset_index(drop=True)

    # Step 10: Project final columns
    final = cudf.DataFrame()
    final["s_acctbal"] = candidates["s_acctbal"].reset_index(drop=True)
    final["s_name"] = candidates["s_name"].reset_index(drop=True)
    final["n_name"] = candidates["n_name"].reset_index(drop=True)
    final["p_partkey"] = candidates["p_partkey"].reset_index(drop=True)
    final["p_mfgr"] = candidates["p_mfgr"].reset_index(drop=True)
    final["s_address"] = candidates["s_address"].reset_index(drop=True)
    final["s_phone"] = candidates["s_phone"].reset_index(drop=True)
    final["s_comment"] = candidates["s_comment"].reset_index(drop=True)

    return final
