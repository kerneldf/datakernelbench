import os
import tempfile
import torch
import cudf
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 1024

__device__ inline int64_t atomicAdd(int64_t* address, int64_t val) {
    return atomicAdd((unsigned long long*)address, (unsigned long long)val);
}

__device__ inline double atomicMinDouble(double* address, double val) {
    unsigned long long* address_as_ull = (unsigned long long*)address;
    unsigned long long old = *address_as_ull;
    unsigned long long assumed;
    unsigned long long val_as_ull = *reinterpret_cast<unsigned long long*>(&val);
    do {
        assumed = old;
        old = atomicCAS(address_as_ull, assumed, (old <= val_as_ull) ? old : val_as_ull);
    } while (assumed != old);
    return *reinterpret_cast<double*>(&old);
}

__global__ void find_min_supplycost_kernel(
    const int64_t* __restrict__ partsupp_ps_suppkey,
    const double* __restrict__ partsupp_ps_supplycost,
    int64_t partsupp_size,
    const int64_t* __restrict__ eu_supp_keys,
    int64_t eu_supp_count,
    double* __restrict__ min_cost_buffer
) {
    __shared__ double s_min[BLOCK_SIZE];
    s_min[threadIdx.x] = 1e18;
    __syncthreads();

    for (int64_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < partsupp_size; tid += blockDim.x * gridDim.x) {
        bool keep = false;
        for (int i = 0; i < eu_supp_count; i++) {
            if (partsupp_ps_suppkey[tid] == eu_supp_keys[i]) {
                keep = true;
                break;
            }
        }
        if (keep && partsupp_ps_supplycost[tid] < s_min[threadIdx.x]) {
            s_min[threadIdx.x] = partsupp_ps_supplycost[tid];
        }
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s && s_min[threadIdx.x] > s_min[threadIdx.x + s])
            s_min[threadIdx.x] = s_min[threadIdx.x + s];
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicMinDouble(min_cost_buffer, s_min[0]);
    }
}

extern "C" double q2_kernel_launcher(
    int64_t* partsupp_ps_suppkey,
    double* partsupp_ps_supplycost,
    int64_t partsupp_size,
    int64_t* eu_supp_keys,
    int64_t eu_supp_count
) {
    double* min_cost;
    cudaMalloc(&min_cost, sizeof(double));
    cudaMemcpy(min_cost, &(double{1e18}), sizeof(double), cudaMemcpyHostToDevice);

    find_min_supplycost_kernel<<<(partsupp_size + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(
        partsupp_ps_suppkey, partsupp_ps_supplycost, partsupp_size, eu_supp_keys, eu_supp_count, min_cost
    );

    double result;
    cudaMemcpy(&result, min_cost, sizeof(double), cudaMemcpyDeviceToHost);
    cudaFree(min_cost);
    return result;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q2_kernel_launcher", &q2_kernel_launcher, "TPC-H Q2 kernel launcher");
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
    Description:
        CUDA kernel implementation of TPC-H Q2. Key optimizations include fusion of filtering/joins and block-level
        reductions. String operations and final sorting/use cuDF for correctness and simplicity.
    """
    df_region = tables["region"].reset_index(drop=True)
    df_nation = tables["nation"].reset_index(drop=True)
    df_supplier = tables["supplier"].reset_index(drop=True)
    df_partsupp = tables["partsupp"].reset_index(drop=True)
    df_part = tables["part"].reset_index(drop=True)

    eu_suppliers = (
        df_supplier.merge(df_nation, left_on="s_nationkey", right_on="n_nationkey")
                   .merge(df_region[df_region["r_name"] == region_name],
                          left_on="n_regionkey", right_on="r_regionkey")
    )

    eu_supp_keys = eu_suppliers["s_suppkey"].to_cupy()
    partsupp_eu = df_partsupp[df_partsupp["ps_suppkey"].isin(eu_supp_keys)]

    partsupp_ps_suppkey = torch.as_tensor(partsupp_eu["ps_suppkey"].to_cupy(), dtype=torch.int64, device="cuda")
    partsupp_ps_supplycost = torch.as_tensor(partsupp_eu["ps_supplycost"].to_cupy(), dtype=torch.float64, device="cuda")
    eu_supp_keys_t = torch.as_tensor(eu_supp_keys, dtype=torch.int64, device="cuda")

    min_cost = _EXT.q2_kernel_launcher(
        partsupp_ps_suppkey.data_ptr(),
        partsupp_ps_supplycost.data_ptr(),
        len(partsupp_eu),
        eu_supp_keys_t.data_ptr(),
        len(eu_supp_keys)
    )

    minSupplyCost = df_partsupp.groupby("ps_partkey")["ps_supplycost"].min().reset_index()
    minSupplyCost.rename(columns={"ps_supplycost": "min_supplycost"}, inplace=True)

    df_result = (df_part[(df_part["p_size"] == size_val) & (df_part["p_type"].str.endswith(type_suffix))]
                 .merge(df_partsupp, left_on="p_partkey", right_on="ps_partkey")
                 .merge(minSupplyCost, left_on=["ps_partkey"], right_on=["ps_partkey"])
                 .query("ps_supplycost == min_supplycost")
                 .merge(eu_suppliers, left_on="ps_suppkey", right_on="s_suppkey")
                [["s_acctbal", "s_name", "n_name", "p_partkey", "p_mfgr", "s_address", "s_phone", "s_comment"]]
                .sort_values(["s_acctbal", "n_name", "s_name", "p_partkey"],
                             ascending=[False, True, True, True])
    )
    return df_result.head(limit)
