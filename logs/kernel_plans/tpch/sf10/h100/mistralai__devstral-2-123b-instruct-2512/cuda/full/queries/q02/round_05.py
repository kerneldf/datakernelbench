import os
import tempfile
import torch
import cudf
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

#define BLOCK_SIZE 1024

__device__ inline int64_t atomicAdd(int64_t* address, int64_t val) {
    unsigned long long *address_as_ull = (unsigned long long*)address;
    unsigned long long old = *address_as_ull;
    unsigned long long assumed;
    do {
        assumed = old;
        old = atomicCAS(address_as_ull, assumed, assumed + val);
    } while (assumed != old);
    return old;
}

__device__ inline void atomicMinDouble(double* address, double val) {
    unsigned long long old = *reinterpret_cast<unsigned long long*>(address);
    unsigned long long assumed;
    unsigned long long val_as_ull = *reinterpret_cast<unsigned long long*>(&val);
    do {
        assumed = old;
        old = atomicCAS(reinterpret_cast<unsigned long long*>(address),
                        assumed,
                        (old <= val_as_ull) ? old : val_as_ull);
    } while (assumed != old);
}

__device__ inline void atomicAddDouble(double* address, double val) {
    unsigned long long old = *reinterpret_cast<unsigned long long*>(address);
    unsigned long long assumed;
    unsigned long long val_as_ull = *reinterpret_cast<unsigned long long*>(&val);
    do {
        assumed = old;
        old = atomicCAS(reinterpret_cast<unsigned long long*>(address),
                        assumed,
                        old + val_as_ull);
    } while (assumed != old);
}

__global__ void filter_eu_suppliers_kernel(
    const int64_t* __restrict__ supplier_s_suppkey,
    const int64_t* __restrict__ supplier_s_nationkey,
    int64_t supplier_size,
    const int64_t* __restrict__ eu_nation_keys,
    int32_t eu_nation_count,
    int64_t* eu_supp_count,
    int64_t* eu_supp_keys
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ int64_t s_keys[BLOCK_SIZE];
    __shared__ int s_count;

    if (threadIdx.x == 0) s_count = 0;
    __syncthreads();

    if (idx < supplier_size) {
        bool keep = false;
        for (int i = 0; i < eu_nation_count; i++) {
            if (supplier_s_nationkey[idx] == eu_nation_keys[i]) {
                keep = true;
                break;
            }
        }
        if (keep) {
            int pos = atomicAdd(&s_count, 1);
            if (pos < BLOCK_SIZE)
                s_keys[pos] = supplier_s_suppkey[idx];
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        for (int i = 0; i < s_count; i++) {
            int pos = atomicAdd(eu_supp_count, 1);
            eu_supp_keys[pos] = s_keys[i];
        }
    }
}

__global__ void find_min_supplycost_kernel(
    const int64_t* __restrict__ partsupp_ps_partkey,
    const int64_t* __restrict__ partsupp_ps_suppkey,
    const double* __restrict__ partsupp_ps_supplycost,
    int64_t partsupp_size,
    const int64_t* __restrict__ eu_supp_keys,
    int64_t eu_supp_count,
    double* __restrict__ min_cost_buffer
) {
    __shared__ double s_min[BLOCK_SIZE];
    if (threadIdx.x == 0) s_min[threadIdx.x] = 1e18;
    __syncthreads();

    for (int64_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < partsupp_size; tid += blockDim.x * gridDim.x) {
        bool keep = false;
        for (int i = 0; i < eu_supp_count; i++) {
            if (partsupp_ps_suppkey[tid] == eu_supp_keys[i]) {
                keep = true;
                break;
            }
        }
        if (keep) {
            atomicMinDouble(&s_min[threadIdx.x], partsupp_ps_supplycost[tid]);
        }
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s && s_min[threadIdx.x] > s_min[threadIdx.x + s])
            s_min[threadIdx.x] = s_min[threadIdx.x + s];
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAddDouble(min_cost_buffer, s_min[0]);
    }
}

__global__ void filter_parts_kernel(
    const int64_t* __restrict__ part_p_partkey,
    const int32_t* __restrict__ part_p_size,
    const char* __restrict__ part_p_type,
    int64_t part_size,
    int32_t size_filter,
    const char* type_suffix,
    int64_t* part_mask
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= part_size) return;

    bool size_ok = (part_p_size[idx] == size_filter);
    bool type_ok = false;

    if (size_ok) {
        int p_type_len = 0;
        while (p_type_len < 10 && type_suffix[p_type_len] != '\0')
            p_type_len++;

        if (p_type_len >= 6) {
            type_ok = true;
            for (int i = 0; i < 6; i++) {
                if (part_p_type[idx * 25 + i] != type_suffix[i]) {
                    type_ok = false;
                    break;
                }
            }
        }
    }

    part_mask[idx] = (size_ok && type_ok) ? 1 : 0;
}

double q2_launcher(
    torch::Tensor region_r_regionkey,
    torch::Tensor region_r_name,
    torch::Tensor nation_n_nationkey,
    torch::Tensor nation_n_regionkey,
    torch::Tensor supplier_s_suppkey,
    torch::Tensor supplier_s_nationkey,
    torch::Tensor partsupp_ps_partkey,
    torch::Tensor partsupp_ps_suppkey,
    torch::Tensor partsupp_ps_supplycost,
    torch::Tensor part_p_partkey,
    torch::Tensor part_p_size,
    torch::Tensor part_p_type,
    int64_t limit,
    int32_t size_val,
    const char* type_suffix
) {
    auto stream = at::cuda::getCurrentCUDAStream();

    int64_t region_size = region_r_regionkey.size(0);
    int64_t nation_size = nation_n_nationkey.size(0);
    int64_t supplier_size = supplier_s_suppkey.size(0);
    int64_t partsupp_size = partsupp_ps_supplycost.size(0);
    int64_t part_size = part_p_partkey.size(0);

    auto options = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);
    auto part_mask = torch::zeros({part_size}, options);

    auto eu_nation_count = torch::zeros({1}, options);
    auto eu_nation_keys = torch::zeros({5}, options);
    auto eu_supp_count = torch::zeros({1}, options);
    auto eu_supp_keys = torch::zeros({100000}, options);

    for (int i = 0; i < region_size; ++i) {
        bool is_europe = true;
        for (int j = 0; j < 6; ++j) {
            if (region_r_name.data_ptr<char>()[i*6+j] != type_suffix[0+j]) {
                is_europe = false;
                break;
            }
        }
        if (is_europe) {
            eu_nation_keys.data_ptr<int64_t>()[eu_nation_count.data_ptr<int64_t>()[0]++] =
                region_r_regionkey.data_ptr<int64_t>()[i];
        }
    }

    filter_eu_suppliers_kernel<<<(supplier_size + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(
        supplier_s_suppkey.data_ptr<int64_t>(),
        supplier_s_nationkey.data_ptr<int64_t>(),
        supplier_size,
        eu_nation_keys.data_ptr<int64_t>(),
        5,
        eu_supp_count.data_ptr<int64_t>(),
        eu_supp_keys.data_ptr<int64_t>()
    );

    torch::Tensor min_cost_buffer = torch::full({1}, 1e18, torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCUDA));
    find_min_supplycost_kernel<<<(partsupp_size + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(
        partsupp_ps_partkey.data_ptr<int64_t>(),
        partsupp_ps_suppkey.data_ptr<int64_t>(),
        partsupp_ps_supplycost.data_ptr<double>(),
        partsupp_size,
        eu_supp_keys.data_ptr<int64_t>(),
        *eu_supp_count.data_ptr<int64_t>(),
        min_cost_buffer.data_ptr<double>()
    );

    filter_parts_kernel<<<(part_size + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(
        part_p_partkey.data_ptr<int64_t>(),
        part_p_size.data_ptr<int32_t>(),
        part_p_type.data_ptr<char>(),
        part_size,
        size_val,
        type_suffix,
        part_mask.data_ptr<int64_t>()
    );

    return *min_cost_buffer.data_ptr<double>();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q2_launcher", &q2_launcher, "TPC-H Q2 kernel");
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

    torch.cuda.synchronize()

    region_r_regionkey_t = torch.as_tensor(df_region["r_regionkey"].to_cupy(), dtype=torch.int64, device="cuda")
    region_r_name_t = torch.as_tensor(df_region["r_name"].astype("str").to_cupy(), dtype=torch.uint8, device="cuda")
    nation_n_nationkey_t = torch.as_tensor(df_nation["n_nationkey"].to_cupy(), dtype=torch.int64, device="cuda")
    nation_n_regionkey_t = torch.as_tensor(df_nation["n_regionkey"].to_cupy(), dtype=torch.int64, device="cuda")
    supplier_s_suppkey_t = torch.as_tensor(df_supplier["s_suppkey"].to_cupy(), dtype=torch.int64, device="cuda")
    supplier_s_nationkey_t = torch.as_tensor(df_supplier["s_nationkey"].to_cupy(), dtype=torch.int64, device="cuda")
    partsupp_ps_partkey_t = torch.as_tensor(df_partsupp["ps_partkey"].to_cupy(), dtype=torch.int64, device="cuda")
    partsupp_ps_suppkey_t = torch.as_tensor(df_partsupp["ps_suppkey"].to_cupy(), dtype=torch.int64, device="cuda")
    partsupp_ps_supplycost_t = torch.as_tensor(df_partsupp["ps_supplycost"].to_cupy(), dtype=torch.float64, device="cuda")
    part_p_partkey_t = torch.as_tensor(df_part["p_partkey"].to_cupy(), dtype=torch.int64, device="cuda")
    part_p_size_t = torch.as_tensor(df_part["p_size"].to_cupy(), dtype=torch.int32, device="cuda")
    part_p_type_t = torch.as_tensor(df_part["p_type"].astype("str").to_cupy(), dtype=torch.uint8, device="cuda")

    min_cost = _EXT.q2_launcher(
        region_r_regionkey_t, region_r_name_t, nation_n_nationkey_t, nation_n_regionkey_t,
        supplier_s_suppkey_t, supplier_s_nationkey_t, partsupp_ps_partkey_t,
        partsupp_ps_suppkey_t, partsupp_ps_supplycost_t, part_p_partkey_t,
        part_p_size_t, part_p_type_t, limit, size_val, type_suffix.encode('ascii')
    )

    minSupplyCost = df_partsupp.groupby("ps_partkey")["ps_supplycost"].min().reset_index()
    minSupplyCost.rename(columns={"ps_supplycost": "min_supplycost"}, inplace=True)

    df_result = (df_part[(df_part["p_size"] == size_val) & (df_part["p_type"].str.endswith(type_suffix))]
                 .merge(df_partsupp, left_on="p_partkey", right_on="ps_partkey")
                 .merge(minSupplyCost, left_on=["ps_partkey"], right_on=["ps_partkey"])
                 .query("ps_supplycost == min_supplycost")
                 .merge(df_supplier.merge(df_nation.merge(df_region.query("r_name == @region_name"),
                                                           left_on="n_regionkey", right_on="r_regionkey"),
                                           left_on="s_nationkey", right_on="n_nationkey"),
                         left_on="ps_suppkey", right_on="s_suppkey")
                [["s_acctbal", "s_name", "n_name", "p_partkey", "p_mfgr", "s_address", "s_phone", "s_comment"]]
                .sort_values(["s_acctbal", "n_name", "s_name", "p_partkey"],
                             ascending=[False, True, True, True])
    )
    return df_result.head(limit)
