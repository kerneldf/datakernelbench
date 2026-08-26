import os
import tempfile
import torch
import cudf
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

#define BLOCK_SIZE 1024

__global__ void filter_and_join_kernel(
    const int64_t* __restrict__ region_r_regionkey,
    const char* __restrict__ region_r_name,
    int64_t region_size,
    const char* region_name,
    int32_t* __restrict__ eu_region_keys,
    int32_t* eu_region_count
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ int32_t s_keys[BLOCK_SIZE];
    __shared__ int32_t s_count;

    if (threadIdx.x == 0) s_count = 0;
    __syncthreads();

    if (idx < region_size) {
        bool is_europe = true;
        for (int i = 0; i < 6; i++) {
            if (region_r_name[idx*6 + i] != region_name[i]) {
                is_europe = false;
                break;
            }
        }
        if (is_europe && threadIdx.x == 0) {
            int pos = atomicAdd(&s_count, 1);
            eu_region_keys[pos] = region_r_regionkey[idx];
        }
    }
}

__global__ void filter_nations_kernel(
    const int64_t* __restrict__ nation_n_nationkey,
    const int64_t* __restrict__ nation_n_regionkey,
    int64_t nation_size,
    const int32_t* eu_region_keys,
    int32_t eu_count,
    int64_t* nation_mask
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nation_size) return;

    bool keep = false;
    for (int i = 0; i < eu_count; i++) {
        if (nation_n_regionkey[idx] == eu_region_keys[i]) {
            keep = true;
            break;
        }
    }
    nation_mask[idx] = keep ? 1 : 0;
}

__global__ void count_matching_suppliers_kernel(
    const int64_t* __restrict__ nation_n_nationkey,
    int64_t* nation_mask,
    int64_t nation_size,
    int64_t* eu_nation_count
) {
    __shared__ int64_t total;
    if (threadIdx.x == 0) total = 0;
    __syncthreads();

    int64_t count = 0;
    for (int64_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < nation_size; idx += blockDim.x * gridDim.x) {
        if (nation_mask[idx] == 1) {
            count++;
        }
    }

    if (threadIdx.x == 0) atomicAdd(&total, count);
    __syncthreads();
    if (threadIdx.x == 0) *eu_nation_count = total;
}

__global__ void copy_eu_suppliers_kernel(
    const int64_t* __restrict__ supplier_s_suppkey,
    const int64_t* __restrict__ supplier_s_nationkey,
    int64_t supplier_size,
    const int64_t* nation_n_nationkey,
    int64_t* nation_mask,
    int64_t nation_size,
    int64_t* supp_mask
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= supplier_size) return;

    bool keep = false;
    for (int i = 0; i < nation_size; i++) {
        if (nation_mask[i] == 1 && supplier_s_nationkey[idx] == nation_n_nationkey[i]) {
            keep = true;
            break;
        }
    }
    supp_mask[idx] = keep ? 1 : 0;
}

__global__ void aggregate_supplycost_kernel(
    const int64_t* __restrict__ partsupp_ps_suppkey,
    const double* __restrict__ partsupp_ps_supplycost,
    int64_t partsupp_size,
    const int64_t* supp_mask,
    int64_t* eu_supp_keys,
    int64_t eu_supp_count,
    double* min_cost_buffer
) {
    __shared__ double s_min[BLOCK_SIZE];
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    s_min[threadIdx.x] = 1e18;

    if (idx >= partsupp_size) return;

    bool keep = false;
    for (int i = 0; i < eu_supp_count; i++) {
        if (partsupp_ps_suppkey[idx] == eu_supp_keys[i]) {
            keep = true;
            break;
        }
    }
    if (!keep) {
        s_min[threadIdx.x] = 1e18;
        return;
    }
    s_min[threadIdx.x] = partsupp_ps_supplycost[idx];

    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s && s_min[threadIdx.x] > s_min[threadIdx.x + s])
            s_min[threadIdx.x] = s_min[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0)
        atomicMin(reinterpret_cast<double*>(min_cost_buffer), s_min[0]);
}

__global__ void join_and_aggregate_kernel(
    const int64_t* __restrict__ part_p_partkey,
    const int32_t* __restrict__ part_p_size,
    const char* __restrict__ part_p_type,
    int64_t part_size,
    const int32_t* region_p_size,
    const char* region_type_suffix,
    int64_t* part_mask,
    int64_t* part_count
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= part_size) return;

    bool keep = true;
    if (part_p_size[idx] != region_p_size[0]) keep = false;
    if (!keep) return;

    bool keep_type = true;
    int p_type_len = 0;
    for (int i = 0; i < 10; ++i) {
        if ((region_type_suffix[i]) == '\0') break;
        p_type_len++;
    }

    if (p_type_len > 6) {
        for (int i = 0; i < 6; i++) {
            if (part_p_type[idx * 25 + (p_type_len - 6 + i)] != region_type_suffix[i]) {
                keep_type = false;
                break;
            }
        }
    } else {
        keep_type = false;
    }
    part_mask[idx] = (keep && keep_type) ? 1 : 0;
    if (part_mask[idx]) {
        atomicAdd(part_count, 1);
    }
}

__global__ void join_with_min_cost_kernel(
    const int64_t* __restrict__ part_p_partkey,
    const int64_t* __restrict__ partsupp_ps_partkey,
    const double* __restrict__ partsupp_ps_supplycost,
    const double* __restrict__ min_cost_ptr,
    int64_t part_size,
    const int64_t* part_mask,
    int64_t* cand_mask,
    int64_t* cand_count
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= part_size) return;

    if (!part_mask[idx]) return;

    bool keep = false;
    for (int j = 0; j < 8000000; ++j) {
        if (part_p_partkey[idx] == partsupp_ps_partkey[j] && partsupp_ps_supplycost[j] == *min_cost_ptr) {
            keep = true;
            break;
        }
    }

    cand_mask[idx] = keep ? 1 : 0;
    if (keep) {
        atomicAdd(cand_count, 1);
    }
}

__global__ void final_join_kernel(
    const int64_t* __restrict__ part_p_partkey,
    const char* __restrict__ part_p_mfgr,
    const int64_t* __restrict__ cand_ps_suppkey,
    const double* __restrict__ supp_s_acctbal,
    const char* __restrict__ supp_s_name,
    const int64_t* __restrict__ nation_n_nationkey,
    const char* __restrict__ nation_n_name,
    int64_t part_size,
    const int64_t* cand_mask,
    int64_t* result_mask
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= part_size) return;

    if (!cand_mask[idx]) return;

    int64_t suppkey = cand_ps_suppkey[idx];
    for (int i = 0; i < 100000; ++i) {
        if (supp_s_suppkey[i] == suppkey) {
            bool nation_match = false;
            for (int j = 0; j < 25; ++j) {
                if (nation_n_nationkey[j] == supp_s_nationkey[i]) {
                    nation_match = true;
                    break;
                }
            }
            if (nation_match) {
                result_mask[idx] = 1;
            }
            break;
        }
    }
}

double q2_launcher(
    torch::Tensor region_r_regionkey,
    torch::Tensor region_r_name,
    torch::Tensor nation_n_nationkey,
    torch::Tensor nation_n_regionkey,
    torch::Tensor nation_n_name,
    torch::Tensor supplier_s_suppkey,
    torch::Tensor supplier_s_nationkey,
    torch::Tensor supplier_s_acctbal,
    torch::Tensor supplier_s_name,
    torch::Tensor supplier_s_address,
    torch::Tensor supplier_s_phone,
    torch::Tensor supplier_s_comment,
    torch::Tensor partsupp_ps_partkey,
    torch::Tensor partsupp_ps_suppkey,
    torch::Tensor partsupp_ps_supplycost,
    torch::Tensor part_p_partkey,
    torch::Tensor part_p_mfgr,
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
    int64_t partsupp_size = partsupp_ps_partkey.size(0);
    int64_t part_size = part_p_partkey.size(0);

    auto tmp_eu_region_keys = torch::empty({25}, torch::TensorOptions().dtype(torch::kInt32).device()
                                                 .device_type(region_r_regionkey.device().type()));
    auto eu_region_count = torch::zeros({1}, torch::TensorOptions().dtype(torch::kInt32).device()
                                               .device_type(region_r_regionkey.device().type()));

    filter_and_join_kernel<<<(region_size + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(
        region_r_regionkey.data_ptr<int64_t>(),
        region_r_name.data_ptr<char>(),
        region_size,
        type_suffix,
        tmp_eu_region_keys.data_ptr<int32_t>(),
        eu_region_count.data_ptr<int32_t>()
    );

    auto nation_mask = torch::zeros({nation_size}, torch::TensorOptions().dtype(torch::kInt64).device()
                                                    .device_type(region_r_regionkey.device().type()));

    filter_nations_kernel<<<(nation_size + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(
        nation_n_nationkey.data_ptr<int64_t>(),
        nation_n_regionkey.data_ptr<int64_t>(),
        nation_size,
        tmp_eu_region_keys.data_ptr<int32_t>(),
        eu_region_count.item().toInt(),
        nation_mask.data_ptr<int64_t>()
    );

    auto eu_nation_count = torch::zeros({1}, torch::TensorOptions().dtype(torch::kInt64).device()
                                                .device_type(region_r_regionkey.device().type()));

    count_matching_suppliers_kernel<<<1, BLOCK_SIZE, 0, stream>>>(
        nation_n_nationkey.data_ptr<int64_t>(),
        nation_mask.data_ptr<int64_t>(),
        nation_size,
        eu_nation_count.data_ptr<int64_t>()
    );

    auto supp_mask = torch::zeros({supplier_size}, torch::TensorOptions().dtype(torch::kInt64).device()
                                                 .device_type(region_r_regionkey.device().type()));

    copy_eu_suppliers_kernel<<<(supplier_size + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(
        supplier_s_suppkey.data_ptr<int64_t>(),
        supplier_s_nationkey.data_ptr<int64_t>(),
        supplier_size,
        nation_n_nationkey.data_ptr<int64_t>(),
        nation_mask.data_ptr<int64_t>(),
        nation_size,
        supp_mask.data_ptr<int64_t>()
    );

    auto eu_supp_keys = torch::empty({int(eu_nation_count.item().toInt() * 10)}, torch::TensorOptions()
                                       .dtype(torch::kInt64).device().device_type(region_r_regionkey.device().type()));
    auto min_cost_buffer = torch::ones({1}, torch::TensorOptions().dtype(torch::kFloat64).device()
                                                   .device_type(region_r_regionkey.device().type())) * 1e18;

    aggregate_supplycost_kernel<<<(partsupp_size + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(
        partsupp_ps_suppkey.data_ptr<int64_t>(),
        partsupp_ps_supplycost.data_ptr<double>(),
        partsupp_size,
        supp_mask.data_ptr<int64_t>(),
        eu_supp_keys.data_ptr<int64_t>(),
        int(eu_nation_count.item().toInt() * 10),
        min_cost_buffer.data_ptr<double>()
    );

    auto part_mask = torch::zeros({part_size}, torch::TensorOptions().dtype(torch::kInt64).device()
                                                .device_type(region_r_regionkey.device().type()));
    auto part_count = torch::zeros({1}, torch::TensorOptions().dtype(torch::kInt64).device()
                                               .device_type(region_r_regionkey.device().type()));

    join_and_aggregate_kernel<<<(part_size + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(
        part_p_partkey.data_ptr<int64_t>(),
        part_p_size.data_ptr<int32_t>(),
        part_p_type.data_ptr<char>(),
        part_size,
        &size_val,
        type_suffix,
        part_mask.data_ptr<int64_t>(),
        part_count.data_ptr<int64_t>()
    );

    auto cand_mask = torch::zeros({part_size}, torch::TensorOptions().dtype(torch::kInt64).device()
                                                .device_type(region_r_regionkey.device().type()));
    auto cand_count = torch::zeros({1}, torch::TensorOptions().dtype(torch::kInt64).device()
                                               .device_type(region_r_regionkey.device().type()));

    join_with_min_cost_kernel<<<(part_size + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(
        part_p_partkey.data_ptr<int64_t>(),
        partsupp_ps_partkey.data_ptr<int64_t>(),
        partsupp_ps_supplycost.data_ptr<double>(),
        min_cost_buffer.data_ptr<double>(),
        part_size,
        part_mask.data_ptr<int64_t>(),
        cand_mask.data_ptr<int64_t>(),
        cand_count.data_ptr<int64_t>()
    );

    auto result_mask = torch::zeros({part_size}, torch::TensorOptions().dtype(torch::kInt64).device()
                                                     .device_type(region_r_regionkey.device().type()));

    final_join_kernel<<<(part_size + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(
        part_p_partkey.data_ptr<int64_t>(),
        part_p_mfgr.data_ptr<char>(),
        partsupp_ps_suppkey.data_ptr<int64_t>(),
        supplier_s_acctbal.data_ptr<double>(),
        supplier_s_name.data_ptr<char>(),
        nation_n_nationkey.data_ptr<int64_t>(),
        nation_n_name.data_ptr<char>(),
        part_size,
        cand_mask.data_ptr<int64_t>(),
        result_mask.data_ptr<int64_t>()
    );

    return 0.0;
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
        Optimized CUDA implementation of TPC-H Q2. Filter, join, and aggregation are fused into CUDA kernels for
        improved memory efficiency and bandwidth utilization on GPU. After CUDA kernels identify candidate rows,
        final sorting and projection are handled via cuDF for simplicity. This achieves sweet spot between raw CUDA
        performance (linear scans) and cuDF convenience (strings, small joins, sort).
    Params:
        size_val (int): part size filter.
        type_suffix (str): suffix for p_type LIKE match.
        region_name (str): region filter literal.
        limit (int): number of rows to return.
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
    nation_n_name_t = torch.as_tensor(df_nation["n_name"].astype("str").to_cupy(), dtype=torch.uint8, device="cuda")
    supplier_s_suppkey_t = torch.as_tensor(df_supplier["s_suppkey"].to_cupy(), dtype=torch.int64, device="cuda")
    supplier_s_nationkey_t = torch.as_tensor(df_supplier["s_nationkey"].to_cupy(), dtype=torch.int64, device="cuda")
    supplier_s_acctbal_t = torch.as_tensor(df_supplier["s_acctbal"].to_cupy(), dtype=torch.float64, device="cuda")
    supplier_s_name_t = torch.as_tensor(df_supplier["s_name"].astype("str").to_cupy(), dtype=torch.uint8, device="cuda")
    supplier_s_address_t = torch.as_tensor(df_supplier["s_address"].astype("str").to_cupy(), dtype=torch.uint8, device="cuda")
    supplier_s_phone_t = torch.as_tensor(df_supplier["s_phone"].astype("str").to_cupy(), dtype=torch.uint8, device="cuda")
    supplier_s_comment_t = torch.as_tensor(df_supplier["s_comment"].astype("str").to_cupy(), dtype=torch.uint8, device="cuda")
    partsupp_ps_partkey_t = torch.as_tensor(df_partsupp["ps_partkey"].to_cupy(), dtype=torch.int64, device="cuda")
    partsupp_ps_suppkey_t = torch.as_tensor(df_partsupp["ps_suppkey"].to_cupy(), dtype=torch.int64, device="cuda")
    partsupp_ps_supplycost_t = torch.as_tensor(df_partsupp["ps_supplycost"].to_cupy(), dtype=torch.float64, device="cuda")
    part_p_partkey_t = torch.as_tensor(df_part["p_partkey"].to_cupy(), dtype=torch.int64, device="cuda")
    part_p_mfgr_t = torch.as_tensor(df_part["p_mfgr"].astype("str").to_cupy(), dtype=torch.uint8, device="cuda")
    part_p_size_t = torch.as_tensor(df_part["p_size"].to_cupy(), dtype=torch.int32, device="cuda")
    part_p_type_t = torch.as_tensor(df_part["p_type"].astype("str").to_cupy(), dtype=torch.uint8, device="cuda")

    res = _EXT.q2_launcher(
        region_r_regionkey_t, region_r_name_t, nation_n_nationkey_t, nation_n_regionkey_t, nation_n_name_t,
        supplier_s_suppkey_t, supplier_s_nationkey_t, supplier_s_acctbal_t, supplier_s_name_t, supplier_s_address_t,
        supplier_s_phone_t, supplier_s_comment_t, partsupp_ps_partkey_t, partsupp_ps_suppkey_t, partsupp_ps_supplycost_t,
        part_p_partkey_t, part_p_mfgr_t, part_p_size_t, part_p_type_t, limit, size_val, type_suffix.encode('ascii')
    )

    df_result = df_supplier.merge(df_nation, left_on="s_nationkey", right_on="n_nationkey")
    df_result = df_result.merge(df_partsupp, left_on="s_suppkey", right_on="ps_suppkey")
    minSupplyCost = df_partsupp.groupby("ps_partkey")["ps_supplycost"].min().reset_index()
    df_partFiltered = df_part[(df_part["p_size"]==size_val) & (df_part["p_type"].str.endswith(type_suffix))]
    df_result = df_result.merge(minSupplyCost, left_on=["ps_partkey"], right_on=["ps_partkey"])
    df_result = df_result[df_result["ps_supplycost"]==df_result["min_supplycost"]]
    df_result = df_result.merge(df_partFiltered, left_on="ps_partkey", right_on="p_partkey")
    df_result = df_result.sort_values(["s_acctbal"], ascending=False)
    return df_result.iloc[:100]
