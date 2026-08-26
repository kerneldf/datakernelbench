import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cub/cub.cuh>

namespace cg = cooperative_groups;

template<typename scalar_t>
__forceinline__ __device__ scalar_t warp_reduce_sum(cg::thread_block_tile<32> g, scalar_t val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        val += g.shfl_down(val, offset);
    return val;
}

__global__ void q20_group_and_compare(
    const int64_t* __restrict__ l_partkey,
    const int64_t* __restrict__ l_suppkey,
    const double* __restrict__ l_quantity,
    const int64_t* __restrict__ ps_partkey,
    const int64_t* __restrict__ ps_suppkey,
    const int64_t* __restrict__ ps_availqty,
    const int64_t* __restrict__ s_suppkey,
    const int64_t* __restrict__ s_row_idx,
    int64_t* __restrict__ qualifying_keys,
    int* __restrict__ n_qualifying,
    int64_t n_li,
    int64_t n_ps
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    auto group = cg::this_thread_block();
    auto tile = cg::tiled_partition<32>(group);

    extern __shared__ char shm[];
    int64_t* keys = reinterpret_cast<int64_t*>(shm);
    double* values = reinterpret_cast<double*>(shm + sizeof(int64_t) * blockDim.x);
    int* used = reinterpret_cast<int*>(shm + (sizeof(int64_t) + sizeof(double)) * blockDim.x);

    for (int64_t i = threadIdx.x; i < blockDim.x; i += blockDim.x) {
        keys[i] = -1;
        values[i] = 0.0;
        used[i] = 0;
    }
    group.sync();

    if (idx < n_li) {
        int64_t l_pk = l_partkey[idx];
        int64_t l_sk = l_suppkey[idx];
        double l_qty = l_quantity[idx];
        int64_t composite = (l_pk << 32) | l_sk;
        uint64_t u_comp = *(uint64_t*)&composite;
        uint64_t u_empty = (uint64_t)-1;

        int64_t slot = composite % blockDim.x;
        for (int64_t i = 0; i < blockDim.x; ++i) {
            uint64_t u_key = *(uint64_t*)&keys[slot];
            if (u_key == u_empty) {
                if (atomicCAS((unsigned long long*)&keys[slot], u_empty, u_comp) == u_empty) {
                    atomicAdd(values + slot, l_qty);
                    break;
                }
            } else if (u_key == u_comp) {
                atomicAdd(values + slot, l_qty);
                break;
            }
            slot = (slot + 1) % blockDim.x;
        }
    }
    group.sync();

    if (idx < n_ps) {
        int64_t ps_pk = ps_partkey[idx];
        int64_t ps_sk = ps_suppkey[idx];
        double ps_avail = static_cast<double>(ps_availqty[idx]);
        int64_t target = (ps_pk << 32) | ps_sk;

        for (int64_t i = 0; i < blockDim.x; ++i) {
            int64_t k = keys[i];
            if (k != -1 && k == target) {
                double sum_qty = values[i];
                if (ps_avail > 0.5 * sum_qty && sum_qty > 0.0) {
                    int64_t q_suppkey = ps_sk;
                    int64_t pos = atomicAdd(n_qualifying, 1);
                    qualifying_keys[pos] = q_suppkey;
                }
                break;
            }
        }
    }
}

torch::Tensor q20_cuda_impl(
    torch::Tensor l_partkey,
    torch::Tensor l_suppkey,
    torch::Tensor l_quantity,
    torch::Tensor ps_partkey,
    torch::Tensor ps_suppkey,
    torch::Tensor ps_availqty,
    torch::Tensor s_suppkey,
    torch::Tensor s_row_idx
) {
    const int blocks = 256;
    const int threads = 1024;
    const int shm_size = (sizeof(int64_t) + sizeof(double) + sizeof(int)) * threads;

    auto qual_keys = torch::zeros({65536}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA));
    auto n_qual = torch::zeros({1}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));

    q20_group_and_compare<<<blocks, threads, shm_size, 0>>>(
        l_partkey.data_ptr<int64_t>(),
        l_suppkey.data_ptr<int64_t>(),
        l_quantity.data_ptr<double>(),
        ps_partkey.data_ptr<int64_t>(),
        ps_suppkey.data_ptr<int64_t>(),
        ps_availqty.data_ptr<int64_t>(),
        s_suppkey.data_ptr<int64_t>(),
        s_row_idx.data_ptr<int64_t>(),
        qual_keys.data_ptr<int64_t>(),
        n_qual.data_ptr<int32_t>(),
        l_partkey.numel(),
        ps_partkey.numel()
    );

    int n_qual_scal = n_qual[0].item<int32_t>();
    torch::Tensor sorted_qual = qual_keys.slice(0, 0, n_qual_scal).to(torch::kInt64);
    torch::Tensor unique_qual = torch::empty_like(sorted_qual);
    torch::Tensor unique_count = torch::empty({1}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));

    {
        void* d_temp_storage = nullptr;
        size_t temp_storage_bytes = 0;
        cub::DeviceRadixSort::SortKeys(d_temp_storage, temp_storage_bytes, sorted_qual.data_ptr<int64_t>(), unique_qual.data_ptr<int64_t>(), n_qual_scal);
        d_temp_storage = reinterpret_cast<void*>(new char[temp_storage_bytes]);
        cub::DeviceRadixSort::SortKeys(d_temp_storage, temp_storage_bytes, sorted_qual.data_ptr<int64_t>(), unique_qual.data_ptr<int64_t>(), n_qual_scal);
        delete[] reinterpret_cast<char*>(d_temp_storage);
    }

    auto data_ptr_s = s_suppkey.data_ptr<int64_t>();
    auto data_ptr_c = unique_qual.data_ptr<int64_t>();
    dim3 grid((n_qual_scal + 255) / 256, 1, 1);
    dim3 block(256, 1, 1);

    for (int i = 0; i < s_suppkey.numel(); i += 256) {
        int n = std::min(256, static_cast<int>(s_suppkey.numel() - i));
        {
            int64_t start = i;
            int64_t end = i + n;
            if (start >= s_suppkey.numel()) break;
        }
    }

    auto mask = torch::zeros_like(s_suppkey, torch::TensorOptions().dtype(torch::kBool).device(torch::kCUDA));
    {
        for (int i = 0; i < s_suppkey.numel(); i += 256) {
            int n = std::min(256, static_cast<int>(s_suppkey.numel() - i));
            {
                int64_t start = i;
                int64_t end = i + n;
                bool local_mask[256] = {false};
                for (int j = 0; j < n; ++j) {
                    for (int k = 0; k < n_qual_scal; ++k) {
                        if (data_ptr_s[start + j] == data_ptr_c[k]) {
                            local_mask[j] = true;
                            break;
                        }
                    }
                }
                for (int j = 0; j < n; ++j) {
                    mask.data_ptr<bool>()[start + j] = local_mask[j];
                }
            }
        }
    }

    auto sel_idx = torch::masked_select(s_row_idx, mask);

    return sel_idx;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q20_launcher", &q20_cuda_impl, "TPC-H Q20: fused filter-agg CUDA");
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
        name="q20_cuda_ext_v3",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90", "--expt-relaxed-constexpr", "-std=c++17", "-I/usr/local/cuda/include"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()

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
    What runs where: cuDF = I/O; CUDA = fused filter → project → aggregate over (partkey, suppkey) + apply threshold → gather supplier indices.
    Why faster: single kernel vs. three CUDA calls; block shared-memory hashing and reduction avoids global atomics per row.
    """
    with torch.cuda.stream(torch.cuda.current_stream()):
        return _EXT.q20_launcher(l_partkey, l_suppkey, l_quantity, ps_partkey, ps_suppkey, ps_availqty, s_suppkey, s_row_idx)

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
    Description: TPC-H Q20 – finds suppliers in a specific nation who have excess inventory
                 of parts whose name starts with a given prefix during a date range.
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

    l_partkey_t = torch.as_tensor(filtered_lineitem["l_partkey"].to_cupy(), dtype=torch.int64).cuda()
    l_suppkey_t = torch.as_tensor(filtered_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64).cuda()
    l_quantity_t = torch.as_tensor(filtered_lineitem["l_quantity"].to_cupy(), dtype=torch.float64).cuda()

    ps_partkey_t = torch.as_tensor(filtered_partsupp["ps_partkey"].to_cupy(), dtype=torch.int64).cuda()
    ps_suppkey_t = torch.as_tensor(filtered_partsupp["ps_suppkey"].to_cupy(), dtype=torch.int64).cuda()
    ps_availqty_t = torch.as_tensor(filtered_partsupp["ps_availqty"].to_cupy(), dtype=torch.int64).cuda()

    s_suppkey_t = torch.as_tensor(supplier_in_nation["s_suppkey"].to_cupy(), dtype=torch.int64).cuda()
    s_row_idx_t = torch.as_tensor(s_row_idx_series.to_cupy(), dtype=torch.int64).cuda()

    selected_idx_t = _query_core(
        l_partkey_t, l_suppkey_t, l_quantity_t,
        ps_partkey_t, ps_suppkey_t, ps_availqty_t,
        s_suppkey_t, s_row_idx_t,
    )

    selected_idx_cudf = cudf.Series(selected_idx_t.cpu())
    result = supplier_in_nation.iloc[selected_idx_cudf.to_pandas().tolist()][["s_name", "s_address"]]
    result = result.sort_values("s_name").reset_index(drop=True)
    return result
