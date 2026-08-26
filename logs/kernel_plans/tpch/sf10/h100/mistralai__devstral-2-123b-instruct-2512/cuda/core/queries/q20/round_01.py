import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cooperative_groups.h>

namespace cg = cooperative_groups;

template<typename T, int HOP>
__forceinline__ __device__ T warp_shfl_reduce(T val) {
    #pragma unroll
    for (int offset = HOP; offset > 0; offset >>= 1)
        val += cg::shfl_down(cg::this_thread_block(), val, offset);
    return val;
}

template<typename K, typename V>
__device__ void insert_or_update_hash(K* key_buf, V* val_buf, const K key, const V value, const int size, int* count) {
    int slot = key % size;
    while (true) {
        K current_key = key_buf[slot];
        V current_val = val_buf[slot];
        K empty = 0;
        if (current_key == empty) {
            if (atomicCAS(&key_buf[slot], empty, key) == empty) {
                atomicAdd(&val_buf[slot], value);
                atomicAdd(count, 1);
                break;
            }
        } else if (current_key == key) {
            atomicAdd(&val_buf[slot], value);
            break;
        }
        slot = (slot + 1) % size;
    }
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
    int64_t* __restrict__ out_rows,
    const int64_t N_li,
    const int64_t N_ps,
    const int64_t hash_size
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    auto group = cg::this_thread_block();
    extern __shared__ double sdata[];
    double* block_partial = sdata + 2 * blockDim.x;

    // Compute unique groups in lineitem (partkey, suppkey) and their quantity sum
    int64_t* key_buf = (int64_t*)sdata;
    double* val_buf = sdata + blockDim.x;

    double t_partial = 0.0;
    if (idx < N_li) {
        int64_t l_pk = l_partkey[idx];
        int64_t l_sk = l_suppkey[idx];
        insert_or_update_hash(key_buf, val_buf, (l_pk << 32) | l_sk, l_quantity[idx], blockDim.x, &t_partial);
    }
    __syncthreads();

    // Reduction within warp
    const int warp_id = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    t_partial = warp_shfl_reduce<double, 16>(t_partial);

    // Inter-warp reduction within block
    if (lane == 0) block_partial[warp_id] = t_partial;
    __syncthreads();
    if (threadIdx.x < group.size() / 32) {
        double t = (threadIdx.x < (group.size() + 31) / 32) ? block_partial[threadIdx.x] : 0.0;
        block_partial[threadIdx.x] = t;
        t = warp_shfl_reduce<double, 8>(t);
        if (threadIdx.x == 0) atomicAdd(&val_buf[0], t);
    }
    __syncthreads();

    // Process partsupp rows after all lineitem processing is done (across threads)
    if (idx < N_ps) {
        int64_t ps_pk = ps_partkey[idx];
        int64_t ps_sk = ps_suppkey[idx];
        int64_t ps_avail = ps_availqty[idx];
        bool found = false;
        double sum_qty = 0.0;

        for (int s = 0; s < blockDim.x; ++s) {
            int64_t stored_key = key_buf[s];
            if ((stored_key >> 32) == ps_pk && (stored_key & 0xFFFFFFFF) == static_cast<int32_t>(ps_sk)) {
                sum_qty = val_buf[s];
                found = true;
                break;
            }
        }
        if (found && (ps_avail > 0.5 * sum_qty) && (sum_qty > 0)) {
            int64_t key = ps_sk;
            int64_t pos = atomicAdd(out_rows + 1, 1);
            out_rows[(pos + 1)] = key;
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
    const int blocks = 512;
    const int threads = 1024;
    const int hash_size = 1 << 14;

    auto out = torch::zeros({hash_size + 2}, l_partkey.options());
    auto ld = c10::Device(c10::DeviceType::CUDA);
    int64_t N_li = l_partkey.numel();
    int64_t N_ps = ps_partkey.numel();

    q20_group_and_compare<<<blocks, threads, 3 * hash_size * sizeof(double),
                            c10::cuda::getCurrentCUDAStream()>>>(
        l_partkey.data_ptr<int64_t>(),
        l_suppkey.data_ptr<int64_t>(),
        l_quantity.data_ptr<double>(),
        ps_partkey.data_ptr<int64_t>(),
        ps_suppkey.data_ptr<int64_t>(),
        ps_availqty.data_ptr<int64_t>(),
        s_suppkey.data_ptr<int64_t>(),
        s_row_idx.data_ptr<int64_t>(),
        out.data_ptr<int64_t>(),
        N_li, N_ps,
        hash_size
    );

    // Compact output to only include qualifying rows
    auto q_keys = out[utf::sub_t<span>()(2, 2 + out[1].item<int64_t>())];
    tensor_unique(s_keys, torch.unique(q_keys));
    mask = torch.isin(s_suppkey, q_keys);
    auto sel_idx = s_row_idx[mask];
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
        name="q20_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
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
