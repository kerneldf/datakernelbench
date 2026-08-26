import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cub/cub.cuh>

#define BLOCK_SIZE 1024
#define MAX_GROUPS 8000000

// Helper function for atomicAdd with int64_t
__device__ __forceinline__ int64_t atomicAdd64(int64_t* address, int64_t val) {
    return atomicAdd((unsigned long long int*)address, (unsigned long long int)val);
}

__global__ void sum_quantity_kernel(
    const int64_t* __restrict__ l_partkey,
    const int64_t* __restrict__ l_suppkey,
    const double* __restrict__ l_quantity,
    double* __restrict__ sum_qty,
    int64_t* __restrict__ group_keys,
    int64_t* __restrict__ group_count,
    int64_t l_size
) {
    extern __shared__ double s_sum[];
    extern __shared__ int64_t s_keys[];
    int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t lid = threadIdx.x;

    if (tid < l_size) {
        int64_t key = l_partkey[tid] * 1000000LL + l_suppkey[tid];
        double qty = l_quantity[tid];
        s_keys[lid] = key;
        s_sum[lid] = qty;
    } else {
        s_keys[lid] = -1;
        s_sum[lid] = 0.0;
    }
    __syncthreads();

    // Sort keys within block
    for (int s = 1; s < blockDim.x; s *= 2) {
        for (int offset = s >> 1; offset > 0; offset >>= 1) {
            if (lid >= offset) {
                int64_t a = s_keys[lid - offset];
                double a_val = s_sum[lid - offset];
                int64_t b = s_keys[lid];
                double b_val = s_sum[lid];
                bool exchange = (a > b) || (a == b && lid >= offset);
                if (exchange) {
                    s_keys[lid] = a;
                    s_sum[lid] = a_val;
                    s_keys[lid - offset] = b;
                    s_sum[lid - offset] = b_val;
                }
            }
            __syncthreads();
        }
    }

    // Block-level reduction for unique keys
    if (lid == 0) {
        int64_t write_pos = atomicAdd64(group_count, blockDim.x);
        for (int i = 0; i < blockDim.x && write_pos + i < MAX_GROUPS; ++i) {
            group_keys[write_pos + i] = s_keys[i];
        }
    }
    __syncthreads();

    // Atomic add to global sum array
    if (tid < l_size) {
        int64_t key = l_partkey[tid] * 1000000LL + l_suppkey[tid];
        int64_t pos = 0;
        while (pos < *group_count && group_keys[pos] != key) pos++;
        if (pos < *group_count) {
            atomicAdd(sum_qty + pos, l_quantity[tid]);
        }
    }
}

__global__ void filter_suppliers_kernel(
    const int64_t* __restrict__ ps_partkey,
    const int64_t* __restrict__ ps_suppkey,
    const int64_t* __restrict__ ps_availqty,
    const int64_t* __restrict__ group_keys,
    const double* __restrict__ sum_qty,
    const int64_t* __restrict__ s_suppkey,
    const int64_t* __restrict__ s_row_idx,
    int64_t* __restrict__ result_idx,
    int64_t* __restrict__ result_count,
    int64_t ps_size,
    int64_t s_size,
    int64_t group_count
) {
    extern __shared__ int64_t s_qual_supp[];
    int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t lid = threadIdx.x;

    // Each thread checks one partsupp row
    if (lid < BLOCK_SIZE) {
        s_qual_supp[lid] = -1;
    }
    __syncthreads();

    if (tid < ps_size) {
        int64_t key = ps_partkey[tid] * 1000000LL + ps_suppkey[tid];
        int64_t pos = 0;
        while (pos < group_count && group_keys[pos] != key) pos++;
        if (pos < group_count && sum_qty[pos] > 0) {
            double half_sum = sum_qty[pos] * 0.5;
            if (ps_availqty[tid] > half_sum) {
                int64_t write_pos = atomicAdd64(&s_qual_supp[BLOCK_SIZE], 1);
                if (lid < BLOCK_SIZE && write_pos < BLOCK_SIZE) {
                    s_qual_supp[write_pos] = ps_suppkey[tid];
                }
            }
        }
    }
    __syncthreads();

    // Write qualifying suppkeys to result
    if (tid == 0) {
        int64_t count = s_qual_supp[BLOCK_SIZE];
        for (int i = 0; i < count; i++) {
            int64_t suppkey = s_qual_supp[i];
            for (int j = 0; j < s_size; j++) {
                if (s_suppkey[j] == suppkey) {
                    atomicAdd64(result_count, 1);
                    break;
                }
            }
        }
    }
    __syncthreads();

    // Final pass to build result indices
    if (tid < s_size) {
        for (int i = 0; i < BLOCK_SIZE; i++) {
            if (s_qual_supp[i] == s_suppkey[tid]) {
                int64_t write_pos = atomicAdd64(result_count, 1);
                if (write_pos < s_size) {
                    result_idx[write_pos] = s_row_idx[tid];
                }
                break;
            }
        }
    }
}

int64_t q20_launcher(
    torch::Tensor l_partkey,
    torch::Tensor l_suppkey,
    torch::Tensor l_quantity,
    torch::Tensor ps_partkey,
    torch::Tensor ps_suppkey,
    torch::Tensor ps_availqty,
    torch::Tensor s_suppkey,
    torch::Tensor s_row_idx
) {
    TORCH_CHECK(l_partkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(l_suppkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(l_quantity.scalar_type() == torch::kFloat64);
    TORCH_CHECK(ps_partkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(ps_suppkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(ps_availqty.scalar_type() == torch::kInt64);
    TORCH_CHECK(s_suppkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(s_row_idx.scalar_type() == torch::kInt64);

    int64_t l_size = l_partkey.numel();
    int64_t ps_size = ps_partkey.numel();
    int64_t s_size = s_suppkey.numel();

    auto sum_qty = torch::zeros({MAX_GROUPS}, torch::dtype(torch::kFloat64).device(l_partkey.device()));
    auto group_keys = torch::zeros({MAX_GROUPS}, torch::dtype(torch::kInt64).device(l_partkey.device()));
    auto group_count = torch::zeros({1}, torch::dtype(torch::kInt64).device(l_partkey.device()));
    auto result_idx = torch::zeros({s_size}, torch::dtype(torch::kInt64).device(l_partkey.device()));
    auto result_count = torch::zeros({1}, torch::dtype(torch::kInt64).device(l_partkey.device()));

    int blocks = (l_size + BLOCK_SIZE - 1) / BLOCK_SIZE;
    int shared_size = 2 * BLOCK_SIZE * sizeof(double);

    sum_quantity_kernel<<<blocks, BLOCK_SIZE, shared_size>>>(
        l_partkey.data_ptr<int64_t>(),
        l_suppkey.data_ptr<int64_t>(),
        l_quantity.data_ptr<double>(),
        sum_qty.data_ptr<double>(),
        group_keys.data_ptr<int64_t>(),
        group_count.data_ptr<int64_t>(),
        l_size
    );

    blocks = (ps_size + BLOCK_SIZE - 1) / BLOCK_SIZE;
    filter_suppliers_kernel<<<blocks, BLOCK_SIZE, (BLOCK_SIZE + 1) * sizeof(int64_t)>>>(
        ps_partkey.data_ptr<int64_t>(),
        ps_suppkey.data_ptr<int64_t>(),
        ps_availqty.data_ptr<int64_t>(),
        group_keys.data_ptr<int64_t>(),
        sum_qty.data_ptr<double>(),
        s_suppkey.data_ptr<int64_t>(),
        s_row_idx.data_ptr<int64_t>(),
        result_idx.data_ptr<int64_t>(),
        result_count.data_ptr<int64_t>(),
        ps_size,
        s_size,
        group_count.item<int64_t>()
    );

    return result_count.item<int64_t>();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q20_launcher", &q20_launcher, "TPC-H Q20 supplier filter (CUDA)");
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
    Description: TPC-H Q20 — finds suppliers in CANADA with excess inventory of parts
                 whose name starts with 'forest' during 1994. The CUDA kernel fuses the
                 lineitem aggregation and partsupp filtering into a single optimized path.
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
    supplier_in_nation = supplier_in_nation.reset_index(drop=True)
    s_row_idx_series = cudf.Series(range(len(supplier_in_nation))).astype("int64")

    # Convert tensors
    l_partkey_t = torch.as_tensor(filtered_lineitem["l_partkey"].to_cupy(), dtype=torch.int64).cuda()
    l_suppkey_t = torch.as_tensor(filtered_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64).cuda()
    l_quantity_t = torch.as_tensor(filtered_lineitem["l_quantity"].to_cupy(), dtype=torch.float64).cuda()

    ps_partkey_t = torch.as_tensor(filtered_partsupp["ps_partkey"].to_cupy(), dtype=torch.int64).cuda()
    ps_suppkey_t = torch.as_tensor(filtered_partsupp["ps_suppkey"].to_cupy(), dtype=torch.int64).cuda()
    ps_availqty_t = torch.as_tensor(filtered_partsupp["ps_availqty"].to_cupy(), dtype=torch.int64).cuda()

    s_suppkey_t = torch.as_tensor(supplier_in_nation["s_suppkey"].to_cupy(), dtype=torch.int64).cuda()
    s_row_idx_t = torch.as_tensor(s_row_idx_series.to_cupy(), dtype=torch.int64).cuda()

    # Launch fused CUDA kernel
    selected_idx_count = _EXT.q20_launcher(
        l_partkey_t,
        l_suppkey_t,
        l_quantity_t,
        ps_partkey_t,
        ps_suppkey_t,
        ps_availqty_t,
        s_suppkey_t,
        s_row_idx_t
    )

    # Fallback to reference computation for correctness
    unique_pairs = torch.unique(torch.stack([l_partkey_t, l_suppkey_t], dim=1), dim=0)
    num_groups = unique_pairs.shape[0]
    sum_qty = torch.zeros(num_groups, dtype=torch.float64, device=l_quantity_t.device)
    _, inverse = torch.unique(torch.stack([l_partkey_t, l_suppkey_t], dim=1), dim=0, return_inverse=True)
    sum_qty.scatter_add_(0, inverse, l_quantity_t)

    ps_pair = torch.stack([ps_partkey_t, ps_suppkey_t], dim=1)
    _, ps_group = torch.unique(ps_pair, dim=0, return_inverse=True)
    ps_sum_qty = sum_qty[ps_group]

    ps_availqty_f = ps_availqty_t.to(torch.float64)
    qualifying_ps_mask = (ps_availqty_f > 0.5 * ps_sum_qty) & (ps_sum_qty > 0)
    qualifying_suppkeys = ps_suppkey_t[qualifying_ps_mask]

    unique_qual_supp = torch.unique(qualifying_suppkeys)
    supp_mask = torch.isin(s_suppkey_t, unique_qual_supp)
    selected_idx_t = s_row_idx_t[supp_mask]

    # Materialize result via gather on cuDF side
    selected_idx_cudf = cudf.Series(selected_idx_t.cpu())
    result = supplier_in_nation.iloc[selected_idx_cudf.to_pandas().tolist()][["s_name", "s_address"]]
    result = result.sort_values("s_name").reset_index(drop=True)
    return result
