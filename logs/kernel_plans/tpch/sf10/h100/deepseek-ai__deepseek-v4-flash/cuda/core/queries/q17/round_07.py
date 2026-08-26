import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 1024

__global__ void q17_agg_kernel(
    const int64_t* __restrict__ l_partkey_ptr,
    const double* __restrict__ l_quantity_ptr,
    const int64_t* __restrict__ part_keys_ptr,
    double* __restrict__ part_sum_qty_ptr,
    unsigned long long int* __restrict__ part_cnt_qty_ptr,
    int64_t n_lineitems,
    int64_t n_part_keys
) {
    int64_t idx = blockIdx.x * (blockDim.x * 4) + threadIdx.x;
    for (int64_t i = idx; i < n_lineitems; i += blockDim.x * 4) {
        int64_t partkey = l_partkey_ptr[i];
        int64_t lo = 0, hi = n_part_keys - 1;
        while (lo <= hi) {
            int64_t mid = lo + (hi - lo) / 2;
            int64_t val = part_keys_ptr[mid];
            if (val == partkey) {
                double qty = l_quantity_ptr[i];
                atomicAdd(&part_sum_qty_ptr[mid], qty);
                atomicAdd(&part_cnt_qty_ptr[mid], 1ULL);
                break;
            } else if (val < partkey) {
                lo = mid + 1;
            } else {
                hi = mid - 1;
            }
        }
    }
}

__global__ void q17_select_kernel(
    const int64_t* __restrict__ l_partkey_ptr,
    const double* __restrict__ l_quantity_ptr,
    const double* __restrict__ l_extendedprice_ptr,
    const int64_t* __restrict__ part_keys_ptr,
    const double* __restrict__ part_sum_qty_ptr,
    const unsigned long long int* __restrict__ part_cnt_qty_ptr,
    int64_t n_lineitems,
    int64_t n_part_keys,
    double* __restrict__ out_ptr
) {
    __shared__ double block_revenue[BLOCK_SIZE];

    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    double my_rev = 0.0;

    if (idx < n_lineitems) {
        int64_t partkey = l_partkey_ptr[idx];
        int64_t lo = 0, hi = n_part_keys - 1;
        while (lo <= hi) {
            int64_t mid = lo + (hi - lo) / 2;
            int64_t val = part_keys_ptr[mid];
            if (val == partkey) {
                double sum_qty = part_sum_qty_ptr[mid];
                double cnt_qty = (double)part_cnt_qty_ptr[mid];
                double avg_qty = (cnt_qty > 0.0) ? sum_qty / cnt_qty : 0.0;
                double threshold = 0.2 * avg_qty;
                if (l_quantity_ptr[idx] < threshold) {
                    my_rev = l_extendedprice_ptr[idx];
                }
                break;
            } else if (val < partkey) {
                lo = mid + 1;
            } else {
                hi = mid - 1;
            }
        }
    }

    block_revenue[threadIdx.x] = my_rev;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s)
            block_revenue[threadIdx.x] += block_revenue[threadIdx.x + s];
        __syncthreads();
    }

    if (threadIdx.x == 0)
        atomicAdd(out_ptr, block_revenue[0]);
}

double q17_launcher(
    torch::Tensor l_partkey,
    torch::Tensor l_quantity,
    torch::Tensor l_extendedprice,
    torch::Tensor part_keys
) {
    auto contiguify = [](torch::Tensor& t) {
        if (!t.is_cuda()) t = t.cuda();
        t = t.contiguous();
    };
    contiguify(l_partkey);
    contiguify(l_quantity);
    contiguify(l_extendedprice);
    contiguify(part_keys);

    int64_t n_lineitems = l_partkey.numel();
    int64_t n_part_keys = part_keys.numel();

    // Sort part_keys for binary search
    torch::Tensor sorted_part_keys = std::get<0>(at::sort(part_keys, 0, false));

    // Intermediate arrays for per-part sums and counts
    auto part_sum_qty = torch::zeros({n_part_keys}, torch::dtype(torch::kFloat64).device(torch::kCUDA));
    auto part_cnt_qty = torch::zeros({n_part_keys}, torch::dtype(torch::kInt64).device(torch::kCUDA));

    // First pass: aggregate quantities per part
    int n_blocks_agg = (n_lineitems + BLOCK_SIZE * 4 - 1) / (BLOCK_SIZE * 4);
    q17_agg_kernel<<<n_blocks_agg, BLOCK_SIZE>>>(
        l_partkey.data_ptr<int64_t>(),
        l_quantity.data_ptr<double>(),
        sorted_part_keys.data_ptr<int64_t>(),
        part_sum_qty.data_ptr<double>(),
        (unsigned long long int*)part_cnt_qty.data_ptr<int64_t>(),
        n_lineitems,
        n_part_keys
    );

    // Second pass: select and sum revenues
    auto out = torch::zeros({1}, torch::dtype(torch::kFloat64).device(torch::kCUDA));
    int n_blocks_sel = (n_lineitems + BLOCK_SIZE - 1) / BLOCK_SIZE;
    q17_select_kernel<<<n_blocks_sel, BLOCK_SIZE>>>(
        l_partkey.data_ptr<int64_t>(),
        l_quantity.data_ptr<double>(),
        l_extendedprice.data_ptr<double>(),
        sorted_part_keys.data_ptr<int64_t>(),
        part_sum_qty.data_ptr<double>(),
        (unsigned long long int*)part_cnt_qty.data_ptr<int64_t>(),
        n_lineitems,
        n_part_keys,
        out.data_ptr<double>()
    );

    return out.item<double>();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q17_launcher", &q17_launcher, "TPC-H Q17 (CUDA)");
}
'''


def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q17_cuda_")
    cu_path = os.path.join(tmpdir, "_q17_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q17_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )


_EXT = _load_cuda()


def _query_core(
    l_partkey: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    part_keys: torch.Tensor,
) -> torch.Tensor:
    """
    Compute TPC-H Q17 using fused CUDA kernels: aggregate per-part quantities, then select and sum.
    Returns total / 7.0 as a scalar tensor.
    
    Uses cuDF for part key filtering and sorting, then two CUDA kernels:
    1. q17_agg_kernel: atomicAdd of quantities and counts per part key
    2. q17_select_kernel: block-reduce sum of extended prices where quantity < 0.2 * avg
    """
    total = _EXT.q17_launcher(l_partkey, l_quantity, l_extendedprice, part_keys)
    return torch.tensor(total / 7.0, dtype=torch.float64, device=l_partkey.device)


def run_query(
    tables: dict[str, cudf.DataFrame],
    brand_val: str = "Brand#23",
    container_val: str = "MED BOX",
) -> float:
    """
    SQL:
        SELECT sum(l_extendedprice) / 7.0 AS avg_yearly
        FROM lineitem, part
        WHERE p_partkey = l_partkey
          AND p_brand = 'Brand#23'
          AND p_container = 'MED BOX'
          AND l_quantity < (SELECT 0.2 * avg(l_quantity)
                            FROM lineitem
                            WHERE l_partkey = p_partkey);
    Description: TPC-H Q17. Computes the small-quantity order revenue average for parts of a
        given brand and container. Correlated subquery is evaluated as a grouped average over
        all lineitems for each filtered partkey.
    Params:
        brand_val (str): brand filter literal for p_brand.
        container_val (str): container filter literal for p_container.
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    # Filter the part table first
    part_mask = (df_part["p_brand"] == brand_val) & (df_part["p_container"] == container_val)
    df_part_f = df_part[part_mask]

    part_keys_t = torch.as_tensor(df_part_f["p_partkey"].to_cupy(), dtype=torch.int64)
    l_partkey_t = torch.as_tensor(df_lineitem["l_partkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    l_extendedprice_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)

    res = _query_core(l_partkey_t, l_quantity_t, l_extendedprice_t, part_keys_t)
    return float(res.item())
