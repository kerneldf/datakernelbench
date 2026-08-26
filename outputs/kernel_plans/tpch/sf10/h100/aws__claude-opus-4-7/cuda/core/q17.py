import os
import tempfile
import torch
import cudf
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 256

// Kernel 1: For each lineitem row, find its index in sorted_keys (binary search).
// If found, atomically add quantity to sum_qty[idx] and 1 to cnt_qty[idx].
// Write -1 to row_idx[i] if not in part set, else the index in sorted_keys.
__global__ void q17_match_and_accum(
    const int64_t* __restrict__ l_partkey,
    const double*  __restrict__ l_quantity,
    const int64_t* __restrict__ sorted_keys,
    int64_t n_parts,
    int64_t n_lines,
    double*  __restrict__ sum_qty,
    int64_t* __restrict__ cnt_qty,
    int32_t* __restrict__ row_idx  // -1 or index in sorted_keys
) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_lines) return;

    int64_t key = l_partkey[i];

    // Binary search in sorted_keys
    int64_t lo = 0, hi = n_parts;
    while (lo < hi) {
        int64_t mid = (lo + hi) >> 1;
        if (sorted_keys[mid] < key) lo = mid + 1;
        else hi = mid;
    }

    if (lo < n_parts && sorted_keys[lo] == key) {
        double q = l_quantity[i];
        atomicAdd(&sum_qty[lo], q);
        // atomicAdd on int64 not directly available; use unsigned long long
        atomicAdd((unsigned long long*)&cnt_qty[lo], (unsigned long long)1ULL);
        row_idx[i] = (int32_t)lo;
    } else {
        row_idx[i] = -1;
    }
}

// Kernel 2: For each lineitem row, if row_idx[i] >= 0, check
// l_quantity[i] < 0.2 * (sum_qty[idx] / cnt_qty[idx]); if so, add price to total.
// Block reduction with single atomicAdd per block.
__global__ void q17_final_sum(
    const double*  __restrict__ l_quantity,
    const double*  __restrict__ l_extendedprice,
    const int32_t* __restrict__ row_idx,
    const double*  __restrict__ sum_qty,
    const int64_t* __restrict__ cnt_qty,
    int64_t n_lines,
    double* __restrict__ out_ptr
) {
    __shared__ double sdata[BLOCK_SIZE];
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;

    double my_val = 0.0;
    if (i < n_lines) {
        int32_t idx = row_idx[i];
        if (idx >= 0) {
            int64_t cnt = cnt_qty[idx];
            if (cnt > 0) {
                double avg = sum_qty[idx] / (double)cnt;
                double thresh = 0.2 * avg;
                double q = l_quantity[i];
                if (q < thresh) {
                    my_val = l_extendedprice[i];
                }
            }
        }
    }

    sdata[threadIdx.x] = my_val;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sdata[threadIdx.x] += sdata[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(out_ptr, sdata[0]);
    }
}

double q17_launcher(
    torch::Tensor l_partkey,
    torch::Tensor l_quantity,
    torch::Tensor l_extendedprice,
    torch::Tensor sorted_part_keys
) {
    TORCH_CHECK(l_partkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(l_quantity.scalar_type() == torch::kFloat64);
    TORCH_CHECK(l_extendedprice.scalar_type() == torch::kFloat64);
    TORCH_CHECK(sorted_part_keys.scalar_type() == torch::kInt64);

    if (!l_partkey.is_cuda()) l_partkey = l_partkey.cuda();
    if (!l_quantity.is_cuda()) l_quantity = l_quantity.cuda();
    if (!l_extendedprice.is_cuda()) l_extendedprice = l_extendedprice.cuda();
    if (!sorted_part_keys.is_cuda()) sorted_part_keys = sorted_part_keys.cuda();

    l_partkey = l_partkey.contiguous();
    l_quantity = l_quantity.contiguous();
    l_extendedprice = l_extendedprice.contiguous();
    sorted_part_keys = sorted_part_keys.contiguous();

    int64_t n_lines = l_partkey.numel();
    int64_t n_parts = sorted_part_keys.numel();

    auto opts_f64 = torch::TensorOptions().dtype(torch::kFloat64).device(l_partkey.device());
    auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(l_partkey.device());
    auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(l_partkey.device());

    auto sum_qty = torch::zeros({n_parts}, opts_f64);
    auto cnt_qty = torch::zeros({n_parts}, opts_i64);
    auto row_idx = torch::empty({n_lines}, opts_i32);
    auto out = torch::zeros({1}, opts_f64);

    if (n_lines == 0 || n_parts == 0) {
        return 0.0;
    }

    int blocks = (int)((n_lines + BLOCK_SIZE - 1) / BLOCK_SIZE);

    q17_match_and_accum<<<blocks, BLOCK_SIZE>>>(
        l_partkey.data_ptr<int64_t>(),
        l_quantity.data_ptr<double>(),
        sorted_part_keys.data_ptr<int64_t>(),
        n_parts, n_lines,
        sum_qty.data_ptr<double>(),
        cnt_qty.data_ptr<int64_t>(),
        row_idx.data_ptr<int32_t>()
    );

    q17_final_sum<<<blocks, BLOCK_SIZE>>>(
        l_quantity.data_ptr<double>(),
        l_extendedprice.data_ptr<double>(),
        row_idx.data_ptr<int32_t>(),
        sum_qty.data_ptr<double>(),
        cnt_qty.data_ptr<int64_t>(),
        n_lines,
        out.data_ptr<double>()
    );

    double total = out.item<double>();
    return total / 7.0;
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
    TPC-H Q17 hot path on GPU via two fused CUDA kernels:
      Kernel 1: per-row binary search into sorted filtered partkeys; atomic
                accumulation of sum/count of l_quantity per matched part.
      Kernel 2: per-row threshold check (q < 0.2 * avg_qty[part]) with
                block-shared reduction and one atomicAdd per block for the
                final sum(l_extendedprice).
    Faster than the reference because it avoids materializing intermediate
    selection tensors (sel_idx/sel_qty/sel_price), uses int32 row_idx instead
    of int64, and replaces multiple eager kernels with two passes.
    """
    sorted_keys, _ = torch.sort(part_keys)
    sorted_keys = sorted_keys.contiguous()

    if l_partkey.numel() == 0 or sorted_keys.numel() == 0:
        return torch.tensor(0.0, dtype=torch.float64, device=l_partkey.device)

    res = _EXT.q17_launcher(
        l_partkey.contiguous(),
        l_quantity.contiguous(),
        l_extendedprice.contiguous(),
        sorted_keys,
    )
    return torch.tensor(res, dtype=torch.float64, device=l_partkey.device)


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
