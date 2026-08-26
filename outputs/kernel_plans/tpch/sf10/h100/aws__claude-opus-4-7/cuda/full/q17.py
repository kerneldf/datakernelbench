import os
import tempfile
import torch
import cudf
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 256

// Pass 1: For each lineitem row, find if its partkey is in sorted_keys (binary search).
// If yes, atomically accumulate quantity sum and count into per-part buckets.
__global__ void q17_pass1_kernel(
    const int64_t* __restrict__ l_partkey,
    const double*  __restrict__ l_quantity,
    const int64_t* __restrict__ sorted_keys,
    int64_t n_parts,
    int64_t n_lines,
    double*  __restrict__ sum_qty,
    double*  __restrict__ cnt_qty,
    int32_t* __restrict__ row_idx_out  // -1 if not in part set, else index in sorted_keys
) {
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_lines) return;

    int64_t key = l_partkey[tid];
    // binary search
    int64_t lo = 0, hi = n_parts;
    while (lo < hi) {
        int64_t mid = (lo + hi) >> 1;
        if (sorted_keys[mid] < key) lo = mid + 1;
        else hi = mid;
    }
    int32_t idx = -1;
    if (lo < n_parts && sorted_keys[lo] == key) {
        idx = (int32_t)lo;
        double q = l_quantity[tid];
        atomicAdd(&sum_qty[lo], q);
        atomicAdd(&cnt_qty[lo], 1.0);
    }
    row_idx_out[tid] = idx;
}

// Pass 2: For each lineitem row in the part set, compare l_quantity < 0.2 * avg(qty[part]).
// Block-reduce, atomicAdd one per block to global out.
__global__ void q17_pass2_kernel(
    const double*  __restrict__ l_quantity,
    const double*  __restrict__ l_extendedprice,
    const int32_t* __restrict__ row_idx,
    const double*  __restrict__ sum_qty,
    const double*  __restrict__ cnt_qty,
    int64_t n_lines,
    double* __restrict__ out_ptr
) {
    __shared__ double sdata[BLOCK_SIZE];
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    double my_val = 0.0;

    if (tid < n_lines) {
        int32_t idx = row_idx[tid];
        if (idx >= 0) {
            double cnt = cnt_qty[idx];
            if (cnt > 0.0) {
                double avg = sum_qty[idx] / cnt;
                double thr = 0.2 * avg;
                double q = l_quantity[tid];
                if (q < thr) {
                    my_val = l_extendedprice[tid];
                }
            }
        }
    }

    sdata[threadIdx.x] = my_val;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s)
            sdata[threadIdx.x] += sdata[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0)
        atomicAdd(out_ptr, sdata[0]);
}


double q17_launcher(
    torch::Tensor l_partkey,
    torch::Tensor l_quantity,
    torch::Tensor l_extendedprice,
    torch::Tensor part_keys_sorted
) {
    TORCH_CHECK(l_partkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(l_quantity.scalar_type() == torch::kFloat64);
    TORCH_CHECK(l_extendedprice.scalar_type() == torch::kFloat64);
    TORCH_CHECK(part_keys_sorted.scalar_type() == torch::kInt64);

    if (!l_partkey.is_cuda()) l_partkey = l_partkey.cuda();
    if (!l_quantity.is_cuda()) l_quantity = l_quantity.cuda();
    if (!l_extendedprice.is_cuda()) l_extendedprice = l_extendedprice.cuda();
    if (!part_keys_sorted.is_cuda()) part_keys_sorted = part_keys_sorted.cuda();

    l_partkey = l_partkey.contiguous();
    l_quantity = l_quantity.contiguous();
    l_extendedprice = l_extendedprice.contiguous();
    part_keys_sorted = part_keys_sorted.contiguous();

    int64_t n_lines = l_partkey.numel();
    int64_t n_parts = part_keys_sorted.numel();

    auto opts_f64 = torch::TensorOptions().dtype(torch::kFloat64).device(l_partkey.device());
    auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(l_partkey.device());

    auto sum_qty = torch::zeros({n_parts}, opts_f64);
    auto cnt_qty = torch::zeros({n_parts}, opts_f64);
    auto row_idx = torch::empty({n_lines}, opts_i32);
    auto out = torch::zeros({1}, opts_f64);

    if (n_lines == 0 || n_parts == 0) {
        return 0.0;
    }

    int blocks = (int)((n_lines + BLOCK_SIZE - 1) / BLOCK_SIZE);
    q17_pass1_kernel<<<blocks, BLOCK_SIZE>>>(
        l_partkey.data_ptr<int64_t>(),
        l_quantity.data_ptr<double>(),
        part_keys_sorted.data_ptr<int64_t>(),
        n_parts, n_lines,
        sum_qty.data_ptr<double>(),
        cnt_qty.data_ptr<double>(),
        row_idx.data_ptr<int32_t>()
    );

    q17_pass2_kernel<<<blocks, BLOCK_SIZE>>>(
        l_quantity.data_ptr<double>(),
        l_extendedprice.data_ptr<double>(),
        row_idx.data_ptr<int32_t>(),
        sum_qty.data_ptr<double>(),
        cnt_qty.data_ptr<double>(),
        n_lines,
        out.data_ptr<double>()
    );

    return out.item<double>();
}


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q17_launcher", &q17_launcher, "TPC-H Q17 fused (CUDA)");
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
        extra_cuda_cflags=["-O3", "-arch=sm_90", "--use_fast_math"],
        with_cuda=True,
        build_directory=build_dir,
    )


_EXT = _load_cuda()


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

    Description:
        TPC-H Q17. cuDF filters `part` by brand+container (small dim, string ops stay on cuDF).
        The hot path on lineitem (~60M rows) runs in two fused CUDA kernels:
          - Pass 1: per-row binary search of l_partkey against sorted filtered part keys; on
            match, atomicAdd into per-part sum_qty/cnt_qty buckets and record the part-row index.
          - Pass 2: for matched rows, compare l_quantity < 0.2 * avg(qty[part]) and block-reduce
            l_extendedprice into a single global sum (one atomicAdd per block).
        This avoids materializing intermediate `sel_*` tensors and replaces multiple PyTorch
        passes (searchsorted, scatter_add, gather, mask, sum) with two coalesced GPU passes.

    Params:
        brand_val (str): brand filter literal for p_brand.
        container_val (str): container filter literal for p_container.
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    # Filter part on cuDF (string predicates, ~2M rows) and sort the resulting partkeys.
    part_mask = (df_part["p_brand"] == brand_val) & (df_part["p_container"] == container_val)
    df_part_f = df_part[part_mask]
    part_keys_sorted = df_part_f["p_partkey"].sort_values()

    part_keys_t = torch.as_tensor(part_keys_sorted.to_cupy(), dtype=torch.int64)
    l_partkey_t = torch.as_tensor(df_lineitem["l_partkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    l_extendedprice_t = torch.as_tensor(
        df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64
    )

    if part_keys_t.numel() == 0 or l_partkey_t.numel() == 0:
        return 0.0

    total = _EXT.q17_launcher(
        l_partkey_t, l_quantity_t, l_extendedprice_t, part_keys_t
    )
    return float(total) / 7.0
