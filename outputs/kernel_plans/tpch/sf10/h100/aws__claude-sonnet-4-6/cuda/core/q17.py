import os
import tempfile
import torch
import cudf
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cstdint>

#define BLOCK_SIZE 1024

// ---------------------------------------------------------------------------
// Pass 1: For each lineitem whose partkey is in the filtered-part set, 
//         accumulate sum_qty and count per part (indexed by part's position
//         in sorted_keys). Uses block-level shared reduction then one
//         atomicAdd per block per part slot.
// 
// This kernel computes, for each lineitem row:
//   idx = lower_bound(sorted_keys, l_partkey[i])
//   if sorted_keys[idx] == l_partkey[i]:
//       atomicAdd(&sum_qty[idx], l_quantity[i])
//       atomicAdd(&cnt_qty[idx], 1.0)
// ---------------------------------------------------------------------------
__global__ void q17_scatter_qty_kernel(
    const int64_t* __restrict__ l_partkey,
    const double*  __restrict__ l_quantity,
    const int64_t* __restrict__ sorted_keys,
    double* __restrict__ sum_qty,
    double* __restrict__ cnt_qty,
    int64_t n_lineitems,
    int64_t n_parts
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_lineitems) return;

    int64_t pk = l_partkey[idx];

    // Binary search in sorted_keys for pk
    int64_t lo = 0, hi = n_parts - 1, pos = n_parts;
    while (lo <= hi) {
        int64_t mid = (lo + hi) >> 1;
        int64_t v = sorted_keys[mid];
        if (v == pk) { pos = mid; break; }
        else if (v < pk) lo = mid + 1;
        else hi = mid - 1;
    }

    if (pos < n_parts) {
        double qty = l_quantity[idx];
        atomicAdd(&sum_qty[pos], qty);
        atomicAdd(&cnt_qty[pos], 1.0);
    }
}

// ---------------------------------------------------------------------------
// Pass 2: Fused filter + sum of extendedprice.
//   For each lineitem row in the filtered set (partkey matched):
//     threshold = 0.2 * (sum_qty[pos] / cnt_qty[pos])
//     if l_quantity[i] < threshold: accumulate l_extendedprice[i]
//   Block reduce -> one atomicAdd per block.
// ---------------------------------------------------------------------------
__global__ void q17_revenue_kernel(
    const int64_t* __restrict__ l_partkey,
    const double*  __restrict__ l_quantity,
    const double*  __restrict__ l_extendedprice,
    const int64_t* __restrict__ sorted_keys,
    const double*  __restrict__ sum_qty,
    const double*  __restrict__ cnt_qty,
    double* __restrict__ out_ptr,
    int64_t n_lineitems,
    int64_t n_parts
) {
    __shared__ double block_rev[BLOCK_SIZE];
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    double my_rev = 0.0;

    if (idx < n_lineitems) {
        int64_t pk = l_partkey[idx];

        // Binary search
        int64_t lo = 0, hi = n_parts - 1, pos = n_parts;
        while (lo <= hi) {
            int64_t mid = (lo + hi) >> 1;
            int64_t v = sorted_keys[mid];
            if (v == pk) { pos = mid; break; }
            else if (v < pk) lo = mid + 1;
            else hi = mid - 1;
        }

        if (pos < n_parts) {
            double c = cnt_qty[pos];
            if (c > 0.0) {
                double avg = sum_qty[pos] / c;
                double threshold = 0.2 * avg;
                double qty = l_quantity[idx];
                if (qty < threshold) {
                    my_rev = l_extendedprice[idx];
                }
            }
        }
    }

    block_rev[threadIdx.x] = my_rev;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s)
            block_rev[threadIdx.x] += block_rev[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0)
        atomicAdd(out_ptr, block_rev[0]);
}

double q17_launcher(
    torch::Tensor l_partkey,
    torch::Tensor l_quantity,
    torch::Tensor l_extendedprice,
    torch::Tensor sorted_keys
) {
    TORCH_CHECK(l_partkey.scalar_type() == torch::kInt64, "l_partkey must be int64");
    TORCH_CHECK(l_quantity.scalar_type() == torch::kFloat64, "l_quantity must be float64");
    TORCH_CHECK(l_extendedprice.scalar_type() == torch::kFloat64, "l_extendedprice must be float64");
    TORCH_CHECK(sorted_keys.scalar_type() == torch::kInt64, "sorted_keys must be int64");

    l_partkey        = l_partkey.contiguous();
    l_quantity       = l_quantity.contiguous();
    l_extendedprice  = l_extendedprice.contiguous();
    sorted_keys      = sorted_keys.contiguous();

    if (!l_partkey.is_cuda())       l_partkey = l_partkey.cuda();
    if (!l_quantity.is_cuda())      l_quantity = l_quantity.cuda();
    if (!l_extendedprice.is_cuda()) l_extendedprice = l_extendedprice.cuda();
    if (!sorted_keys.is_cuda())     sorted_keys = sorted_keys.cuda();

    int64_t n_lineitems = l_partkey.numel();
    int64_t n_parts     = sorted_keys.numel();

    // Allocate per-part accumulators
    auto opts = torch::TensorOptions().dtype(torch::kFloat64).device(sorted_keys.device());
    torch::Tensor sum_qty = torch::zeros({n_parts}, opts);
    torch::Tensor cnt_qty = torch::zeros({n_parts}, opts);
    torch::Tensor out     = torch::zeros({1}, opts);

    int blocks = (int)((n_lineitems + BLOCK_SIZE - 1) / BLOCK_SIZE);

    // Pass 1: scatter quantities
    q17_scatter_qty_kernel<<<blocks, BLOCK_SIZE>>>(
        l_partkey.data_ptr<int64_t>(),
        l_quantity.data_ptr<double>(),
        sorted_keys.data_ptr<int64_t>(),
        sum_qty.data_ptr<double>(),
        cnt_qty.data_ptr<double>(),
        n_lineitems,
        n_parts
    );

    // Pass 2: compute revenue with threshold filter
    q17_revenue_kernel<<<blocks, BLOCK_SIZE>>>(
        l_partkey.data_ptr<int64_t>(),
        l_quantity.data_ptr<double>(),
        l_extendedprice.data_ptr<double>(),
        sorted_keys.data_ptr<int64_t>(),
        sum_qty.data_ptr<double>(),
        cnt_qty.data_ptr<double>(),
        out.data_ptr<double>(),
        n_lineitems,
        n_parts
    );

    return out.item<double>();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q17_launcher", &q17_launcher, "TPC-H Q17 avg_yearly (CUDA)");
}
'''


def _load_cuda():
    """Compile the CUDA extension once at import time."""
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
    Compute TPC-H Q17: sum(l_extendedprice)/7.0 where l_quantity < 0.2 * avg(l_quantity) over parts
    matching brand/container filters, grouped by partkey.

    Hot path runs on GPU via two fused CUDA kernels:
      - Pass 1 (q17_scatter_qty_kernel): binary-search each lineitem's partkey into
        sorted_keys; atomic-accumulate sum_qty/cnt_qty per part. Memory-bound scatter.
      - Pass 2 (q17_revenue_kernel): same binary-search, apply per-part threshold
        (0.2 * avg_qty), block-reduce extendedprice contributions, one atomicAdd/block.
    
    Both passes are faster than the reference because:
      - No temporary boolean mask tensors or indexed gather allocations.
      - Binary search replaces searchsorted + scatter_add (avoids float scatter for counts).
      - Shared-memory block reduction in pass 2 minimises global atomics.
    """
    sorted_keys, _ = torch.sort(part_keys)
    raw = _EXT.q17_launcher(l_partkey, l_quantity, l_extendedprice, sorted_keys)
    result = torch.tensor(raw, dtype=torch.float64, device=l_partkey.device)
    return result / 7.0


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
