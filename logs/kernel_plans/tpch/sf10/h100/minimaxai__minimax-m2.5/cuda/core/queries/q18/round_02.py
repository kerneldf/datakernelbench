import os
import tempfile
import torch
import cudf
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define BLOCK_SIZE 1024
#define MAX_GROUPS_PER_BLOCK 8192

__global__ void block_reduce_kernel(
    const int64_t* __restrict__ sorted_keys,
    const double* __restrict__ sorted_qty,
    double* __restrict__ group_sum,
    int64_t n
) {
    extern __shared__ double shared_buf[];
    int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t local_tid = threadIdx.x;
    
    double my_sum = 0.0;
    int64_t my_group = -1;
    
    // Each thread processes multiple elements
    for (int64_t i = tid; i < n; i += gridDim.x * blockDim.x) {
        int64_t g = sorted_keys[i];
        double v = sorted_qty[i];
        if (my_group == -1) {
            my_group = g;
            my_sum = v;
        } else if (my_group == g) {
            my_sum += v;
        } else {
            // Different group - need to flush my_sum atomically
            atomicAdd(&group_sum[my_group], my_sum);
            my_group = g;
            my_sum = v;
        }
    }
    
    // Flush remaining
    if (my_group != -1) {
        atomicAdd(&group_sum[my_group], my_sum);
    }
}

torch::Tensor block_reduce_launcher(
    torch::Tensor sorted_keys,
    torch::Tensor sorted_qty,
    int64_t num_groups
) {
    TORCH_CHECK(sorted_keys.is_cuda(), "sorted_keys must be CUDA");
    TORCH_CHECK(sorted_qty.is_cuda(), "sorted_qty must be CUDA");
    TORCH_CHECK(sorted_keys.scalar_type() == torch::kInt64);
    TORCH_CHECK(sorted_qty.scalar_type() == torch::kFloat64);

    sorted_keys = sorted_keys.contiguous();
    sorted_qty = sorted_qty.contiguous();

    auto group_sum = torch::zeros({num_groups}, sorted_qty.options());

    int64_t n = sorted_keys.numel();
    // Use many blocks for parallelism
    int64_t num_blocks = std::min((int64_t)4096, (n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    
    block_reduce_kernel<<<num_blocks, BLOCK_SIZE>>>(
        sorted_keys.data_ptr<int64_t>(),
        sorted_qty.data_ptr<double>(),
        group_sum.data_ptr<double>(),
        n
    );

    cudaDeviceSynchronize();
    return group_sum;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("block_reduce_launcher", &block_reduce_launcher, "Block-reduced group sum");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q18_cuda_")
    cu_path = os.path.join(tmpdir, "_q18_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q18_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()


def _query_core(
    l_orderkey: torch.Tensor,
    l_quantity: torch.Tensor,
    qty_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Computes per-order sum of l_quantity, then filters those orders whose
    summed quantity exceeds the threshold. Returns the unique big order keys,
    along with (for the eventual join) sorted unique orderkeys + sums.
    Uses a block-level reduced CUDA kernel for group accumulation.
    """
    # Ensure inputs are on CUDA and contiguous
    if not l_orderkey.is_cuda:
        l_orderkey = l_orderkey.cuda()
    if not l_quantity.is_cuda:
        l_quantity = l_quantity.cuda()
    l_orderkey = l_orderkey.contiguous()
    l_quantity = l_quantity.contiguous()

    # 1) Sort order keys
    sorted_keys, indices = torch.sort(l_orderkey)
    sorted_qty = l_quantity[indices]

    # 2) Identify group boundaries
    n = sorted_keys.shape[0]
    boundaries = torch.empty(n, dtype=torch.bool, device=sorted_keys.device)
    boundaries[0] = True
    if n > 1:
        boundaries[1:] = sorted_keys[1:] != sorted_keys[:-1]

    # 3) Number of distinct order keys
    num_groups = int(boundaries.sum().item())

    # 4) Compute per-group sum using optimized CUDA kernel
    group_sum = _EXT.block_reduce_launcher(sorted_keys, sorted_qty, num_groups)

    # Ensure kernel finished
    torch.cuda.synchronize()

    # 5) Extract unique order keys (first element of each group)
    unique_keys = sorted_keys[boundaries]

    # 6) Filter groups where sum > qty_threshold
    mask = group_sum > qty_threshold
    big_keys = unique_keys[mask]
    big_sums = group_sum[mask]

    return big_keys, big_sums, unique_keys


def run_query(tables: dict[str, cudf.DataFrame], qty_threshold: float = 300.0, limit: int = 100) -> cudf.DataFrame:
    """
    SQL:
      SELECT c_name, c_custkey, o_orderkey, o_orderdate, o_totalprice, sum(l_quantity)
      FROM customer, orders, lineitem
      WHERE o_orderkey IN (
          SELECT l_orderkey FROM lineitem GROUP BY l_orderkey HAVING sum(l_quantity) > 300)
        AND c_custkey = o_custkey
        AND o_orderkey = l_orderkey
      GROUP BY c_name, c_custkey, o_orderkey, o_orderdate, o_totalprice
      ORDER BY o_totalprice DESC, o_orderdate
      LIMIT 100;
    Description: TPC-H Q18 — finds the top 100 customers with the largest-quantity orders.
    Params:
      qty_threshold (float): HAVING sum(l_quantity) > threshold.
      limit (int): number of rows to return.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    # --- Compute big orderkeys (HAVING sum(l_quantity) > threshold) in the core ---
    l_orderkey_t = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)

    big_keys_t, big_sums_t, _ = _query_core(l_orderkey_t, l_quantity_t, float(qty_threshold))

    # Build a cuDF DataFrame of qualifying orderkeys + their total quantity
    df_big = cudf.DataFrame({
        "o_orderkey": cudf.Series(big_keys_t),
        "sum_qty": cudf.Series(big_sums_t),
    })

    # Semi-join orders with big orderkeys, then join with customer
    orders_filtered = df_orders.merge(df_big, left_on="o_orderkey", right_on="o_orderkey", how="inner")
    joined = orders_filtered.merge(
        df_customer[["c_custkey", "c_name"]],
        left_on="o_custkey", right_on="c_custkey", how="inner"
    )

    # Order by o_totalprice DESC, o_orderdate ASC
    joined = joined.sort_values(
        by=["o_totalprice", "o_orderdate"], ascending=[False, True]
    ).head(limit)

    result = cudf.DataFrame({
        "c_name": joined["c_name"].reset_index(drop=True),
        "c_custkey": joined["c_custkey"].reset_index(drop=True),
        "o_orderkey": joined["o_orderkey"].reset_index(drop=True),
        "o_orderdate": joined["o_orderdate"].reset_index(drop=True),
        "o_totalprice": joined["o_totalprice"].reset_index(drop=True),
        "sum(l_quantity)": joined["sum_qty"].reset_index(drop=True),
    })
    return result
