import os
import tempfile
import torch
import cudf
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

#define BLOCK_SIZE 1024

__global__ void q18_kernel(
    const int64_t* __restrict__ orderkey_ptr,
    const double* __restrict__ quantity_ptr,
    double qty_threshold,
    double* __restrict__ sum_ptr,
    int* __restrict__ count_ptr,
    int64_t* __restrict__ key_ptr,
    int64_t n_elements
) {
    extern __shared__ double shared_data[];
    double* sums = shared_data;
    int64_t* keys = (int64_t*)&shared_data[BLOCK_SIZE];

    cg::thread_block tb = cg::this_thread_block();
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t lo = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x);
    int64_t hi = min(static_cast<int64_t>((blockIdx.x + 1) * blockDim.x), n_elements);

    if (idx < n_elements) {
        sums[threadIdx.x] = 0.0;
        keys[threadIdx.x] = -1;
    }
    tb.sync();

    double my_sum = 0.0;
    int64_t my_key = -1;

    for (int64_t i = lo + threadIdx.x; i < hi; i += BLOCK_SIZE) {
        int64_t key = (i < n_elements) ? orderkey_ptr[i] : -1;
        double qty = (i < n_elements) ? quantity_ptr[i] : 0.0;

        if (key != my_key) {
            if (my_key != -1) {
                sums[threadIdx.x] = my_sum;
                keys[threadIdx.x] = my_key;
            }
            my_key = key;
            my_sum = qty;
        } else {
            my_sum += qty;
        }
    }

    if (my_key != -1) {
        sums[threadIdx.x] = my_sum;
        keys[threadIdx.x] = my_key;
    }
    tb.sync();

    for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride && keys[threadIdx.x] != -1 && keys[threadIdx.x + stride] != -1) {
            if (keys[threadIdx.x] == keys[threadIdx.x + stride]) {
                sums[threadIdx.x] += sums[threadIdx.x + stride];
                sums[threadIdx.x + stride] = 0.0;
                keys[threadIdx.x + stride] = -1;
            }
        }
        tb.sync();
    }

    if (threadIdx.x == 0) {
        for (int i = 0; i < BLOCK_SIZE; ++i) {
            if (keys[i] != -1 && sums[i] > qty_threshold) {
                int pos = atomicAdd(count_ptr, 1);
                sum_ptr[pos] = sums[i];
                key_ptr[pos] = keys[i];
            }
        }
    }
}

torch::Tensor q18_launcher(
    torch::Tensor orderkey,
    torch::Tensor quantity,
    double qty_threshold
) {
    TORCH_CHECK(orderkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(quantity.scalar_type() == torch::kFloat64);

    if (!orderkey.is_cuda()) orderkey = orderkey.cuda();
    if (!quantity.is_cuda()) quantity = quantity.cuda();
    orderkey = orderkey.contiguous();
    quantity = quantity.contiguous();

    const int64_t n = orderkey.numel();
    auto sum_out = torch::zeros({n}, quantity.options());
    auto count_out = torch::zeros({1}, torch::kInt32).cuda();
    auto key_out = torch::zeros({n}, orderkey.options());

    int threads = BLOCK_SIZE;
    int blocks = (n + threads - 1) / threads;

    q18_kernel<<<blocks, threads, 2 * threads * sizeof(double)>>>(
        orderkey.data_ptr<int64_t>(),
        quantity.data_ptr<double>(),
        qty_threshold,
        sum_out.data_ptr<double>(),
        count_out.data_ptr<int>(),
        key_out.data_ptr<int64_t>(),
        n
    );

    int count = count_out.item<int>();
    return torch::cat({sum_out.slice(0, 0, count), key_out.slice(0, 0, count)}, 0);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q18_launcher", &q18_launcher, "TPC-H Q18 core (CUDA)");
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
    result = _EXT.q18_launcher(l_orderkey, l_quantity, float(qty_threshold))
    sums = result[:result.size(0)//2]
    keys = result[result.size(0)//2:]
    big_mask = sums > qty_threshold
    big_keys = keys[big_mask]
    big_sums = sums[big_mask]
    unique_keys = torch.unique(l_orderkey)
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
