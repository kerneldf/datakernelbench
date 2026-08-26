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

__device__ int64_t atomicCAS(int64_t* address, int64_t compare, int64_t val) {
    int64_t expected = compare;
    int64_t desired = val;
    return atomicCAS((unsigned long long int*)(address), *(unsigned long long int*)&expected, *(unsigned long long int*)&desired);
}

__global__ void q18_kernel(
    const int64_t* __restrict__ orderkey_ptr,
    const double* __restrict__ quantity_ptr,
    double* __restrict__ sum_buffer,
    int64_t* __restrict__ key_buffer,
    int* __restrict__ count_ptr,
    int64_t n_elements,
    int max_groups
) {
    extern __shared__ double shared_data[];
    double* block_sums = shared_data;
    int64_t* block_keys = (int64_t*)&shared_data[BLOCK_SIZE];

    cg::thread_block tb = cg::this_thread_block();
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t lo = idx;
    int64_t hi = min(static_cast<int64_t>((blockIdx.x + 1) * blockDim.x), n_elements);

    double my_sum = 0.0;
    int64_t my_key = -1;

    for (int64_t i = lo; i < hi; i += BLOCK_SIZE) {
        if (i < n_elements) {
            int64_t key = orderkey_ptr[i];
            double qty = quantity_ptr[i];

            if (key != my_key) {
                if (my_key != -1) {
                    for (int offset = 0; offset < BLOCK_SIZE; ++offset) {
                        int slot = (threadIdx.x + offset) % BLOCK_SIZE;
                        if (atomicCAS(&block_keys[slot], -1, my_key) == -1) {
                            while (true) {
                                double existing = block_sums[slot];
                                double new_val = existing + my_sum;
                                double old_val = atomicCAS(reinterpret_cast<int64_t*>(&block_sums[slot]),
                                                         *reinterpret_cast<int64_t*>(&existing),
                                                         *reinterpret_cast<int64_t*>(&new_val));
                                if (*reinterpret_cast<double*>(&old_val) == existing) break;
                            }
                            break;
                        }
                    }
                }
                my_key = key;
                my_sum = qty;
            } else {
                my_sum += qty;
            }
        }
    }

    if (my_key != -1) {
        for (int offset = 0; offset < BLOCK_SIZE; ++offset) {
            int slot = (threadIdx.x + offset) % BLOCK_SIZE;
            if (atomicCAS(&block_keys[slot], -1, my_key) == -1) {
                while (true) {
                    double existing = block_sums[slot];
                    double new_val = existing + my_sum;
                    double old_val = atomicCAS(reinterpret_cast<int64_t*>(&block_sums[slot]), *reinterpret_cast<int64_t*>(&existing), *reinterpret_cast<int64_t*>(&new_val));
                    if (*reinterpret_cast<double*>(&old_val) == existing) break;
                }
                break;
            }
        }
    }
    tb.sync();

    if (threadIdx.x < BLOCK_SIZE && block_keys[threadIdx.x] != -1) {
        int pos = atomicAdd(count_ptr, 1);
        if (pos < max_groups) {
            sum_buffer[pos] = block_sums[threadIdx.x];
            key_buffer[pos] = block_keys[threadIdx.x];
            for (int offset = 1; offset < BLOCK_SIZE; ++offset) {
                int source = (threadIdx.x + offset) % BLOCK_SIZE;
                if (block_keys[threadIdx.x] == block_keys[source]) {
                    double add = block_sums[source];
                    while (add > 0.0) {
                        double existing = sum_buffer[pos];
                        double new_val = existing + add;
                        double old_val = atomicCAS(reinterpret_cast<int64_t*>(&sum_buffer[pos]),
                                                  *reinterpret_cast<int64_t*>(&existing),
                                                  *reinterpret_cast<int64_t*>(&new_val));
                        if (*reinterpret_cast<double*>(&old_val) == existing) {
                            add = 0.0;
                            block_keys[source] = -1;
                        }
                    }
                }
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

    int64_t n = orderkey.numel();
    int max_groups = min(n, static_cast<int64_t>(1000000));

    auto sum_buffer = torch::zeros({max_groups}, quantity.options());
    auto key_buffer = torch::zeros({max_groups}, orderkey.options());
    auto count_buffer = torch::zeros({1}, torch::kInt32).cuda();

    int threads = BLOCK_SIZE;
    int blocks = (n + threads - 1) / threads;

    q18_kernel<<<blocks, threads, 2 * threads * sizeof(double)>>>(
        orderkey.data_ptr<int64_t>(),
        quantity.data_ptr<double>(),
        sum_buffer.data_ptr<double>(),
        key_buffer.data_ptr<int64_t>(),
        count_buffer.data_ptr<int>(),
        n,
        max_groups
    );

    int count = count_buffer.item<int>();
    return torch::cat({
        sum_buffer.slice(0, 0, count),
        key_buffer.slice(0, 0, count)
    }, 0);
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
    sums = result[result.size(0)//2:]
    keys = result[:result.size(0)//2]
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
