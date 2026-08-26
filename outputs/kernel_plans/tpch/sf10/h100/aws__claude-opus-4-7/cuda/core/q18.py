import os
import tempfile
import torch
import cudf
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 256

// Sort-based group-by sum: input l_orderkey is unsorted; we use a hash-based
// approach via segmented reduction after sorting OR we use an open-addressing
// hash table. For TPC-H Q18 at SF=10, lineitem ~60M rows, ~15M distinct orderkeys.
// We use an open-addressing hash table on GPU with linear probing.
//
// Hash table size: next power of 2 >= 2 * num_unique_keys (we use 2 * num_orders
// upper bound, but caller passes table size). Slot stores (key, sum).
// Empty slot key sentinel: -1.

__global__ void hash_insert_and_sum_kernel(
    const int64_t* __restrict__ keys,
    const double*  __restrict__ vals,
    int64_t* __restrict__ table_keys,
    double*  __restrict__ table_sums,
    int64_t n_rows,
    int64_t table_size,    // power of 2
    int64_t table_mask     // table_size - 1
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_rows) return;
    int64_t k = keys[idx];
    double  v = vals[idx];

    // Hash function: a simple multiplicative hash (Knuth) on int64.
    uint64_t h = (uint64_t)k;
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33;
    int64_t slot = (int64_t)(h & (uint64_t)table_mask);

    while (true) {
        int64_t cur = table_keys[slot];
        if (cur == k) {
            atomicAdd(&table_sums[slot], v);
            return;
        }
        if (cur == -1) {
            // try to claim
            unsigned long long* addr = (unsigned long long*)&table_keys[slot];
            unsigned long long expected = (unsigned long long)(int64_t)-1;
            unsigned long long desired  = (unsigned long long)k;
            unsigned long long old = atomicCAS(addr, expected, desired);
            if (old == expected || (int64_t)old == k) {
                atomicAdd(&table_sums[slot], v);
                return;
            }
            // else: collision changed the slot to another key; re-check it
            continue;
        }
        slot = (slot + 1) & table_mask;
    }
}

// Extract slots with sum > threshold into output arrays via atomic counter.
__global__ void extract_big_kernel(
    const int64_t* __restrict__ table_keys,
    const double*  __restrict__ table_sums,
    int64_t table_size,
    double threshold,
    int64_t* __restrict__ out_keys,
    double*  __restrict__ out_sums,
    int* __restrict__ out_count
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= table_size) return;
    int64_t k = table_keys[idx];
    if (k == -1) return;
    double s = table_sums[idx];
    if (s > threshold) {
        int pos = atomicAdd(out_count, 1);
        out_keys[pos] = k;
        out_sums[pos] = s;
    }
}

__global__ void init_table_kernel(
    int64_t* __restrict__ table_keys,
    double*  __restrict__ table_sums,
    int64_t table_size
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= table_size) return;
    table_keys[idx] = -1;
    table_sums[idx] = 0.0;
}

std::vector<torch::Tensor> q18_groupby_having(
    torch::Tensor l_orderkey,
    torch::Tensor l_quantity,
    double threshold,
    int64_t max_unique_estimate
) {
    TORCH_CHECK(l_orderkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(l_quantity.scalar_type() == torch::kFloat64);
    if (!l_orderkey.is_cuda()) l_orderkey = l_orderkey.cuda();
    if (!l_quantity.is_cuda()) l_quantity = l_quantity.cuda();
    l_orderkey = l_orderkey.contiguous();
    l_quantity = l_quantity.contiguous();

    int64_t n = l_orderkey.numel();

    // Choose hash table size: next power of two >= 2 * estimate, min 1024.
    int64_t target = max_unique_estimate * 2;
    if (target < 1024) target = 1024;
    int64_t tsize = 1;
    while (tsize < target) tsize <<= 1;
    int64_t tmask = tsize - 1;

    auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(l_orderkey.device());
    auto opts_f64 = torch::TensorOptions().dtype(torch::kFloat64).device(l_orderkey.device());
    auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(l_orderkey.device());

    auto table_keys = torch::empty({tsize}, opts_i64);
    auto table_sums = torch::empty({tsize}, opts_f64);

    int init_blocks = (int)((tsize + BLOCK_SIZE - 1) / BLOCK_SIZE);
    init_table_kernel<<<init_blocks, BLOCK_SIZE>>>(
        table_keys.data_ptr<int64_t>(),
        table_sums.data_ptr<double>(),
        tsize
    );

    int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    hash_insert_and_sum_kernel<<<blocks, BLOCK_SIZE>>>(
        l_orderkey.data_ptr<int64_t>(),
        l_quantity.data_ptr<double>(),
        table_keys.data_ptr<int64_t>(),
        table_sums.data_ptr<double>(),
        n, tsize, tmask
    );

    // Extract slots with sum > threshold.
    auto out_keys = torch::empty({tsize}, opts_i64);
    auto out_sums = torch::empty({tsize}, opts_f64);
    auto out_count = torch::zeros({1}, opts_i32);

    extract_big_kernel<<<init_blocks, BLOCK_SIZE>>>(
        table_keys.data_ptr<int64_t>(),
        table_sums.data_ptr<double>(),
        tsize, threshold,
        out_keys.data_ptr<int64_t>(),
        out_sums.data_ptr<double>(),
        out_count.data_ptr<int>()
    );

    int n_big = out_count.cpu().item<int>();
    auto big_keys = out_keys.narrow(0, 0, n_big).clone();
    auto big_sums = out_sums.narrow(0, 0, n_big).clone();

    return {big_keys, big_sums};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q18_groupby_having", &q18_groupby_having,
          "TPC-H Q18 group-by orderkey + HAVING sum(qty) > threshold (CUDA)");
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
        extra_cuda_cflags=["-O3", "-arch=sm_90", "--use_fast_math"],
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
    Hot path: fused hash-based group-by sum on (l_orderkey, l_quantity) plus
    HAVING filter, all in one CUDA pass over lineitem.

    What runs where:
      - Single CUDA kernel does atomic hashed accumulation directly on the raw
        lineitem columns (memory-bound, one HBM pass over ~60M rows).
      - A second tiny kernel filters slots where sum > threshold.
      - Avoids torch.unique + scatter_add_ (multi-pass sort + scatter).

    Why faster:
      - One streaming pass over l_orderkey/l_quantity instead of unique-sort +
        inverse + scatter_add (≥3 passes of ~60M elements each).
      - Open-addressing hash with one atomicAdd per row to a 50MB-friendly table.
      - No materialization of the full (unique_keys, sums) arrays; we extract
        only the qualifying "big" subset.

    Returns (big_keys, big_sums, unique_keys_placeholder) to match reference
    signature; the third value is unused by run_query and we return big_keys
    again to satisfy the tuple contract cheaply.
    """
    # Upper bound on unique orderkeys ~= number of rows in orders, but since
    # we only have lineitem here, use n_rows as a safe upper bound. For TPC-H,
    # unique orderkeys in lineitem = number of orders ≈ n/4. We pass n itself
    # to be safe; table size is next pow2 of 2*n which is up to ~256M entries
    # (≈ 6 GB) for SF=10 — too big. Use a tighter estimate: n / 2.
    n = int(l_orderkey.numel())
    # Lineitem averages ~4 rows per order; unique keys ~= n/4. Use n/2 as
    # generous upper bound to keep load factor < 0.5 after doubling in C++.
    est_unique = max(n // 2, 1024)

    out = _EXT.q18_groupby_having(
        l_orderkey, l_quantity, float(qty_threshold), int(est_unique)
    )
    big_keys, big_sums = out[0], out[1]
    return big_keys, big_sums, big_keys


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
