import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cstdint>

#define BLOCK_SIZE 256

__global__ void q18_agg_kernel(
    const int64_t* __restrict__ keys,
    const double* __restrict__ vals,
    int64_t n,
    int64_t* __restrict__ out_keys,
    double* __restrict__ out_vals,
    int64_t* __restrict__ out_cnt
) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int64_t start = (int64_t)bid * BLOCK_SIZE;
    int64_t end = start + BLOCK_SIZE;
    if (end > n) end = n;

    // Simple per-thread accumulation of consecutive same keys
    int64_t my_key = -1;
    double my_sum = 0.0;
    int my_cnt = 0;

    for (int64_t i = start + tid; i < end; i += BLOCK_SIZE) {
        int64_t k = keys[i];
        double v = vals[i];
        if (my_key == -1) {
            my_key = k;
            my_sum = v;
            my_cnt = 1;
        } else if (my_key == k) {
            my_sum += v;
            my_cnt++;
        } else {
            // Output previous key
            int pos = (int)atomicAdd((unsigned long long*)out_cnt, (unsigned long long)1);
            out_keys[pos] = my_key;
            out_vals[pos] = my_sum;
            my_key = k;
            my_sum = v;
            my_cnt = 1;
        }
    }

    if (my_key != -1) {
        int pos = (int)atomicAdd((unsigned long long*)out_cnt, (unsigned long long)1);
        out_keys[pos] = my_key;
        out_vals[pos] = my_sum;
    }
}

void launch_agg(
    torch::Tensor keys,
    torch::Tensor vals,
    torch::Tensor out_keys,
    torch::Tensor out_vals,
    torch::Tensor out_cnt
) {
    int64_t n = keys.numel();
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;

    int64_t max_out = n;
    out_keys.resize_({max_out});
    out_vals.resize_({max_out});
    out_cnt.resize_({1});
    out_cnt.zero_();

    q18_agg_kernel<<<blocks, BLOCK_SIZE>>>(
        keys.data_ptr<int64_t>(),
        vals.data_ptr<double>(),
        n,
        out_keys.data_ptr<int64_t>(),
        out_vals.data_ptr<double>(),
        out_cnt.data_ptr<int64_t>()
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_agg", &launch_agg, "Partial aggregation");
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
        name="q18_cuda_ext_v8",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90", "--expt-relaxed-constexpr"],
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
    GPU partial aggregation -> CPU scatter_add for final dedup -> filter.
    """
    # Sort keys so consecutive same keys appear together
    sorted_keys, sort_idx = torch.sort(l_orderkey)
    sorted_vals = l_quantity[sort_idx]

    # Run partial CUDA aggregation
    partial_keys = torch.empty(0, dtype=torch.int64, device=l_orderkey.device)
    partial_vals = torch.empty(0, dtype=torch.float64, device=l_quantity.device)
    partial_cnt = torch.empty(1, dtype=torch.int64, device=l_orderkey.device)

    _EXT.launch_agg(
        sorted_keys.contiguous(),
        sorted_vals.contiguous(),
        partial_keys,
        partial_vals,
        partial_cnt
    )

    np = partial_cnt.item()

    if np == 0:
        return (
            torch.empty(0, dtype=torch.int64, device=l_orderkey.device),
            torch.empty(0, dtype=torch.float64, device=l_quantity.device),
            torch.empty(0, dtype=torch.int64, device=l_orderkey.device)
        )

    # CPU dedup with scatter_add
    pkeys = partial_keys[:np].cpu()
    pvals = partial_vals[:np].cpu()

    ukeys, inv = torch.unique(pkeys, return_inverse=True)
    usums = torch.zeros(ukeys.size(0), dtype=torch.float64)
    usums.scatter_add_(0, inv, pvals)

    mask = usums > qty_threshold
    big_keys = ukeys[mask].to(l_orderkey.device)
    big_sums = usums[mask].to(l_quantity.device)

    return big_keys, big_sums, big_keys.clone()

def run_query(
    tables: dict[str, cudf.DataFrame],
    qty_threshold: float = 300.0,
    limit: int = 100
) -> cudf.DataFrame:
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
    Description: TPC-H Q18 with fused CUDA partial aggregation on sorted data.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    # Move to GPU tensors
    l_orderkey_t = torch.as_tensor(
        df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64
    ).cuda()
    l_quantity_t = torch.as_tensor(
        df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64
    ).cuda()

    big_keys_t, big_sums_t, _ = _query_core(
        l_orderkey_t, l_quantity_t, float(qty_threshold)
    )

    df_big = cudf.DataFrame({
        "o_orderkey": cudf.Series(big_keys_t.cpu()),
        "sum_qty": cudf.Series(big_sums_t.cpu()),
    })

    orders_filtered = df_orders.merge(
        df_big, left_on="o_orderkey", right_on="o_orderkey", how="inner"
    )

    joined = orders_filtered.merge(
        df_customer[["c_custkey", "c_name"]],
        left_on="o_custkey", right_on="c_custkey", how="inner"
    )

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
