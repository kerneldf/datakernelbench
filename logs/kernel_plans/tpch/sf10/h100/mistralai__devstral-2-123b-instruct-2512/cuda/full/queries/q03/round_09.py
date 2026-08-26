import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <vector>
#include <algorithm>

#define BLOCK_SIZE 1024
#define MAX_GROUPS 2000000

// First pass: count each unique group
__global__ void count_groups_kernel(
    const int64_t* l_orderkey,
    const int32_t* o_orderdate_days,
    const int32_t* o_shippriority,
    const int32_t* l_shipdate_days,
    const int32_t* o_orderdate_days_full,
    int32_t shipdate_lo_days,
    int32_t orderdate_hi_days,
    long* group_counts,
    int64_t n_elements
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elements) return;

    int32_t shipdate = l_shipdate_days[idx];
    int32_t orderdate = o_orderdate_days_full[idx];
    bool keep = (shipdate > shipdate_lo_days) && (orderdate < orderdate_hi_days);
    if (!keep) return;

    int64_t lk = l_orderkey[idx];
    int32_t od = o_orderdate_days[idx];
    int32_t sp = o_shippriority[idx];

    // Hash the group key to a slot in the counts array
    uint64_t hash = ((uint64_t)lk ^ ((uint64_t)od << 16) ^ ((uint64_t)sp << 32)) % MAX_GROUPS;
    atomicAdd(&group_counts[hash], 1);
}

// Second pass: aggregate revenue and store group keys
__global__ void aggregate_revenue_kernel(
    const int64_t* l_orderkey,
    const double* l_extendedprice,
    const double* l_discount,
    const int32_t* o_orderdate_days,
    const int32_t* o_shippriority,
    const int32_t* l_shipdate_days,
    const int32_t* o_orderdate_days_full,
    int32_t shipdate_lo_days,
    int32_t orderdate_hi_days,
    double* group_rev,
    long* group_keys_lo,
    long* group_keys_hi,
    long* group_counts,
    int64_t n_elements
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elements) return;

    int32_t shipdate = l_shipdate_days[idx];
    int32_t orderdate = o_orderdate_days_full[idx];
    bool keep = (shipdate > shipdate_lo_days) && (orderdate < orderdate_hi_days);
    if (!keep) return;

    int64_t lk = l_orderkey[idx];
    int32_t od = o_orderdate_days[idx];
    int32_t sp = o_shippriority[idx];
    double revenue = l_extendedprice[idx] * (1.0 - l_discount[idx]);

    uint64_t hash = ((uint64_t)lk ^ ((uint64_t)od << 16) ^ ((uint64_t)sp << 32)) % MAX_GROUPS;
    if (group_counts[hash] > 0) {
        atomicAdd(&group_rev[hash], revenue);
        // Store the keys in two longs
        group_keys_lo[hash] = lk;
        group_keys_hi[hash] = ((long)od << 32) | sp;
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q3_forward", [](torch::Tensor l_orderkey,
                          torch::Tensor l_extendedprice,
                          torch::Tensor l_discount,
                          torch::Tensor l_shipdate_days,
                          torch::Tensor o_orderdate_days,
                          torch::Tensor o_shippriority,
                          int32_t shipdate_lo_days,
                          int32_t orderdate_hi_days,
                          int64_t n_elements)
    {
        auto opts_d = torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCUDA);
        auto opts_l = torch::TensorOptions().dtype(torch::kLong).device(torch::kCUDA);

        auto group_counts = torch::zeros({MAX_GROUPS}, opts_l);
        auto group_rev = torch::zeros({MAX_GROUPS}, opts_d);
        auto group_keys_lo = torch::zeros({MAX_GROUPS}, opts_l);
        auto group_keys_hi = torch::zeros({MAX_GROUPS}, opts_l);

        dim3 blocks((n_elements + BLOCK_SIZE - 1) / BLOCK_SIZE);
        dim3 threads(BLOCK_SIZE);

        // First pass: count groups
        count_groups_kernel<<<blocks, threads>>>(
            l_orderkey.data_ptr<int64_t>(),
            o_orderdate_days.data_ptr<int32_t>(),
            o_shippriority.data_ptr<int32_t>(),
            l_shipdate_days.data_ptr<int32_t>(),
            l_shipdate_days.data_ptr<int32_t>(),
            shipdate_lo_days,
            orderdate_hi_days,
            group_counts.data_ptr<long>(),
            n_elements
        );

        // Second pass: aggregate revenue
        aggregate_revenue_kernel<<<blocks, threads>>>(
            l_orderkey.data_ptr<int64_t>(),
            l_extendedprice.data_ptr<double>(),
            l_discount.data_ptr<double>(),
            o_orderdate_days.data_ptr<int32_t>(),
            o_shippriority.data_ptr<int32_t>(),
            l_shipdate_days.data_ptr<int32_t>(),
            l_shipdate_days.data_ptr<int32_t>(),
            shipdate_lo_days,
            orderdate_hi_days,
            group_rev.data_ptr<double>(),
            group_keys_lo.data_ptr<long>(),
            group_keys_hi.data_ptr<long>(),
            group_counts.data_ptr<long>(),
            n_elements
        );

        return std::make_tuple(group_rev, group_keys_lo, group_keys_hi, group_counts);
    });
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q3_cuda_")
    cu_path = os.path.join(tmpdir, "_q3_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q3_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()

def run_query(
    tables: dict[str, cudf.DataFrame],
    mktsegment: str = "BUILDING",
    orderdate_hi: str = "1995-03-15",
    shipdate_lo: str = "1995-03-15",
    top_n: int = 10,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT l_orderkey,
               sum(l_extendedprice * (1 - l_discount)) AS revenue,
               o_orderdate,
               o_shippriority
        FROM customer, orders, lineitem
        WHERE c_mktsegment = 'BUILDING'
          AND c_custkey = o_custkey
          AND l_orderkey = o_orderkey
          AND o_orderdate < CAST('1995-03-15' AS date)
          AND l_shipdate > CAST('1995-03-15' AS date)
        GROUP BY l_orderkey, o_orderdate, o_shippriority
        ORDER BY revenue DESC, o_orderdate
        LIMIT 10;
    Description: TPC-H Q3 - Shipping Priority. Joins customer, orders, lineitem;
                 filters by market segment and date predicates; aggregates revenue
                 per (orderkey, orderdate, shippriority); returns top-N by revenue.
                 Uses two-pass CUDA kernel for group counting and revenue aggregation.
    Params:
        mktsegment (str): customer market segment filter.
        orderdate_hi (str): exclusive upper bound on o_orderdate.
        shipdate_lo (str): exclusive lower bound on l_shipdate.
        top_n (int): LIMIT value.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    orderdate_hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)

    cust_f = df_customer[df_customer["c_mktsegment"] == mktsegment][["c_custkey"]]

    co = cust_f.merge(df_orders, left_on="c_custkey", right_on="o_custkey")

    col = co.merge(df_lineitem, left_on="o_orderkey", right_on="l_orderkey")

    orderdate_days = (col["o_orderdate"].astype("int64") // 86400).astype("int32").to_cupy()
    l_shipdate_days = (col["l_shipdate"].astype("int64") // 86400).astype("int32").to_cupy()

    l_orderkey_t = torch.as_tensor(col["l_orderkey"].to_cupy(), dtype=torch.int64).contiguous().cuda()
    l_extendedprice_t = torch.as_tensor(col["l_extendedprice"].to_cupy(), dtype=torch.float64).contiguous().cuda()
    l_discount_t = torch.as_tensor(col["l_discount"].to_cupy(), dtype=torch.float64).contiguous().cuda()
    l_shipdate_days_t = torch.as_tensor(l_shipdate_days, dtype=torch.int32).contiguous().cuda()
    o_orderdate_days_t = torch.as_tensor(orderdate_days, dtype=torch.int32).contiguous().cuda()
    o_shippriority_t = torch.as_tensor(col["o_shippriority"].to_cupy(), dtype=torch.int32).contiguous().cuda()

    group_rev, group_keys_lo, group_keys_hi, group_counts = _EXT.q3_forward(
        l_orderkey_t,
        l_extendedprice_t,
        l_discount_t,
        l_shipdate_days_t,
        o_orderdate_days_t,
        o_shippriority_t,
        shipdate_lo_days,
        orderdate_hi_days,
        int(col.shape[0])
    )

    # Find active groups
    active_mask = group_counts > 0
    active_indices = torch.nonzero(active_mask).squeeze(1)
    if active_indices.numel() == 0:
        return cudf.DataFrame({
            "l_orderkey": [],
            "revenue": [],
            "o_orderdate": cudf.Series([], dtype="datetime64[s]"),
            "o_shippriority": [],
        })

    # Extract keys and revenues
    keys_lo = group_keys_lo[active_indices]
    keys_hi = group_keys_hi[active_indices]
    revs = group_rev[active_indices]

    # Convert keys from encoded format
    lk = keys_lo.cpu().numpy()
    od = (keys_hi >> 32).cpu().numpy().astype(int)
    sp = (keys_hi & 0xFFFFFFFF).cpu().numpy().astype(int)

    # Sort by revenue DESC, then orderdate ASC
    rev_sorted, sort_idx = torch.sort(revs, descending=True, stable=True)
    sorted_lk = lk[sort_idx.cpu().numpy()]
    sorted_od = od[sort_idx.cpu().numpy()]
    sorted_sp = sp[sort_idx.cpu().numpy()]
    sorted_revs = revs[sort_idx].cpu().numpy()

    # Second sort by orderdate ASC (within same revenue)
    combined = list(zip(sorted_revs, sorted_od, sorted_lk, sorted_sp))
    combined.sort(key=lambda x: (x[1], x[0]))  # Secondary sort by orderdate ASC
    combined.sort(key=lambda x: x[0], reverse=True)  # Primary sort by revenue DESC

    # Take top N
    top_data = combined[:top_n]
    lk_top = [x[2] for x in top_data]
    rev_top = [x[0] for x in top_data]
    od_top = [x[1] for x in top_data]
    sp_top = [x[3] for x in top_data]

    od_series = cudf.Series(np.array(od_top) * 86400).astype("datetime64[s]")

    return cudf.DataFrame({
        "l_orderkey": lk_top,
        "revenue": rev_top,
        "o_orderdate": od_series,
        "o_shippriority": sp_top,
    })
