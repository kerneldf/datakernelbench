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

struct GroupKey {
    int64_t l_orderkey;
    int32_t o_orderdate;
    int32_t o_shippriority;
};

struct GroupValue {
    double revenue;
};

__global__ void q3_kernel(
    const int64_t* __restrict__ l_orderkey_ptr,
    const double* __restrict__ l_extendedprice_ptr,
    const double* __restrict__ l_discount_ptr,
    const int32_t* __restrict__ l_shipdate_days_ptr,
    const int32_t* __restrict__ o_orderdate_days_ptr,
    const int32_t* __restrict__ o_shippriority_ptr,
    int32_t shipdate_lo_days,
    int32_t orderdate_hi_days,
    double* __restrict__ group_keys_ptr,
    double* __restrict__ group_rev_ptr,
    double* __restrict__ tmp_keys_ptr,
    double* __restrict__ tmp_rev_ptr,
    int64_t n_elements,
    int64_t max_groups
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elements) return;

    int32_t shipdate = l_shipdate_days_ptr[idx];
    int32_t orderdate = o_orderdate_days_ptr[idx];
    bool keep = (shipdate > shipdate_lo_days) && (orderdate < orderdate_hi_days);
    if (!keep) return;

    double revenue = l_extendedprice_ptr[idx] * (1.0 - l_discount_ptr[idx]);
    int64_t lk = l_orderkey_ptr[idx];
    int32_t od = orderdate;
    int32_t sp = o_shippriority_ptr[idx];

    double k1 = static_cast<double>(lk);
    double k2 = static_cast<double>(od);
    double k3 = static_cast<double>(sp);

    for (int64_t g = 0; g < max_groups; ++g) {
        double tk1 = group_keys_ptr[g * 3 + 0];
        double tk2 = group_keys_ptr[g * 3 + 1];
        double tk3 = group_keys_ptr[g * 3 + 2];
        if (tk1 == 0 && tk2 == 0 && tk3 == 0) {
            long long cas_val1 = atomicCAS((unsigned long long*)(group_keys_ptr + g * 3), (unsigned long long)0, (unsigned long long)( (__double_as_longlong(k1) & 0xFFFFFFFFFFFFFFF0) | (unsigned char)(0) ));
            if (cas_val1 == 0xA00000000LL) {
                group_keys_ptr[g * 3 + 1] = k2;
                group_keys_ptr[g * 3 + 2] = k3;
                atomicAdd(group_rev_ptr + g, revenue);
                return;
            }
        }
        if (tk1 == k1 && tk2 == k2 && tk3 == k3) {
            atomicAdd(group_rev_ptr + g, revenue);
            return;
        }
    }
    for (int64_t t = 0; t < max_groups; ++t) {
        double tk1 = tmp_keys_ptr[t * 3 + 0];
        double tk2 = tmp_keys_ptr[t * 3 + 1];
        double tk3 = tmp_keys_ptr[t * 3 + 2];
        if (tk1 == k1 && tk2 == k2 && tk3 == k3) {
            atomicAdd(tmp_rev_ptr + t, revenue);
            return;
        }
        if (tk1 == 0 && tk2 == 0 && tk3 == 0) {
            long long cas_val2 = atomicCAS((unsigned long long*)(tmp_keys_ptr + t * 3), (unsigned long long)0, (unsigned long long)( (__double_as_longlong(k1) & 0xFFFFFFFFFFFFFFF0) | (unsigned char)(0) ));
            if (cas_val2 == 0xA00000000LL) {
                tmp_keys_ptr[t * 3 + 1] = k2;
                tmp_keys_ptr[t * 3 + 2] = k3;
                atomicAdd(tmp_rev_ptr + t, revenue);
                return;
            }
        }
    }
}

std::vector<std::pair<GroupKey, GroupValue>> q3_launcher(
    torch::Tensor l_orderkey,
    torch::Tensor l_extendedprice,
    torch::Tensor l_discount,
    torch::Tensor l_shipdate_days,
    torch::Tensor o_orderdate_days,
    torch::Tensor o_shippriority,
    int32_t shipdate_lo_days,
    int32_t orderdate_hi_days
) {
    int64_t n_elements = l_orderkey.numel();
    int64_t n_blocks = (n_elements + BLOCK_SIZE - 1) / BLOCK_SIZE;

    int64_t n_groups_all = 32768;
    auto group_keys = torch::zeros({n_groups_all * 3}, torch::kFloat64).cuda();
    auto group_rev = torch::zeros({n_groups_all}, torch::kFloat64).cuda().contiguous();
    auto tmp_keys = torch::zeros({n_groups_all * 3}, torch::kFloat64).cuda();
    auto tmp_rev = torch::zeros({n_groups_all}, torch::kFloat64).cuda().contiguous();

    q3_kernel<<<n_blocks, BLOCK_SIZE>>>(
        l_orderkey.data_ptr<int64_t>(),
        l_extendedprice.data_ptr<double>(),
        l_discount.data_ptr<double>(),
        l_shipdate_days.data_ptr<int32_t>(),
        o_orderdate_days.data_ptr<int32_t>(),
        o_shippriority.data_ptr<int32_t>(),
        shipdate_lo_days,
        orderdate_hi_days,
        group_keys.data_ptr<double>(),
        group_rev.data_ptr<double>(),
        tmp_keys.data_ptr<double>(),
        tmp_rev.data_ptr<double>(),
        n_elements,
        n_groups_all
    );

    auto all_keys = torch::cat({group_keys, tmp_keys}, 0).view({-1, 3});
    auto included = torch::unique(all_keys, true, true, true);
    int64_t ngroups = included.values.size(0);
    if (ngroups == 0) return {};

    auto keys = included.values.to(torch::kCPU);
    auto indices = included.indices;
    std::vector<GroupKey> gk_vec;
    for (int64_t i = 0; i < ngroups; ++i) {
        gk_vec.push_back({(int64_t)(keys[i][0].item<double>()), (int32_t)(keys[i][1].item<double>()), (int32_t)(keys[i][2].item<double>())});
    }

    auto all_rev = torch::cat({group_rev, tmp_rev}, 0);
    auto rev_map = torch::unique(included.values.view({-1}), true, true, true);
    auto rev_indices = rev_map.indices;
    auto rev_vals = torch::zeros({ngroups}, torch::kFloat64);
    rev_vals.scatter_reduce_(0, rev_indices, all_rev.index_select(0, rev_vals), torch::kSum);

    auto rev_cpp = rev_vals.to(torch::kCPU).data_ptr<double>();
    std::vector<GroupValue> gv_vec(rev_cpp, rev_cpp + ngroups);

    std::vector<size_t> ot(ngroups);
    std::iota(ot.begin(), ot.end(), 0);
    std::stable_sort(ot.begin(), ot.end(), [&](size_t i, size_t j) {
        if (gk_vec[i].o_orderdate != gk_vec[j].o_orderdate)
            return gk_vec[i].o_orderdate < gk_vec[j].o_orderdate;
        return gv_vec[i].revenue > gv_vec[j].revenue;
    });
    std::stable_sort(ot.begin(), ot.end(), [&](size_t i, size_t j) {
        return gv_vec[i].revenue > gv_vec[j].revenue;
    });

    int64_t top_n = std::min<int64_t>(10, ngroups);
    std::vector<std::pair<GroupKey, GroupValue>> result;
    for (int64_t i = 0; i < top_n; ++i) {
        result.emplace_back(gk_vec[ot[i]], gv_vec[ot[i]]);
    }

    return result;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q3_launcher", &q3_launcher, "TPC-H Q3 Shipping Priority (CUDA)");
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
        extra_cuda_cflags=["-O3", "-std=c++14", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=True,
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
                 CUDA kernel fuses filter, project, and atomic group aggregation.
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

    l_orderkey_t = torch.as_tensor(col["l_orderkey"].to_cupy(), dtype=torch.int64).contiguous()
    l_extendedprice_t = torch.as_tensor(col["l_extendedprice"].to_cupy(), dtype=torch.float64).contiguous()
    l_discount_t = torch.as_tensor(col["l_discount"].to_cupy(), dtype=torch.float64).contiguous()
    l_shipdate_days_t = torch.as_tensor(l_shipdate_days, dtype=torch.int32).contiguous()
    o_orderdate_days_t = torch.as_tensor(orderdate_days, dtype=torch.int32).contiguous()
    o_shippriority_t = torch.as_tensor(col["o_shippriority"].to_cupy(), dtype=torch.int32).contiguous()

    results = _EXT.q3_launcher(
        l_orderkey_t,
        l_extendedprice_t,
        l_discount_t,
        l_shipdate_days_t,
        o_orderdate_days_t,
        o_shippriority_t,
        shipdate_lo_days,
        orderdate_hi_days
    )

    lk = [r[0].l_orderkey for r in results]
    rev = [r[1].revenue for r in results]
    od_days = [r[0].o_orderdate for r in results]
    sp = [r[0].o_shippriority for r in results]

    od_series = cudf.Series([d * 86400 for d in od_days]).astype("datetime64[s]")

    return cudf.DataFrame({
        "l_orderkey": lk,
        "revenue": rev,
        "o_orderdate": od_series,
        "o_shippriority": sp,
    })
