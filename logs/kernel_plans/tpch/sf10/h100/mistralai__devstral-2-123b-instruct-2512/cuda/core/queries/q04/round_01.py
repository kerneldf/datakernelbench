import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <vector>
#include <cstdint>

#define BLOCK_SIZE 1024
#define NUM_PRIORITIES 5

__global__ void q4_kernel(
    const int64_t* __restrict__ o_orderkey,
    const int32_t* __restrict__ o_orderdate_days,
    const int32_t* __restrict__ o_orderpriority_codes,
    const int64_t* __restrict__ l_orderkey,
    const int32_t* __restrict__ l_commitdate_days,
    const int32_t* __restrict__ l_receiptdate_days,
    int32_t date_lo_days,
    int32_t date_hi_days,
    int64_t* __restrict__ out_counts,
    int64_t* __restrict__ out_priority_ids,
    int64_t n_orders,
    int64_t n_lineitems,
    int64_t num_priorities
) {
    __shared__ int64_t s_counts[NUM_PRIORITIES];
    for (int i = threadIdx.x; i < num_priorities; i += blockDim.x) {
        s_counts[i] = 0;
    }
    __syncthreads();

    int64_t* my_counts = s_counts;

    int64_t o_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (o_idx < n_orders) {
        int32_t date = o_orderdate_days[o_idx];
        bool date_ok = (date >= date_lo_days) && (date < date_hi_days);
        if (date_ok) {
            int64_t key = o_orderkey[o_idx];
            int nelem = static_cast<int>(blockIdx.x);
            int32_t* d_temp = reinterpret_cast<int32_t*>(&o_orderkey[nelem]);
            d_temp[0] = o_orderpriority_codes[o_idx];
            for (int offset = 0; offset < n_lineitems; offset += gridDim.x * 2) {
                int64_t l_idx = offset + blockIdx.x * 2;
                if (l_idx < n_lineitems) {
                    if (l_orderkey[l_idx] == key &&
                        l_commitdate_days[l_idx] < l_receiptdate_days[l_idx]) {
                        int prio = d_temp[0];
                        atomicAdd(&my_counts[prio], 1);
                        break;
                    }
                }
                l_idx++;
                if (l_idx < n_lineitems) {
                    if (l_orderkey[l_idx] == key &&
                        l_commitdate_days[l_idx] < l_receiptdate_days[l_idx]) {
                        int prio = d_temp[0];
                        atomicAdd(&my_counts[prio], 1);
                        break;
                    }
                }
            }
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 0; i < num_priorities; i++) {
            atomicAdd(&out_counts[i], s_counts[i]);
        }
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q4_launcher", [](torch::Tensor o_orderkey,
                           torch::Tensor o_orderdate_days,
                           torch::Tensor o_orderpriority_codes,
                           torch::Tensor l_orderkey,
                           torch::Tensor l_commitdate_days,
                           torch::Tensor l_receiptdate_days,
                           int32_t date_lo_days,
                           int32_t date_hi_days,
                           int64_t num_priorities) {
        torch::NoGradGuard no_grad;
        o_orderkey = o_orderkey.contiguous().to(torch::kCUDA);
        o_orderdate_days = o_orderdate_days.contiguous().to(torch::kCUDA);
        o_orderpriority_codes = o_orderpriority_codes.contiguous().to(torch::kCUDA);
        l_orderkey = l_orderkey.contiguous().to(torch::kCUDA);
        l_commitdate_days = l_commitdate_days.contiguous().to(torch::kCUDA);
        l_receiptdate_days = l_receiptdate_days.contiguous().to(torch::kCUDA);

        auto out_counts = torch::zeros({static_cast<int64_t>(num_priorities)}, o_orderkey.options());
        auto out_priority_ids = torch::empty_like(out_counts);

        int64_t n_orders = o_orderkey.numel();
        int64_t n_lineitems = l_orderkey.numel();
        int blocks = static_cast<int>((n_orders + BLOCK_SIZE - 1) / BLOCK_SIZE);
        AT_DISPATCH_INTEGRAL_TYPES(o_orderkey.scalar_type(), "q4_kernel", [&] {
            q4_kernel<<<blocks, BLOCK_SIZE>>>(
                o_orderkey.data_ptr<int64_t>(),
                o_orderdate_days.data_ptr<int32_t>(),
                o_orderpriority_codes.data_ptr<int32_t>(),
                l_orderkey.data_ptr<int64_t>(),
                l_commitdate_days.data_ptr<int32_t>(),
                l_receiptdate_days.data_ptr<int32_t>(),
                date_lo_days, date_hi_days,
                out_counts.data_ptr<int64_t>(),
                out_priority_ids.data_ptr<int64_t>(),
                n_orders, n_lineitems, num_priorities
            );
        });

        auto mask = out_counts > 0;
        return std::make_tuple(mask.nonzero().squeeze(1), out_counts.masked_select(mask));
    }, "Q4 CUDA launcher", py::arg("o_orderkey"), py::arg("o_orderdate_days"),
    py::arg("o_orderpriority_codes"), py::arg("l_orderkey"), py::arg("l_commitdate_days"),
    py::arg("l_receiptdate_days"), py::arg("date_lo_days"), py::arg("date_hi_days"),
    py::arg("num_priorities"));
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q4_cuda_")
    cu_path = os.path.join(tmpdir, "_q4_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q4_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()

def _query_core(
    o_orderkey: torch.Tensor,
    o_orderdate_days: torch.Tensor,
    o_orderpriority_codes: torch.Tensor,
    l_orderkey: torch.Tensor,
    l_commitdate_days: torch.Tensor,
    l_receiptdate_days: torch.Tensor,
    date_lo_days: int,
    date_hi_days: int,
    num_priorities: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    res = _EXT.q4_launcher(
        o_orderkey, o_orderdate_days, o_orderpriority_codes,
        l_orderkey, l_commitdate_days, l_receiptdate_days,
        int(date_lo_days), int(date_hi_days), int(num_priorities),
    )
    return res

def run_query(
    tables: dict[str, cudf.DataFrame],
    date_lo: str = "1993-07-01",
    date_hi: str = "1993-10-01",
) -> cudf.DataFrame:
    """
    SQL: SELECT o_orderpriority, count(*) AS order_count FROM orders WHERE o_orderdate >= CAST('1993-07-01' AS date) AND o_orderdate < CAST('1993-10-01' AS date) AND EXISTS (SELECT * FROM lineitem WHERE l_orderkey = o_orderkey AND l_commitdate < l_receiptdate) GROUP BY o_orderpriority ORDER BY o_orderpriority;
    Description: TPC-H Q4 - Counts orders per priority within a date range where at least one lineitem shipped late (commit before receipt).
    Params:
        date_lo (str): inclusive lower bound for o_orderdate.
        date_hi (str): exclusive upper bound for o_orderdate.
    """
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    date_lo_days = int(pd.to_datetime(date_lo).timestamp() // 86400)
    date_hi_days = int(pd.to_datetime(date_hi).timestamp() // 86400)

    priority_cat = df_orders["o_orderpriority"].astype("category")
    priority_codes = priority_cat.cat.codes
    priority_categories = priority_cat.cat.categories.to_pandas().tolist()
    num_priorities = len(priority_categories)

    o_orderkey_t = torch.as_tensor(df_orders["o_orderkey"].to_cupy(), dtype=torch.int64)
    o_orderdate_days_t = torch.as_tensor(
        ((df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    o_priority_codes_t = torch.as_tensor(priority_codes.to_cupy(), dtype=torch.int32)

    l_orderkey_t = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64)
    l_commitdate_days_t = torch.as_tensor(
        ((df_lineitem["l_commitdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    l_receiptdate_days_t = torch.as_tensor(
        ((df_lineitem["l_receiptdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )

    priority_ids_t, counts_t = _query_core(
        o_orderkey_t,
        o_orderdate_days_t,
        o_priority_codes_t,
        l_orderkey_t,
        l_commitdate_days_t,
        l_receiptdate_days_t,
        date_lo_days,
        date_hi_days,
        num_priorities,
    )

    priority_ids_host = priority_ids_t.cpu().tolist()
    priority_strs = [priority_categories[i] for i in priority_ids_host]

    result = cudf.DataFrame({
        "o_orderpriority": cudf.Series(priority_strs, dtype="object"),
        "order_count": counts_t,
    })
    result = result.sort_values("o_orderpriority").reset_index(drop=True)
    return result
