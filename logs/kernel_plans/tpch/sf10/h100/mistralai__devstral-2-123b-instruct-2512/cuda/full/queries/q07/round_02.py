import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

__global__ void q7_kernel(
    const int32_t* __restrict__ supp_code_ptr,
    const int32_t* __restrict__ cust_code_ptr,
    const int32_t* __restrict__ shipdate_ptr,
    const double* __restrict__ price_ptr,
    const double* __restrict__ discount_ptr,
    int32_t shipdate_lo,
    int32_t shipdate_hi,
    volatile double* __restrict__ revenue_out,
    int64_t n_rows
) {
    __shared__ double s_MEM[8];
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    double volume = 0.0;

    if (idx < n_rows) {
        int32_t shipdate = shipdate_ptr[idx];
        bool keep = (shipdate >= shipdate_lo) && (shipdate <= shipdate_hi);
        if (keep) {
            double price = price_ptr[idx];
            double disc = discount_ptr[idx];
            volume = price * (1.0 - disc);
            int supp_code = supp_code_ptr[idx];
            int cust_code = cust_code_ptr[idx];
            int year = (shipdate / 365.2425) - 1995;
            int group = supp_code * 4 + cust_code * 2 + year;
            s_MEM[group] += volume;
        }
    }
    __syncthreads();
    if (threadIdx.x < 16)
        for (int s = 8; s >= 1; s >>= 1)
            s_MEM[0] += s_MEM[2*s];
    __syncthreads();
    if (threadIdx.x == 0) {
        atomicAdd(&revenue_out[0], s_MEM[0]);
        atomicAdd(&revenue_out[1], s_MEM[1]);
        atomicAdd(&revenue_out[2], s_MEM[2]);
        atomicAdd(&revenue_out[3], s_MEM[3]);
        atomicAdd(&revenue_out[4], s_MEM[4]);
        atomicAdd(&revenue_out[5], s_MEM[5]);
        atomicAdd(&revenue_out[6], s_MEM[6]);
        atomicAdd(&revenue_out[7], s_MEM[7]);
    }
}

torch::Tensor q7_launcher(
    torch::Tensor supp_code,
    torch::Tensor cust_code,
    torch::Tensor shipdate,
    torch::Tensor price,
    torch::Tensor discount,
    int32_t shipdate_lo,
    int32_t shipdate_hi
) {
    TORCH_CHECK(supp_code.is_cuda() && cust_code.is_cuda() && shipdate.is_cuda() && price.is_cuda() && discount.is_cuda());
    TORCH_CHECK(supp_code.dim() == 1 && cust_code.dim() == 1 && shipdate.dim() == 1 && price.dim() == 1 && discount.dim() == 1);
    TORCH_CHECK(supp_code.numel() == cust_code.numel() && cust_code.numel() == shipdate.numel() && shipdate.numel() == price.numel() && price.numel() == discount.numel());
    TORCH_CHECK(supp_code.scalar_type() == torch::kInt && cust_code.scalar_type() == torch::kInt && shipdate.scalar_type() == torch::kInt);
    TORCH_CHECK(price.scalar_type() == torch::kDouble && discount.scalar_type() == torch::kDouble);

    supp_code = supp_code.contiguous();
    cust_code = cust_code.contiguous();
    shipdate = shipdate.contiguous();
    price = price.contiguous();
    discount = discount.contiguous();

    auto revenue = torch::zeros({8}, price.options());
    int64_t n_rows = supp_code.numel();
    dim3 grid((n_rows + 512 - 1) / 512, 1, 1);
    q7_kernel<<<grid, 512>>>(
        supp_code.data_ptr<int32_t>(),
        cust_code.data_ptr<int32_t>(),
        shipdate.data_ptr<int32_t>(),
        price.data_ptr<double>(),
        discount.data_ptr<double>(),
        shipdate_lo, shipdate_hi,
        revenue.data_ptr<double>(),
        n_rows
    );
    return revenue;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q7_launcher", &q7_launcher, "TPC-H Q7 revenue groups (CUDA)");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q7_cuda_")
    cu_path = os.path.join(tmpdir, "_q7_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q7_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()

def run_query(
    tables: dict[str, cudf.DataFrame],
    nation_a: str = "FRANCE",
    nation_b: str = "GERMANY",
    shipdate_lo: str = "1995-01-01",
    shipdate_hi: str = "1996-12-31",
) -> cudf.DataFrame:
    """
    SQL: SELECT supp_nation, cust_nation, l_year, sum(volume) AS revenue FROM (
         SELECT n1.n_name AS supp_nation, n2.n_name AS cust_nation,
                extract(year FROM l_shipdate) AS l_year,
                l_extendedprice * (1 - l_discount) AS volume
         FROM supplier, lineitem, orders, customer, nation n1, nation n2
         WHERE s_suppkey = l_suppkey AND o_orderkey = l_orderkey
               AND c_custkey = o_custkey AND s_nationkey = n1.n_nationkey
               AND c_nationkey = n2.n_nationkey
               AND ((n1.n_name='FRANCE' AND n2.n_name='GERMANY')
                 OR (n1.n_name='GERMANY' AND n2.n_name='FRANCE'))
               AND l_shipdate BETWEEN DATE '1995-01-01' AND DATE '1996-12-31'
         ) GROUP BY supp_nation, cust_nation, l_year
         ORDER BY supp_nation, cust_nation, l_year;
    Description: TPC-H Q7 - Shipping revenue between two nation pairs by year - fused CUDA kernel.
    Params:
      nation_a (str): first nation name.
      nation_b (str): second nation name.
      shipdate_lo (str): inclusive lower bound for l_shipdate.
      shipdate_hi (str): inclusive upper bound for l_shipdate.
    """
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_customer = tables["customer"]
    df_nation = tables["nation"]

    nations2 = df_nation[df_nation["n_name"].isin([nation_a, nation_b])][["n_nationkey", "n_name"]]

    sup = df_supplier[["s_suppkey", "s_nationkey"]].merge(
        nations2.rename(columns={"n_nationkey": "s_nationkey", "n_name": "supp_nation"}),
        on="s_nationkey",
    )

    cust = df_customer[["c_custkey", "c_nationkey"]].merge(
        nations2.rename(columns={"n_nationkey": "c_nationkey", "n_name": "cust_nation"}),
        on="c_nationkey",
    )

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    li = df_lineitem[["l_orderkey", "l_suppkey", "l_shipdate", "l_extendedprice", "l_discount"]]
    li = li.merge(sup[["s_suppkey", "supp_nation"]], left_on="l_suppkey", right_on="s_suppkey")

    oc = df_orders[["o_orderkey", "o_custkey"]].merge(
        cust[["c_custkey", "cust_nation"]], left_on="o_custkey", right_on="c_custkey"
    )

    joined = li.merge(oc[["o_orderkey", "cust_nation"]], left_on="l_orderkey", right_on="o_orderkey")

    pair_mask = (
        ((joined["supp_nation"] == nation_a) & (joined["cust_nation"] == nation_b))
        | ((joined["supp_nation"] == nation_b) & (joined["cust_nation"] == nation_a))
    )
    joined = joined[pair_mask]

    supp_code = (joined["supp_nation"] == nation_b).astype("int32")
    cust_code = (joined["cust_nation"] == nation_b).astype("int32")
    l_shipdate_days = ((joined["l_shipdate"].astype("int64") // 86400).astype("int32"))

    supp_t = torch.as_tensor(supp_code.to_cupy(), dtype=torch.int32)
    cust_t = torch.as_tensor(cust_code.to_cupy(), dtype=torch.int32)
    ship_t = torch.as_tensor(l_shipdate_days.to_cupy(), dtype=torch.int32)
    price_t = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64)
    disc_t = torch.as_tensor(joined["l_discount"].to_cupy(), dtype=torch.float64)

    revenue = _EXT.q7_launcher(
        supp_t.cuda(), cust_t.cuda(), ship_t.cuda(), price_t.cuda(), disc_t.cuda(),
        shipdate_lo_days, shipdate_hi_days
    ).cpu()

    valid = [
        (0,1,1995, revenue[0]),
        (0,1,1996, revenue[1]),
        (1,0,1995, revenue[4]),
        (1,0,1996, revenue[5])
    ]

    rows = []
    for s, c, y, r in valid:
        if r > 0:
            rows.append({"supp_nation": nation_a if s==0 else nation_b,
                         "cust_nation": nation_a if c==0 else nation_b,
                         "l_year": y, "revenue": float(r)})

    result = cudf.DataFrame(rows)
    result = result.sort_values(["supp_nation", "cust_nation", "l_year"]).reset_index(drop=True)
    return result
