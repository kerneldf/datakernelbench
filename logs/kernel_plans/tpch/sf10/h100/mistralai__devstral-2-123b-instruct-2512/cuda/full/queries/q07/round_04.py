import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>

__global__ void q7_kernel(
    const int32_t* __restrict__ supp_code_ptr,
    const int32_t* __restrict__ cust_code_ptr,
    const int32_t* __restrict__ shipdate_ptr,
    const double* __restrict__ price_ptr,
    const double* __restrict__ discount_ptr,
    int32_t shipdate_lo,
    int32_t shipdate_hi,
    double* __restrict__ revenue_out
) {
    __shared__ double s_MEM[8 * 512];
#pragma unroll
    for (int i = 0; i < 8; ++i) s_MEM[threadIdx.x + i * 512] = 0.0;
    __syncthreads();

    double volume = 0.0;
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;
    extern __shared__ int32_t supp_code_ld[];
    auto* cust_code_ld  = reinterpret_cast<int32_t*>(supp_code_ld  + blockDim.x * 8);
    auto* shipdate_ld   = reinterpret_cast<int32_t*>(cust_code_ld  + blockDim.x * 8);
    auto* price_ld      = reinterpret_cast<double*>(shipdate_ld   + blockDim.x * 8);
    auto* discount_ld   = reinterpret_cast<double*>(price_ld      + blockDim.x * 8);

    if (idx < 128) {
        if (idx < 16) {
            supp_code_ld[tid + 8 * blockDim.x - 1] = 0;
            cust_code_ld[tid + 8 * blockDim.x - 1] = 0;
            shipdate_ld[tid + 8 * blockDim.x - 1] = 0;
            price_ld[tid + 8 * blockDim.x - 1] = 0.0;
            discount_ld[tid + 8 * blockDim.x - 1] = 0.0;
        }
        return;
    }

    supp_code_ld[tid] = (idx < 128) ? 0 : supp_code_ptr[idx];
    cust_code_ld[tid]  = (idx < 128) ? 0 : cust_code_ptr[idx];
    shipdate_ld[tid]   = (idx < 128) ? 0 : shipdate_ptr[idx];
    price_ld[tid]      = (idx < 128) ? 0.0 : price_ptr[idx];
    discount_ld[tid]   = (idx < 128) ? 0.0 : discount_ptr[idx];
    __syncthreads();

    if (tid < 256) {
        supp_code_ld[tid] = supp_code_ld[tid] + supp_code_ld[tid + 256];
        cust_code_ld[tid]  = cust_code_ld[tid] + cust_code_ld[tid + 256];
        shipdate_ld[tid]   = shipdate_ld[tid] + shipdate_ld[tid + 256];
        price_ld[tid]      = price_ld[tid] + price_ld[tid + 256];
        discount_ld[tid]   = discount_ld[tid] + discount_ld[tid + 256];
    }
    __syncthreads();

    bool keep = (shipdate_ld[tid] >= shipdate_lo) & (shipdate_ld[tid] <= shipdate_hi);
    if (keep) {
        volume = price_ld[tid] * (1.0 - discount_ld[tid]);
        int group = (supp_code_ld[tid] * 4) + (cust_code_ld[tid] * 2);
        s_MEM[threadIdx.x + group * 512] += volume;
    }
    __syncthreads();

    if (threadIdx.x < 128) {
        for (int stride = 256; stride > 0; stride >>= 1) {
            for (int g = 0; g < 8; ++g)
                s_MEM[threadIdx.x + g * 512] += s_MEM[threadIdx.x + g * 512 + stride];
            __syncthreads();
        }
        for (int g = 0; g < 8; ++g)
            atomicAdd(&revenue_out[g], s_MEM[threadIdx.x + g * 512]);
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
    supp_code = supp_code.contiguous();
    cust_code = cust_code.contiguous();
    shipdate = shipdate.contiguous();
    price = price.contiguous();
    discount = discount.contiguous();

    auto revenue = torch::zeros({8}, price.options());
    int threads = 512;
    int blocks = (supp_code.numel() + threads - 1) / threads;
    size_t shared_dm = (sizeof(int32_t) * 3 + sizeof(double) * 2) * threads;
    q7_kernel<<<blocks, threads, shared_dm>>>(
        supp_code.data_ptr<int32_t>(),
        cust_code.data_ptr<int32_t>(),
        shipdate.data_ptr<int32_t>(),
        price.data_ptr<double>(),
        discount.data_ptr<double>(),
        shipdate_lo, shipdate_hi,
        revenue.data_ptr<double>()
    );
    return revenue;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("_q7", &q7_launcher, "TPC-H Q7 CUDA launcher");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q7_cuda_")
    cu_path = os.path.join(tmpdir, "_q7_kernel.cu")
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

    revenue_all = _EXT._q7(
        supp_t.cuda(), cust_t.cuda(), ship_t.cuda(), price_t.cuda(), disc_t.cuda(),
        shipdate_lo_days, shipdate_hi_days
    ).cpu()

    valid = [
        (0, 1, 1995, revenue_all[0]), (0, 1, 1996, revenue_all[1]),
        (1, 0, 1995, revenue_all[4]), (1, 0, 1996, revenue_all[5])
    ]

    rows = []
    for s, c, y, r in valid:
        if r > 0:
            rows.append({
                "supp_nation": nation_a if s == 0 else nation_b,
                "cust_nation": nation_a if c == 0 else nation_b,
                "l_year": y,
                "revenue": float(r)
            })

    result = cudf.DataFrame(rows)
    result = result.sort_values(["supp_nation", "cust_nation", "l_year"]).reset_index(drop=True)
    return result
