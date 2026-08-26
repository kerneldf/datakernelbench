import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

#define BLOCK_SIZE 1024

__global__ void q7_kernel(
    const int32_t* __restrict__ supp_code_ptr,
    const int32_t* __restrict__ cust_code_ptr,
    const int32_t* __restrict__ shipdate_ptr,
    const double* __restrict__ price_ptr,
    const double* __restrict__ discount_ptr,
    int32_t shipdate_lo,
    int32_t shipdate_hi,
    double* __restrict__ revenue_out,
    int64_t n_rows
) {
    __shared__ double block_rev[BLOCK_SIZE * 8];
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tidx = threadIdx.x;

    double warev = 0.0;
    for (int i = 0; i < 8; ++i) block_rev[tidx * 8 + i] = 0.0;

    if (idx < n_rows) {
        int32_t shipdate = shipdate_ptr[idx];
        bool keep = (shipdate >= shipdate_lo) && (shipdate <= shipdate_hi);
        if (keep) {
            double price = price_ptr[idx];
            double disc = discount_ptr[idx];
            double volume = price * (1.0 - disc);
            int32_t supp_code = supp_code_ptr[idx];
            int32_t cust_code = cust_code_ptr[idx];
            int32_t g = supp_code * 4 + cust_code * 2 +
                        (static_cast<int32_t>(shipdate / 365.2425) - 1995);
            block_rev[tidx * 8 + g] = volume;
        }
    }
    __syncthreads();
    for (int s = 512; s > 0; s >>= 1) {
        if (tidx < s)
            for (int i = 0; i < 8; ++i)
                block_rev[tidx * 8 + i] += block_rev[(tidx + s) * 8 + i];
        __syncthreads();
    }
    if (tidx == 0) {
        for (int i = 0; i < 8; ++i)
            atomicAdd(&revenue_out[i], block_rev[i]);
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
    at::TensorArg supp_arg(supp_code, "supp_code", 1);
    at::TensorArg cust_arg(cust_code, "cust_code", 1);
    at::TensorArg ship_arg(shipdate, "shipdate", 1);
    at::TensorArg price_arg(price, "price", 1);
    at::TensorArg disc_arg(discount, "discount", 1);

    at::CheckedFrom c = "q7_launcher";
    at::checkAllSameShape(c, {supp_arg, cust_arg, ship_arg, price_arg, disc_arg});
    at::checkScalarTypes(c, {supp_arg, cust_arg, ship_arg}, {at::kInt}, /* impl c ctrl */);
    at::checkScalarTypes(c, {price_arg, disc_arg}, {at::kDouble}, /* impl c ctrl */);

    supp_code = supp_code.contiguous();
    cust_code = cust_code.contiguous();
    shipdate = shipdate.contiguous();
    price = price.contiguous();
    discount = discount.contiguous();

    int64_t n_rows = supp_code.numel();
    auto revenue = torch::zeros({8}, price.options());
    int blocks = (n_rows + BLOCK_SIZE - 1) / BLOCK_SIZE;

    c10::cuda::OptionalCUDAGuard device_guard;
    device_guard.reset_device_index(price.get_device());

    c10::cuda::OptionalStreamGuard stream_guard;
    stream_guard.reset_index(c10::cuda::current_stream(price.get_device()));

    q7_kernel<<<blocks, BLOCK_SIZE, 0, c10::cuda::getCurrentCUDAStream()>>>(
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
        extra_cuda_cflags=["-O3", "-arch=sm_90", "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__", "-U__CUDA_NO_BFLOAT16_CONVERSIONS__", "--expt-relaxed-constexpr"],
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

    supp_t = torch.as_tensor(supp_code.to_cupy(), dtype=torch.int32, device="cuda")
    cust_t = torch.as_tensor(cust_code.to_cupy(), dtype=torch.int32, device="cuda")
    ship_t = torch.as_tensor(l_shipdate_days.to_cupy(), dtype=torch.int32, device="cuda")
    price_t = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64, device="cuda")
    disc_t = torch.as_tensor(joined["l_discount"].to_cupy(), dtype=torch.float64, device="cuda")

    revenue = _EXT.q7_launcher(
        supp_t, cust_t, ship_t, price_t, disc_t,
        shipdate_lo_days, shipdate_hi_days
    )

    valid_mask = (torch.tensor([[0,1],[1,0]], device="cuda")[:, torch.tensor([0,1], device="cuda")] * 2 + torch.arange(2, device="cuda").unsqueeze(0)).ravel().unsqueeze(0).repeat(revenue.numel() // 8, 1).T.ravel()[:8]
    valid = ((revenue > 0) & ((valid_mask % 4 // 2) ^ (valid_mask % 2)).view(8).bool()).nonzero().squeeze()
    valid = valid if valid.dim() > 0 else torch.tensor([], dtype=torch.int64, device="cuda")

    if valid.numel() == 0:
        supp_out = torch.tensor([], dtype=torch.int32, device=revenue.device)
        cust_out = torch.tensor([], dtype=torch.int32, device=revenue.device)
        year_out = torch.tensor([], dtype=torch.int32, device=revenue.device)
        rev_out = torch.tensor([], dtype=torch.float64, device=revenue.device)
    else:
        supp_out = (valid // 4) % 2
        cust_out = (valid // 2) % 2
        year_out = (valid % 2) + 1995
        rev_out = revenue[valid]

    supp_names = [nation_a if int(v) == 0 else nation_b for v in supp_out.cpu()]
    cust_names = [nation_a if int(v) == 0 else nation_b for v in cust_out.cpu()]

    result = cudf.DataFrame({
        "supp_nation": cudf.Series(supp_names),
        "cust_nation": cudf.Series(cust_names),
        "l_year": year_out.cpu(),
        "revenue": rev_out.cpu(),
    })

    result = result.sort_values(["supp_nation", "cust_nation", "l_year"]).reset_index(drop=True)
    return result
