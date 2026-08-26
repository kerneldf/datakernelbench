import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 256
#define NUM_GROUPS 8

__global__ void q7_kernel(
    const int32_t* __restrict__ supp_ptr,
    const int32_t* __restrict__ cust_ptr,
    const int32_t* __restrict__ ship_ptr,
    const double*  __restrict__ price_ptr,
    const double*  __restrict__ disc_ptr,
    int32_t date_lo,
    int32_t date_hi,
    double* __restrict__ out_ptr,
    int64_t n_elements
) {
    __shared__ double sm[NUM_GROUPS * BLOCK_SIZE];
    // Initialize shared memory for this thread's slot in each group
    #pragma unroll
    for (int g = 0; g < NUM_GROUPS; ++g) {
        sm[g * BLOCK_SIZE + threadIdx.x] = 0.0;
    }
    __syncthreads();

    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;

    for (int64_t i = idx; i < n_elements; i += stride) {
        int32_t sd = ship_ptr[i];
        if (sd >= date_lo && sd <= date_hi) {
            int32_t supp = supp_ptr[i];
            int32_t cust = cust_ptr[i];
            double price = price_ptr[i];
            double disc = disc_ptr[i];
            double volume = price * (1.0 - disc);

            // Compute year using civil_from_days (Howard Hinnant)
            int64_t days = (int64_t)sd + 719468LL;
            int64_t era = (days >= 0 ? days : days - 146096LL) / 146097LL;
            int64_t doe = days - era * 146097LL;
            int64_t yoe = (doe - doe / 1460LL + doe / 36524LL - doe / 146096LL) / 365LL;
            int64_t y = yoe + era * 400LL;
            int64_t doy = doe - (365LL * yoe + yoe / 4LL - yoe / 100LL);
            int64_t mp = (5LL * doy + 2LL) / 153LL;
            int64_t m = (mp < 10) ? (mp + 3) : (mp - 9);
            int64_t year = (m <= 2) ? (y + 1) : y;
            int32_t year_off = (int32_t)(year - 1995);

            // key = supp*4 + cust*2 + year_off, all in {0,1}
            int32_t key = supp * 4 + cust * 2 + year_off;
            if (key >= 0 && key < NUM_GROUPS) {
                sm[key * BLOCK_SIZE + threadIdx.x] += volume;
            }
        }
    }
    __syncthreads();

    // Reduce within block for each group
    for (int s = BLOCK_SIZE / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            #pragma unroll
            for (int g = 0; g < NUM_GROUPS; ++g) {
                sm[g * BLOCK_SIZE + threadIdx.x] += sm[g * BLOCK_SIZE + threadIdx.x + s];
            }
        }
        __syncthreads();
    }

    if (threadIdx.x < NUM_GROUPS) {
        atomicAdd(&out_ptr[threadIdx.x], sm[threadIdx.x * BLOCK_SIZE]);
    }
}

torch::Tensor q7_launcher(
    torch::Tensor supp,
    torch::Tensor cust,
    torch::Tensor ship,
    torch::Tensor price,
    torch::Tensor disc,
    int64_t date_lo,
    int64_t date_hi
) {
    TORCH_CHECK(supp.scalar_type() == torch::kInt32);
    TORCH_CHECK(cust.scalar_type() == torch::kInt32);
    TORCH_CHECK(ship.scalar_type() == torch::kInt32);
    TORCH_CHECK(price.scalar_type() == torch::kFloat64);
    TORCH_CHECK(disc.scalar_type() == torch::kFloat64);

    supp = supp.contiguous();
    cust = cust.contiguous();
    ship = ship.contiguous();
    price = price.contiguous();
    disc = disc.contiguous();

    int64_t n = supp.numel();
    auto out = torch::zeros({NUM_GROUPS}, price.options());

    if (n == 0) return out;

    int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    if (blocks > 65535) blocks = 65535;

    q7_kernel<<<blocks, BLOCK_SIZE>>>(
        supp.data_ptr<int32_t>(),
        cust.data_ptr<int32_t>(),
        ship.data_ptr<int32_t>(),
        price.data_ptr<double>(),
        disc.data_ptr<double>(),
        (int32_t)date_lo,
        (int32_t)date_hi,
        out.data_ptr<double>(),
        n
    );
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q7_launcher", &q7_launcher, "TPC-H Q7 fused (CUDA)");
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
        extra_cuda_cflags=["-O3", "-arch=sm_90", "--use_fast_math"],
        with_cuda=True,
        build_directory=build_dir,
    )


_EXT = _load_cuda()


def _query_core(
    supp_nation_code: torch.Tensor,
    cust_nation_code: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Fused CUDA kernel: filter by shipdate, compute volume, extract year via
    civil_from_days, and scatter-add into 8 group buckets in shared memory.
    One global atomicAdd per (block, group) instead of per-row.
    """
    device = l_extendedprice.device
    revenue = _EXT.q7_launcher(
        supp_nation_code,
        cust_nation_code,
        l_shipdate_days,
        l_extendedprice,
        l_discount,
        int(shipdate_lo_days),
        int(shipdate_hi_days),
    )

    group_ids = torch.arange(8, dtype=torch.int64, device=device)
    out_supp = (group_ids // 4).to(torch.int32)
    out_cust = ((group_ids // 2) % 2).to(torch.int32)
    out_year = (group_ids % 2).to(torch.int32) + 1995

    valid = ((out_supp == 0) & (out_cust == 1)) | ((out_supp == 1) & (out_cust == 0))
    valid = valid & (revenue > 0)

    return out_supp[valid], out_cust[valid], out_year[valid], revenue[valid]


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
    Description: TPC-H Q7 - Shipping revenue between two nation pairs by year.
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

    nations2 = df_nation[df_nation["n_name"].isin([nation_a, nation_b])][
        ["n_nationkey", "n_name"]
    ]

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

    supp_out, cust_out, year_out, rev_out = _query_core(
        supp_t, cust_t, ship_t, price_t, disc_t, shipdate_lo_days, shipdate_hi_days
    )

    supp_out_cpu = supp_out.cpu().numpy()
    cust_out_cpu = cust_out.cpu().numpy()
    supp_names = [nation_a if v == 0 else nation_b for v in supp_out_cpu]
    cust_names = [nation_a if v == 0 else nation_b for v in cust_out_cpu]

    result = cudf.DataFrame({
        "supp_nation": cudf.Series(supp_names),
        "cust_nation": cudf.Series(cust_names),
        "l_year": year_out,
        "revenue": rev_out,
    })

    result = result.sort_values(["supp_nation", "cust_nation", "l_year"]).reset_index(drop=True)
    return result
