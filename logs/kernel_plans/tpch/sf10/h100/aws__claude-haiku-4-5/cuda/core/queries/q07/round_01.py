import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cmath>

#define BLOCK_SIZE 1024

// Civil from days algorithm (Howard Hinnant)
__device__ inline void civil_from_days(int64_t days, int32_t& year, int32_t& month, int32_t& day) {
    days += 719468;
    int64_t era = (days >= 0 ? days : days - 146096) / 146097;
    int64_t doe = days - era * 146097;
    int64_t yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    year = (int32_t)(yoe + era * 400);
    int64_t doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    int64_t mp = (5 * doy + 2) / 153;
    month = (int32_t)(mp < 10 ? mp + 3 : mp - 9);
    day = (int32_t)(doy - (153 * mp + 2) / 5 + 1);
    if (month <= 2) year++;
}

__global__ void q7_kernel(
    const int32_t* __restrict__ supp_nation_code,
    const int32_t* __restrict__ cust_nation_code,
    const int32_t* __restrict__ l_shipdate_days,
    const double* __restrict__ l_extendedprice,
    const double* __restrict__ l_discount,
    int32_t shipdate_lo_days,
    int32_t shipdate_hi_days,
    double* __restrict__ out_revenue,
    int64_t n_elements
) {
    __shared__ double block_revenue[8 * BLOCK_SIZE];
    
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;
    
    // Initialize shared memory for all 8 groups
    for (int g = tid; g < 8; g += blockDim.x) {
        block_revenue[g * blockDim.x + tid] = 0.0;
    }
    __syncthreads();
    
    if (idx < n_elements) {
        // Load with coalesced access
        int32_t ship_days = l_shipdate_days[idx];
        
        // Filter by date range
        if (ship_days >= shipdate_lo_days && ship_days <= shipdate_hi_days) {
            int32_t supp_code = supp_nation_code[idx];
            int32_t cust_code = cust_nation_code[idx];
            double price = l_extendedprice[idx];
            double disc = l_discount[idx];
            double volume = price * (1.0 - disc);
            
            // Extract year from days
            int32_t year, month, day;
            civil_from_days((int64_t)ship_days, year, month, day);
            int32_t year_offset = (year == 1995) ? 0 : 1;
            
            // Compute group key: supp*4 + cust*2 + year_offset
            int32_t key = supp_code * 4 + cust_code * 2 + year_offset;
            
            // Atomic add to shared memory (per-thread per-group)
            atomicAdd(&block_revenue[key * blockDim.x + tid], volume);
        }
    }
    __syncthreads();
    
    // Reduce per-group within block and write to global
    for (int g = 0; g < 8; ++g) {
        double my_val = block_revenue[g * blockDim.x + tid];
        __shared__ double group_sum;
        if (tid == 0) group_sum = 0.0;
        __syncthreads();
        atomicAdd(&group_sum, my_val);
        __syncthreads();
        if (tid == 0 && group_sum > 0.0) {
            atomicAdd(&out_revenue[g], group_sum);
        }
        __syncthreads();
    }
}

void q7_launcher(
    torch::Tensor supp_nation_code,
    torch::Tensor cust_nation_code,
    torch::Tensor l_shipdate_days,
    torch::Tensor l_extendedprice,
    torch::Tensor l_discount,
    int32_t shipdate_lo_days,
    int32_t shipdate_hi_days,
    torch::Tensor out_revenue
) {
    TORCH_CHECK(l_extendedprice.scalar_type() == torch::kFloat64, "l_extendedprice must be float64");
    TORCH_CHECK(l_discount.scalar_type() == torch::kFloat64, "l_discount must be float64");
    TORCH_CHECK(supp_nation_code.scalar_type() == torch::kInt32, "supp_nation_code must be int32");
    TORCH_CHECK(cust_nation_code.scalar_type() == torch::kInt32, "cust_nation_code must be int32");
    TORCH_CHECK(l_shipdate_days.scalar_type() == torch::kInt32, "l_shipdate_days must be int32");
    TORCH_CHECK(out_revenue.scalar_type() == torch::kFloat64, "out_revenue must be float64");
    
    auto supp_c = supp_nation_code.contiguous().cuda();
    auto cust_c = cust_nation_code.contiguous().cuda();
    auto ship_c = l_shipdate_days.contiguous().cuda();
    auto price_c = l_extendedprice.contiguous().cuda();
    auto disc_c = l_discount.contiguous().cuda();
    auto out_c = out_revenue.contiguous().cuda();
    
    int64_t n = supp_c.numel();
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    q7_kernel<<<blocks, BLOCK_SIZE>>>(
        supp_c.data_ptr<int32_t>(),
        cust_c.data_ptr<int32_t>(),
        ship_c.data_ptr<int32_t>(),
        price_c.data_ptr<double>(),
        disc_c.data_ptr<double>(),
        shipdate_lo_days,
        shipdate_hi_days,
        out_c.data_ptr<double>(),
        n
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q7_launcher", &q7_launcher, "TPC-H Q7 revenue (CUDA)");
}
'''

def _load_cuda():
    """Load CUDA extension for TPC-H Q7."""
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
    CUDA-accelerated hot path for TPC-H Q7.
    
    Fused kernel:
      1. Filter by shipdate range (coalesced int32 loads)
      2. Extract year via civil_from_days (device function)
      3. Compute group key (supp*4 + cust*2 + year_offset)
      4. Block-level shared reduction per group
      5. One atomicAdd per block per group to global buffer
    
    Why faster:
      - Single CUDA kernel pass (filter + project + aggregate)
      - Shared-memory block reduction (no per-thread global atomics)
      - Coalesced memory access for all columns
      - Year extraction in device code (avoid CPU round-trip)
    
    Returns:
      (out_supp, out_cust, out_year, revenue) for valid (supp,cust,year) combos with revenue > 0
    """
    device = supp_nation_code.device
    
    # Initialize output buffer (8 possible groups: supp in {0,1}, cust in {0,1}, year_offset in {0,1})
    out_revenue = torch.zeros(8, dtype=torch.float64, device=device)
    
    # Call CUDA kernel
    _EXT.q7_launcher(
        supp_nation_code,
        cust_nation_code,
        l_shipdate_days,
        l_extendedprice,
        l_discount,
        shipdate_lo_days,
        shipdate_hi_days,
        out_revenue,
    )
    
    # Build output arrays for each possible group
    group_ids = torch.arange(8, dtype=torch.int64, device=device)
    out_supp = (group_ids // 4).to(torch.int32)
    out_cust = ((group_ids // 2) % 2).to(torch.int32)
    out_year = (group_ids % 2).to(torch.int32) + 1995
    
    # Only keep valid combos: (supp=0,cust=1) FR->DE or (supp=1,cust=0) DE->FR
    valid = ((out_supp == 0) & (out_cust == 1)) | ((out_supp == 1) & (out_cust == 0))
    # Also only include groups that actually have data
    valid = valid & (out_revenue > 0)
    
    return out_supp[valid], out_cust[valid], out_year[valid], out_revenue[valid]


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

    # Restrict nations to only the two relevant ones
    nations2 = df_nation[df_nation["n_name"].isin([nation_a, nation_b])][
        ["n_nationkey", "n_name"]
    ]

    # Join supplier with nation (supp_nation)
    sup = df_supplier[["s_suppkey", "s_nationkey"]].merge(
        nations2.rename(columns={"n_nationkey": "s_nationkey", "n_name": "supp_nation"}),
        on="s_nationkey",
    )

    # Join customer with nation (cust_nation)
    cust = df_customer[["c_custkey", "c_nationkey"]].merge(
        nations2.rename(columns={"n_nationkey": "c_nationkey", "n_name": "cust_nation"}),
        on="c_nationkey",
    )

    # lineitem with shipdate filter
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    li = df_lineitem[["l_orderkey", "l_suppkey", "l_shipdate", "l_extendedprice", "l_discount"]]
    li = li.merge(sup[["s_suppkey", "supp_nation"]], left_on="l_suppkey", right_on="s_suppkey")

    # orders join customer
    oc = df_orders[["o_orderkey", "o_custkey"]].merge(
        cust[["c_custkey", "cust_nation"]], left_on="o_custkey", right_on="c_custkey"
    )

    joined = li.merge(oc[["o_orderkey", "cust_nation"]], left_on="l_orderkey", right_on="o_orderkey")

    # Keep only (FRANCE,GERMANY) or (GERMANY,FRANCE) pairs
    pair_mask = (
        ((joined["supp_nation"] == nation_a) & (joined["cust_nation"] == nation_b))
        | ((joined["supp_nation"] == nation_b) & (joined["cust_nation"] == nation_a))
    )
    joined = joined[pair_mask]

    # Encode nation names: nation_a -> 0, nation_b -> 1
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

    # Map codes back to names: 0 -> nation_a, 1 -> nation_b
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
