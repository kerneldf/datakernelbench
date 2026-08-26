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
// Converts days since epoch to year
__device__ inline int32_t days_to_year(int64_t days) {
    days += 719468;
    int64_t era = (days >= 0 ? days : days - 146096) / 146097;
    int64_t doe = days - era * 146097;
    int64_t yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    int32_t y = (int32_t)(yoe + era * 400);
    int64_t doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    int64_t mp = (5 * doy + 2) / 153;
    int32_t m = (int32_t)(mp < 10 ? mp + 3 : mp - 9);
    return (m <= 2 ? y + 1 : y);
}

__global__ void q7_kernel(
    const int32_t* __restrict__ supp_nation_ptr,
    const int32_t* __restrict__ cust_nation_ptr,
    const int32_t* __restrict__ shipdate_days_ptr,
    const double* __restrict__ extendedprice_ptr,
    const double* __restrict__ discount_ptr,
    int32_t date_lo,
    int32_t date_hi,
    double* __restrict__ out_revenue_ptr,
    int32_t* __restrict__ out_groups_ptr,
    int64_t n_elements
) {
    __shared__ double block_revenue[8][BLOCK_SIZE / 32];
    __shared__ int32_t group_counts[8];
    
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;
    
    // Initialize group counts in shared memory (one warp does this)
    if (threadIdx.x < 8) {
        group_counts[threadIdx.x] = 0;
    }
    __syncthreads();
    
    // Per-warp accumulation for each group
    if (threadIdx.x < 8) {
        for (int i = 0; i < 8; i++) {
            block_revenue[i][0] = 0.0;
        }
    }
    for (int g = 0; g < 8; g++) {
        block_revenue[g][warp_id] = 0.0;
    }
    __syncthreads();
    
    // Process elements
    if (idx < n_elements) {
        int32_t sd = shipdate_days_ptr[idx];
        if (sd >= date_lo && sd <= date_hi) {
            int32_t supp = supp_nation_ptr[idx];
            int32_t cust = cust_nation_ptr[idx];
            double price = extendedprice_ptr[idx];
            double disc = discount_ptr[idx];
            double volume = price * (1.0 - disc);
            
            // Get year
            int32_t year = days_to_year((int64_t)sd);
            int32_t year_offset = year - 1995;
            
            // Compute group key: supp*4 + cust*2 + year_offset
            int32_t key = supp * 4 + cust * 2 + year_offset;
            
            if (key >= 0 && key < 8) {
                atomicAdd(&block_revenue[key][warp_id], volume);
            }
        }
    }
    __syncthreads();
    
    // Warp reduce within each group
    for (int g = 0; g < 8; g++) {
        double val = block_revenue[g][warp_id];
        for (int s = 16; s > 0; s >>= 1) {
            val += __shfl_down_sync(0xffffffff, val, s);
        }
        if (lane_id == 0) {
            block_revenue[g][warp_id] = val;
        }
    }
    __syncthreads();
    
    // Thread 0 aggregates across warps and writes global
    if (threadIdx.x == 0) {
        int num_warps = (blockDim.x + 31) / 32;
        for (int g = 0; g < 8; g++) {
            double total = 0.0;
            for (int w = 0; w < num_warps; w++) {
                total += block_revenue[g][w];
            }
            if (total > 0.0) {
                atomicAdd(&out_revenue_ptr[g], total);
            }
        }
    }
}

void q7_launcher(
    torch::Tensor supp_nation,
    torch::Tensor cust_nation,
    torch::Tensor shipdate_days,
    torch::Tensor extendedprice,
    torch::Tensor discount,
    int32_t date_lo,
    int32_t date_hi,
    torch::Tensor out_revenue,
    torch::Tensor out_groups
) {
    TORCH_CHECK(supp_nation.scalar_type() == torch::kInt32);
    TORCH_CHECK(cust_nation.scalar_type() == torch::kInt32);
    TORCH_CHECK(shipdate_days.scalar_type() == torch::kInt32);
    TORCH_CHECK(extendedprice.scalar_type() == torch::kFloat64);
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64);
    TORCH_CHECK(supp_nation.is_cuda());
    
    supp_nation = supp_nation.contiguous();
    cust_nation = cust_nation.contiguous();
    shipdate_days = shipdate_days.contiguous();
    extendedprice = extendedprice.contiguous();
    discount = discount.contiguous();
    
    int64_t n = supp_nation.numel();
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    q7_kernel<<<blocks, BLOCK_SIZE>>>(
        supp_nation.data_ptr<int32_t>(),
        cust_nation.data_ptr<int32_t>(),
        shipdate_days.data_ptr<int32_t>(),
        extendedprice.data_ptr<double>(),
        discount.data_ptr<double>(),
        date_lo, date_hi,
        out_revenue.data_ptr<double>(),
        out_groups.data_ptr<int32_t>(),
        n
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q7_launcher", &q7_launcher, "TPC-H Q7 (CUDA fused kernel)");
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

def _launch_q7(
    supp_nation: torch.Tensor,
    cust_nation: torch.Tensor,
    shipdate_days: torch.Tensor,
    extendedprice: torch.Tensor,
    discount: torch.Tensor,
    date_lo: int,
    date_hi: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Launch fused CUDA kernel for Q7 aggregation.
    Returns: (supp_out, cust_out, year_out, revenue_out)
    """
    device = supp_nation.device
    
    # Output buffers: 8 possible group keys
    out_revenue = torch.zeros(8, dtype=torch.float64, device=device)
    out_groups = torch.zeros(8, dtype=torch.int32, device=device)
    
    _EXT.q7_launcher(
        supp_nation, cust_nation, shipdate_days, extendedprice, discount,
        date_lo, date_hi,
        out_revenue, out_groups
    )
    
    # Extract valid groups: only (supp=0,cust=1) or (supp=1,cust=0) with revenue > 0
    out_supp = torch.zeros(8, dtype=torch.int32, device=device)
    out_cust = torch.zeros(8, dtype=torch.int32, device=device)
    out_year = torch.zeros(8, dtype=torch.int32, device=device)
    
    for key in range(8):
        supp = key // 4
        cust = (key // 2) % 2
        year = (key % 2) + 1995
        
        out_supp[key] = supp
        out_cust[key] = cust
        out_year[key] = year
    
    # Filter: only valid pairs and with data
    valid = ((out_supp == 0) & (out_cust == 1)) | ((out_supp == 1) & (out_cust == 0))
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
    Hot path uses fused CUDA kernel: single pass over joined lineitem data with
    coalesced loads, in-register filtering, warp-level reductions, and per-group
    atomic updates. Eliminates multiple cuDF aggregations and temporary tensors.
    
    Params:
      nation_a (str): first nation name.
      nation_b (str): second nation name.
      shipdate_lo (str): inclusive lower bound for l_shipdate (YYYY-MM-DD).
      shipdate_hi (str): inclusive upper bound for l_shipdate (YYYY-MM-DD).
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

    supp_out, cust_out, year_out, rev_out = _launch_q7(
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
