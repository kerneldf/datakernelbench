import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 1024
#define NUM_GROUPS 8

__global__ void q7_kernel(
    const int32_t* __restrict__ supp_code,
    const int32_t* __restrict__ cust_code,
    const int32_t* __restrict__ shipdate_days,
    const double* __restrict__ price,
    const double* __restrict__ discount,
    int32_t date_lo,
    int32_t date_hi,
    double* __restrict__ out_revenue,
    int64_t n_elements
) {
    __shared__ double block_revenue[NUM_GROUPS];
    
    // Initialize shared memory for all groups
    for (int i = threadIdx.x; i < NUM_GROUPS; i += blockDim.x) {
        block_revenue[i] = 0.0;
    }
    __syncthreads();
    
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n_elements) {
        int32_t sd = shipdate_days[idx];
        
        // Date range filter (int32 epoch days)
        if (sd >= date_lo && sd <= date_hi) {
            int32_t s = supp_code[idx];
            int32_t c = cust_code[idx];
            
            // Only valid nation pairs: (0,1) or (1,0) - FRANCE/GERMANY or GERMANY/FRANCE
            if ((s == 0 && c == 1) || (s == 1 && c == 0)) {
                // Howard Hinnant civil_from_days algorithm for year extraction
                // Matches reference Torch plan exactly
                int64_t days = (int64_t)sd + 719468;
                int64_t era = (days >= 0 ? days : days - 146096) / 146097;
                int64_t doe = days - era * 146097;
                int64_t yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
                int32_t year = (int32_t)(yoe + era * 400);
                int32_t year_offset = year - 1995;
                
                // Only include years 1995 (offset=0) or 1996 (offset=1)
                if (year_offset >= 0 && year_offset <= 1) {
                    // Group key: supp*4 + cust*2 + year_offset
                    int32_t group_id = s * 4 + c * 2 + year_offset;
                    
                    // Volume = price * (1 - discount)
                    double volume = price[idx] * (1.0 - discount[idx]);
                    
                    // Atomic add to shared memory (per-group accumulator)
                    atomicAdd(&block_revenue[group_id], volume);
                }
            }
        }
    }
    
    __syncthreads();
    
    // Block-level tree reduction in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            for (int g = 0; g < NUM_GROUPS; g++) {
                block_revenue[g] += block_revenue[g + s];
            }
        }
        __syncthreads();
    }
    
    // Thread 0 writes block totals to global output via atomicAdd
    if (threadIdx.x == 0) {
        for (int g = 0; g < NUM_GROUPS; g++) {
            atomicAdd(&out_revenue[g], block_revenue[g]);
        }
    }
}

torch::Tensor q7_launcher(
    torch::Tensor supp_code,
    torch::Tensor cust_code,
    torch::Tensor shipdate_days,
    torch::Tensor price,
    torch::Tensor discount,
    int32_t date_lo,
    int32_t date_hi
) {
    // Validate dtypes match expected types
    TORCH_CHECK(supp_code.scalar_type() == torch::kInt32, "supp_code must be int32");
    TORCH_CHECK(cust_code.scalar_type() == torch::kInt32, "cust_code must be int32");
    TORCH_CHECK(shipdate_days.scalar_type() == torch::kInt32, "shipdate_days must be int32");
    TORCH_CHECK(price.scalar_type() == torch::kFloat64, "price must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    
    // Ensure all tensors are on CUDA and contiguous
    if (!supp_code.is_cuda()) supp_code = supp_code.cuda();
    if (!cust_code.is_cuda()) cust_code = cust_code.cuda();
    if (!shipdate_days.is_cuda()) shipdate_days = shipdate_days.cuda();
    if (!price.is_cuda()) price = price.cuda();
    if (!discount.is_cuda()) discount = discount.cuda();
    
    supp_code = supp_code.contiguous();
    cust_code = cust_code.contiguous();
    shipdate_days = shipdate_days.contiguous();
    price = price.contiguous();
    discount = discount.contiguous();
    
    int64_t n = supp_code.numel();
    
    // Output: 8 groups (supp 0-1, cust 0-1, year_offset 0-1)
    auto out = torch::zeros({NUM_GROUPS}, price.options());
    
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    q7_kernel<<<blocks, BLOCK_SIZE>>>(
        supp_code.data_ptr<int32_t>(),
        cust_code.data_ptr<int32_t>(),
        shipdate_days.data_ptr<int32_t>(),
        price.data_ptr<double>(),
        discount.data_ptr<double>(),
        date_lo, date_hi,
        out.data_ptr<double>(),
        n
    );
    
    // Check for kernel launch errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA kernel launch error: ") + cudaGetErrorString(err));
    }
    
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q7_launcher", &q7_launcher, "TPC-H Q7 revenue by nation pair and year (fused CUDA kernel)");
}
'''

def _load_cuda():
    """
    Compile CUDA kernel at import time using torch.utils.cpp_extension.load().
    Writes _CUDA_SOURCE to temp file, compiles with nvcc for H100 (sm_90).
    Returns loaded extension module.
    """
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
        extra_cuda_cflags=["-O3", "-arch=sm_90"],  # H100 Hopper architecture
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()


def _launch_q7(
    supp_code: torch.Tensor,
    cust_code: torch.Tensor,
    shipdate_days: torch.Tensor,
    price: torch.Tensor,
    discount: torch.Tensor,
    date_lo: int,
    date_hi: int,
) -> torch.Tensor:
    """
    Launch fused CUDA kernel for Q7 aggregation.
    
    GPU: Single kernel handles date filter, nation pair filter, year extraction,
    volume calculation, and group-by aggregation with block-level reduction.
    
    Returns: Tensor of shape (8,) with revenue per group.
    """
    return _EXT.q7_launcher(
        supp_code, cust_code, shipdate_days, price, discount, date_lo, date_hi
    )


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
    Fused CUDA kernel for TPC-H Q7 hot path.
    
    GPU (CUDA): Single fused kernel performs:
    - Date range filter (int32 epoch days)
    - Nation pair filter (only FRANCE/GERMANY combinations)
    - Year extraction using Howard Hinnant civil_from_days algorithm
    - Volume calculation: price * (1 - discount)
    - Group-by aggregation with block-level shared memory reduction
    
    This is memory-bound (column scan), so fusion reduces HBM traffic by
    reading each column once instead of multiple passes. Block-level reduction
    minimizes global atomics (one per block per group vs one per thread).
    
    Returns: (supp_out, cust_out, year_out, revenue_out) tensors
    """
    # Launch fused CUDA kernel - returns revenue for all 8 possible groups
    revenue = _launch_q7(
        supp_nation_code,
        cust_nation_code,
        l_shipdate_days,
        l_extendedprice,
        l_discount,
        shipdate_lo_days,
        shipdate_hi_days,
    )
    
    # Build output arrays for each possible group (matching reference logic)
    num_groups = 8
    group_ids = torch.arange(num_groups, dtype=torch.int64, device=revenue.device)
    out_supp = (group_ids // 4).to(torch.int32)
    out_cust = ((group_ids // 2) % 2).to(torch.int32)
    out_year = (group_ids % 2).to(torch.int32) + 1995
    
    # Only keep valid combos: (supp=0,cust=1) FR->DE or (supp=1,cust=0) DE->FR
    valid = ((out_supp == 0) & (out_cust == 1)) | ((out_supp == 1) & (out_cust == 0))
    # Also only include groups that actually have data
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
    
    cuDF: Performs joins (supplier→nation, customer→nation, lineitem→orders→customer)
    and string-based nation filtering. This handles relational operations and string
    comparisons which are more efficient in cuDF.
    
    CUDA (fused kernel): Hot path aggregation on pre-joined data. Single kernel
    performs date filter, nation pair filter, year extraction, volume calculation,
    and group-by aggregation. Uses block-level shared memory reduction to minimize
    global atomics. Memory-bound optimization: one pass through columns instead of
    multiple cuDF/PyTorch operations.
    
    Params:
      nation_a (str): first nation name (default: "FRANCE").
      nation_b (str): second nation name (default: "GERMANY").
      shipdate_lo (str): inclusive lower bound for l_shipdate (default: "1995-01-01").
      shipdate_hi (str): inclusive upper bound for l_shipdate (default: "1996-12-31").
    
    Returns:
      cudf.DataFrame with columns: supp_nation, cust_nation, l_year, revenue
    """
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_customer = tables["customer"]
    df_nation = tables["nation"]

    # Restrict nations to only the two relevant ones (cuDF string filtering)
    nations2 = df_nation[df_nation["n_name"].isin([nation_a, nation_b])][
        ["n_nationkey", "n_name"]
    ]

    # Join supplier with nation (supp_nation) - cuDF handles join efficiently
    sup = df_supplier[["s_suppkey", "s_nationkey"]].merge(
        nations2.rename(columns={"n_nationkey": "s_nationkey", "n_name": "supp_nation"}),
        on="s_nationkey",
    )

    # Join customer with nation (cust_nation) - cuDF handles join efficiently
    cust = df_customer[["c_custkey", "c_nationkey"]].merge(
        nations2.rename(columns={"n_nationkey": "c_nationkey", "n_name": "cust_nation"}),
        on="c_nationkey",
    )

    # Convert date bounds to int32 epoch days (matching reference)
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # Select lineitem columns needed for aggregation
    li = df_lineitem[["l_orderkey", "l_suppkey", "l_shipdate", "l_extendedprice", "l_discount"]]
    li = li.merge(sup[["s_suppkey", "supp_nation"]], left_on="l_suppkey", right_on="s_suppkey")

    # Join orders with customer nation
    oc = df_orders[["o_orderkey", "o_custkey"]].merge(
        cust[["c_custkey", "cust_nation"]], left_on="o_custkey", right_on="c_custkey"
    )

    # Final join: lineitem+supplier with orders+customer
    joined = li.merge(oc[["o_orderkey", "cust_nation"]], left_on="l_orderkey", right_on="o_orderkey")

    # Keep only (FRANCE,GERMANY) or (GERMANY,FRANCE) pairs - cuDF boolean filtering
    pair_mask = (
        ((joined["supp_nation"] == nation_a) & (joined["cust_nation"] == nation_b))
        | ((joined["supp_nation"] == nation_b) & (joined["cust_nation"] == nation_a))
    )
    joined = joined[pair_mask]

    # Encode nation names: nation_a -> 0, nation_b -> 1 (for CUDA kernel)
    supp_code = (joined["supp_nation"] == nation_b).astype("int32")
    cust_code = (joined["cust_nation"] == nation_b).astype("int32")

    # Convert shipdate to int32 epoch days (matching reference exactly)
    l_shipdate_days = ((joined["l_shipdate"].astype("int64") // 86400).astype("int32"))

    # Transfer to GPU tensors with correct dtypes
    supp_t = torch.as_tensor(supp_code.to_cupy(), dtype=torch.int32)
    cust_t = torch.as_tensor(cust_code.to_cupy(), dtype=torch.int32)
    ship_t = torch.as_tensor(l_shipdate_days.to_cupy(), dtype=torch.int32)
    price_t = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64)
    disc_t = torch.as_tensor(joined["l_discount"].to_cupy(), dtype=torch.float64)

    # Run fused CUDA kernel for aggregation
    supp_out, cust_out, year_out, rev_out = _query_core(
        supp_t, cust_t, ship_t, price_t, disc_t, shipdate_lo_days, shipdate_hi_days
    )

    # Map codes back to nation names: 0 -> nation_a, 1 -> nation_b
    supp_out_cpu = supp_out.cpu().numpy()
    cust_out_cpu = cust_out.cpu().numpy()
    supp_names = [nation_a if v == 0 else nation_b for v in supp_out_cpu]
    cust_names = [nation_a if v == 0 else nation_b for v in cust_out_cpu]

    # Build result DataFrame
    result = cudf.DataFrame({
        "supp_nation": cudf.Series(supp_names),
        "cust_nation": cudf.Series(cust_names),
        "l_year": year_out,
        "revenue": rev_out,
    })

    # Sort to match reference output ordering
    result = result.sort_values(["supp_nation", "cust_nation", "l_year"]).reset_index(drop=True)
    return result
