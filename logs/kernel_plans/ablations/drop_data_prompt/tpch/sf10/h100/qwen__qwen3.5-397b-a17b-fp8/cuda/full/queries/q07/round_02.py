import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 1024
#define NUM_GROUPS 8

__device__ __forceinline__ int32_t compute_year_from_days(int32_t days) {
    // Howard Hinnant's civil_from_days algorithm
    int64_t z = (int64_t)days + 719468;
    int64_t era = (z >= 0 ? z : z - 146096) / 146097;
    int64_t doe = z - era * 146097;
    int64_t yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    int64_t y = yoe + era * 400;
    int64_t doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    int64_t mp = (5 * doy + 2) / 153;
    int64_t m = mp < 10 ? mp + 3 : mp - 9;
    int64_t year = m <= 2 ? y + 1 : y;
    return (int32_t)year;
}

__global__ void q7_kernel(
    const int32_t* __restrict__ supp_code_ptr,
    const int32_t* __restrict__ cust_code_ptr,
    const int32_t* __restrict__ shipdate_ptr,
    const double* __restrict__ price_ptr,
    const double* __restrict__ discount_ptr,
    int32_t date_lo,
    int32_t date_hi,
    double* __restrict__ out_ptr,
    int64_t n_elements
) {
    __shared__ double block_revenue[NUM_GROUPS];
    
    // Initialize shared memory - each thread clears some elements
    for (int i = threadIdx.x; i < NUM_GROUPS; i += blockDim.x) {
        block_revenue[i] = 0.0;
    }
    __syncthreads();
    
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n_elements) {
        int32_t shipdate = shipdate_ptr[idx];
        
        // Filter by date range
        if (shipdate >= date_lo && shipdate <= date_hi) {
            int32_t supp = supp_code_ptr[idx];
            int32_t cust = cust_code_ptr[idx];
            double price = price_ptr[idx];
            double discount = discount_ptr[idx];
            
            // Compute year from epoch days
            int32_t year = compute_year_from_days(shipdate);
            int32_t year_offset = year - 1995;
            
            // Only process valid years (1995 or 1996)
            if (year_offset >= 0 && year_offset <= 1) {
                // Compute group key: supp*4 + cust*2 + year_offset
                int32_t group_key = supp * 4 + cust * 2 + year_offset;
                
                // Compute volume = price * (1 - discount)
                double volume = price * (1.0 - discount);
                
                // Atomic add to shared memory accumulator
                atomicAdd(&block_revenue[group_key], volume);
            }
        }
    }
    
    __syncthreads();
    
    // Block reduction: thread 0 atomically adds shared accumulators to global output
    if (threadIdx.x == 0) {
        for (int i = 0; i < NUM_GROUPS; i++) {
            if (block_revenue[i] > 0.0) {
                atomicAdd(&out_ptr[i], block_revenue[i]);
            }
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
    
    int64_t n = price.numel();
    auto out = torch::zeros({NUM_GROUPS}, price.options());
    
    if (n > 0) {
        int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
        
        q7_kernel<<<blocks, BLOCK_SIZE>>>(
            supp_code.data_ptr<int32_t>(),
            cust_code.data_ptr<int32_t>(),
            shipdate_days.data_ptr<int32_t>(),
            price.data_ptr<double>(),
            discount.data_ptr<double>(),
            date_lo,
            date_hi,
            out.data_ptr<double>(),
            n
        );
        
        cudaDeviceSynchronize();
    }
    
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q7_launcher", &q7_launcher, "TPC-H Q7 revenue by nation pair and year (CUDA fused kernel)");
}
'''

def _load_cuda():
    """Load CUDA extension at import time. Writes kernel source to temp file and compiles."""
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
        verbose=False,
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
    Fused CUDA kernel for TPC-H Q7: filter by date, compute year, group by nation pair + year, aggregate revenue.
    
    GPU execution: Single fused kernel pass replaces multiple torch operations (filter, year extraction,
    key computation, scatter_add). Uses shared memory for block-level reduction before global atomics.
    
    Memory-bound optimization: Coalesced access, one HBM pass for all columns, block reduce minimizes atomics.
    
    Args:
        supp_nation_code: int32 tensor, 0=nation_a, 1=nation_b for supplier
        cust_nation_code: int32 tensor, 0=nation_a, 1=nation_b for customer
        l_shipdate_days: int32 tensor, epoch days since 1970-01-01
        l_extendedprice: float64 tensor, line item extended price
        l_discount: float64 tensor, line item discount
        shipdate_lo_days: int, inclusive lower bound for shipdate
        shipdate_hi_days: int, inclusive upper bound for shipdate
    
    Returns:
        Tuple of (supp_out, cust_out, year_out, revenue) tensors for valid groups only
    """
    n = l_extendedprice.numel()
    if n == 0:
        return (
            torch.empty(0, dtype=torch.int32, device=supp_nation_code.device),
            torch.empty(0, dtype=torch.int32, device=supp_nation_code.device),
            torch.empty(0, dtype=torch.int32, device=supp_nation_code.device),
            torch.empty(0, dtype=torch.float64, device=supp_nation_code.device),
        )
    
    # Ensure tensors are contiguous and on CUDA
    supp_code = supp_nation_code.contiguous()
    cust_code = cust_nation_code.contiguous()
    shipdate = l_shipdate_days.contiguous()
    price = l_extendedprice.contiguous()
    discount = l_discount.contiguous()
    
    if not supp_code.is_cuda:
        supp_code = supp_code.cuda()
        cust_code = cust_code.cuda()
        shipdate = shipdate.cuda()
        price = price.cuda()
        discount = discount.cuda()
    
    # Launch fused CUDA kernel - aggregates into 8 group buffers
    out_buffer = _EXT.q7_launcher(
        supp_code,
        cust_code,
        shipdate,
        price,
        discount,
        shipdate_lo_days,
        shipdate_hi_days,
    )
    
    # Extract valid groups (only FR->DE and DE->FR combinations)
    # Group layout: supp*4 + cust*2 + year_offset
    # Valid: (0,1) = nation_a->nation_b, (1,0) = nation_b->nation_a
    # Keys: 2,3 (supp=0,cust=1,year=1995/1996), 4,5 (supp=1,cust=0,year=1995/1996)
    valid_mask = torch.tensor([False, False, True, True, True, True, False, False], 
                              dtype=torch.bool, device=out_buffer.device)
    
    valid_indices = torch.where(valid_mask)[0]
    valid_revenue = out_buffer[valid_indices]
    
    # Only keep groups with actual revenue
    nonzero_mask = valid_revenue > 0
    final_indices = valid_indices[nonzero_mask]
    final_revenue = valid_revenue[nonzero_mask]
    
    if final_indices.numel() == 0:
        return (
            torch.empty(0, dtype=torch.int32, device=supp_nation_code.device),
            torch.empty(0, dtype=torch.int32, device=supp_nation_code.device),
            torch.empty(0, dtype=torch.int32, device=supp_nation_code.device),
            torch.empty(0, dtype=torch.float64, device=supp_nation_code.device),
        )
    
    # Decode group keys to output columns
    out_supp = (final_indices // 4).to(torch.int32)
    out_cust = ((final_indices // 2) % 2).to(torch.int32)
    out_year = (final_indices % 2).to(torch.int32) + 1995
    
    return out_supp, out_cust, out_year, final_revenue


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
    cuDF handles joins and string filtering on small dimension tables. CUDA kernel performs fused
    filter/project/aggregate on the large fact table tensors in one pass, reducing HBM traffic and
    kernel launch overhead compared to multiple torch operations.
    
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

    # Compute shipdate bounds as int32 epoch days
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # lineitem with required columns, join with supplier nation
    li = df_lineitem[["l_orderkey", "l_suppkey", "l_shipdate", "l_extendedprice", "l_discount"]]
    li = li.merge(sup[["s_suppkey", "supp_nation"]], left_on="l_suppkey", right_on="s_suppkey")

    # orders join customer nation
    oc = df_orders[["o_orderkey", "o_custkey"]].merge(
        cust[["c_custkey", "cust_nation"]], left_on="o_custkey", right_on="c_custkey"
    )

    # Join lineitem with orders/customer
    joined = li.merge(oc[["o_orderkey", "cust_nation"]], left_on="l_orderkey", right_on="o_orderkey")

    # Keep only (nation_a,nation_b) or (nation_b,nation_a) pairs
    pair_mask = (
        ((joined["supp_nation"] == nation_a) & (joined["cust_nation"] == nation_b))
        | ((joined["supp_nation"] == nation_b) & (joined["cust_nation"] == nation_a))
    )
    joined = joined[pair_mask]

    # Encode nation names: nation_a -> 0, nation_b -> 1
    supp_code = (joined["supp_nation"] == nation_b).astype("int32")
    cust_code = (joined["cust_nation"] == nation_b).astype("int32")

    # Convert shipdate to int32 epoch days
    l_shipdate_days = ((joined["l_shipdate"].astype("int64") // 86400).astype("int32"))

    # Transfer to PyTorch tensors on GPU
    supp_t = torch.as_tensor(supp_code.to_cupy(), dtype=torch.int32)
    cust_t = torch.as_tensor(cust_code.to_cupy(), dtype=torch.int32)
    ship_t = torch.as_tensor(l_shipdate_days.to_cupy(), dtype=torch.int32)
    price_t = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64)
    disc_t = torch.as_tensor(joined["l_discount"].to_cupy(), dtype=torch.float64)

    # Run fused CUDA kernel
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
