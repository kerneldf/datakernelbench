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

// Fused kernel: filter by date predicates + calculate revenue per row
// Memory-bound optimization: single pass through data, coalesced access,
// atomic compaction to output only valid rows (reduces downstream memory traffic)
__global__ void q3_filter_revenue_kernel(
    const int64_t* __restrict__ orderkey_ptr,
    const double* __restrict__ extendedprice_ptr,
    const double* __restrict__ discount_ptr,
    const int32_t* __restrict__ shipdate_days_ptr,
    const int32_t* __restrict__ orderdate_days_ptr,
    const int32_t* __restrict__ shippriority_ptr,
    int32_t shipdate_lo_days,
    int32_t orderdate_hi_days,
    int64_t* __restrict__ out_orderkey,
    int32_t* __restrict__ out_orderdate,
    int32_t* __restrict__ out_shippriority,
    double* __restrict__ out_revenue,
    unsigned long long* __restrict__ out_count,
    int64_t n_elements
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n_elements) {
        int32_t sd = shipdate_days_ptr[idx];
        int32_t od_in = orderdate_days_ptr[idx];
        
        // Apply date filters: l_shipdate > shipdate_lo AND o_orderdate < orderdate_hi
        if (sd > shipdate_lo_days && od_in < orderdate_hi_days) {
            // Atomic compaction: get unique output index
            // Use unsigned long long for atomicAdd compatibility
            unsigned long long valid_idx = atomicAdd(out_count, 1ULL);
            out_orderkey[valid_idx] = orderkey_ptr[idx];
            out_orderdate[valid_idx] = od_in;
            out_shippriority[valid_idx] = shippriority_ptr[idx];
            // Revenue = extendedprice * (1 - discount), float64 for TPC-H precision
            out_revenue[valid_idx] = extendedprice_ptr[idx] * (1.0 - discount_ptr[idx]);
        }
    }
}

// C++ launcher: validates dtypes, moves to CUDA, launches kernel, returns compacted tensors
std::vector<torch::Tensor> q3_filter_revenue_launcher(
    torch::Tensor orderkey,
    torch::Tensor extendedprice,
    torch::Tensor discount,
    torch::Tensor shipdate_days,
    torch::Tensor orderdate_days,
    torch::Tensor shippriority,
    int32_t shipdate_lo_days,
    int32_t orderdate_hi_days
) {
    // Ensure all tensors are on CUDA and contiguous for coalesced access
    if (!orderkey.is_cuda()) orderkey = orderkey.cuda();
    if (!extendedprice.is_cuda()) extendedprice = extendedprice.cuda();
    if (!discount.is_cuda()) discount = discount.cuda();
    if (!shipdate_days.is_cuda()) shipdate_days = shipdate_days.cuda();
    if (!orderdate_days.is_cuda()) orderdate_days = orderdate_days.cuda();
    if (!shippriority.is_cuda()) shippriority = shippriority.cuda();
    
    orderkey = orderkey.contiguous();
    extendedprice = extendedprice.contiguous();
    discount = discount.contiguous();
    shipdate_days = shipdate_days.contiguous();
    orderdate_days = orderdate_days.contiguous();
    shippriority = shippriority.contiguous();
    
    // Validate dtypes match TPC-H requirements (float64 for decimals, int32 for dates)
    TORCH_CHECK(orderkey.scalar_type() == torch::kInt64, "orderkey must be int64");
    TORCH_CHECK(extendedprice.scalar_type() == torch::kFloat64, "extendedprice must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(shipdate_days.scalar_type() == torch::kInt32, "shipdate_days must be int32");
    TORCH_CHECK(orderdate_days.scalar_type() == torch::kInt32, "orderdate_days must be int32");
    TORCH_CHECK(shippriority.scalar_type() == torch::kInt32, "shippriority must be int32");
    
    int64_t n = orderkey.numel();
    
    // Allocate output buffers (worst case: all rows pass filter)
    auto options_int64 = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);
    auto options_int32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    auto options_float64 = torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCUDA);
    
    auto out_orderkey = torch::empty({n}, options_int64);
    auto out_orderdate = torch::empty({n}, options_int32);
    auto out_shippriority = torch::empty({n}, options_int32);
    auto out_revenue = torch::empty({n}, options_float64);
    auto out_count = torch::zeros({1}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA));
    
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    q3_filter_revenue_kernel<<<blocks, BLOCK_SIZE>>>(
        orderkey.data_ptr<int64_t>(),
        extendedprice.data_ptr<double>(),
        discount.data_ptr<double>(),
        shipdate_days.data_ptr<int32_t>(),
        orderdate_days.data_ptr<int32_t>(),
        shippriority.data_ptr<int32_t>(),
        shipdate_lo_days,
        orderdate_hi_days,
        out_orderkey.data_ptr<int64_t>(),
        out_orderdate.data_ptr<int32_t>(),
        out_shippriority.data_ptr<int32_t>(),
        out_revenue.data_ptr<double>(),
        (unsigned long long*)out_count.data_ptr<int64_t>(),
        n
    );
    
    // Synchronize to ensure out_count is updated before reading
    cudaDeviceSynchronize();
    
    int64_t count = out_count.item<int64_t>();
    
    // Slice outputs to actual filtered count (reduces memory for downstream ops)
    out_orderkey = out_orderkey.narrow(0, 0, count);
    out_orderdate = out_orderdate.narrow(0, 0, count);
    out_shippriority = out_shippriority.narrow(0, 0, count);
    out_revenue = out_revenue.narrow(0, 0, count);
    
    return {out_orderkey, out_orderdate, out_shippriority, out_revenue};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q3_filter_revenue_launcher", &q3_filter_revenue_launcher, "TPC-H Q3 filter and revenue calculation (CUDA fused kernel)");
}
'''

def _load_cuda():
    """
    Compile CUDA kernel at import time using torch.utils.cpp_extension.load().
    Writes _CUDA_SOURCE to temp .cu file, compiles with -arch=sm_90 for H100.
    """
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
        extra_cuda_cflags=["-O3", "-arch=sm_90"],  # H100 = sm_90
        with_cuda=True,
        build_directory=build_dir,
    )

# Compile once at module import
_EXT = _load_cuda()

def _query_core(
    l_orderkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    o_orderdate_days: torch.Tensor,
    o_shippriority: torch.Tensor,
    shipdate_lo_days: int,
    orderdate_hi_days: int,
    top_n: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    GPU-accelerated query core using CUDA for filter + revenue projection.
    
    CUDA kernel handles: date filtering + revenue calculation in one fused pass.
    PyTorch handles: GROUP BY (unique + scatter_add), sort, limit.
    
    Why faster: Reduces memory traffic by filtering early in CUDA, computing
    revenue per row without intermediate temporaries. Single kernel launch
    instead of multiple cuDF/PyTorch operations on full joined dataset.
    """
    # CUDA kernel: filter rows by date predicates, calculate revenue, compact output
    filtered = _EXT.q3_filter_revenue_launcher(
        l_orderkey,
        l_extendedprice,
        l_discount,
        l_shipdate_days,
        o_orderdate_days,
        o_shippriority,
        shipdate_lo_days,
        orderdate_hi_days,
    )
    
    lk = filtered[0]  # l_orderkey (filtered)
    od = filtered[1]  # o_orderdate (filtered)
    sp = filtered[2]  # o_shippriority (filtered)
    rev = filtered[3]  # revenue per row (filtered)
    
    # Handle empty result case
    if lk.numel() == 0:
        return (
            torch.empty(0, dtype=torch.int64, device=lk.device),
            torch.empty(0, dtype=torch.float64, device=lk.device),
            torch.empty(0, dtype=torch.int32, device=lk.device),
            torch.empty(0, dtype=torch.int32, device=lk.device),
        )
    
    # GROUP BY (l_orderkey, o_orderdate, o_shippriority) -> SUM(revenue)
    # Use torch.unique with inverse for scatter_add aggregation
    keys = torch.stack([lk.to(torch.int64), od.to(torch.int64), sp.to(torch.int64)], dim=1)
    unique_keys, inverse = torch.unique(keys, dim=0, return_inverse=True)
    
    revenue_sum = torch.zeros(unique_keys.shape[0], dtype=rev.dtype, device=rev.device)
    revenue_sum.scatter_add_(0, inverse, rev)
    
    u_lk = unique_keys[:, 0]
    u_od = unique_keys[:, 1].to(torch.int32)
    u_sp = unique_keys[:, 2].to(torch.int32)
    
    # ORDER BY revenue DESC, o_orderdate ASC LIMIT top_n
    n = unique_keys.shape[0]
    k = min(top_n, n)
    
    if k == 0:
        return (
            torch.empty(0, dtype=torch.int64, device=lk.device),
            torch.empty(0, dtype=torch.float64, device=lk.device),
            torch.empty(0, dtype=torch.int32, device=lk.device),
            torch.empty(0, dtype=torch.int32, device=lk.device),
        )
    
    # Stable sort: secondary key first (o_orderdate ASC), then primary (revenue DESC)
    idx_sec = torch.argsort(u_od, stable=True)
    rev_s = revenue_sum[idx_sec]
    lk_s = u_lk[idx_sec]
    od_s = u_od[idx_sec]
    sp_s = u_sp[idx_sec]
    
    idx_pri = torch.argsort(rev_s, descending=True, stable=True)
    rev_sorted = rev_s[idx_pri][:k]
    lk_sorted = lk_s[idx_pri][:k]
    od_sorted = od_s[idx_pri][:k]
    sp_sorted = sp_s[idx_pri][:k]
    
    return lk_sorted, rev_sorted, od_sorted, sp_sorted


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
    
    Description: TPC-H Q3 - Shipping Priority Query. 
                 cuDF: handles string filtering (mktsegment) and multi-table joins 
                       (customer→orders→lineitem), which involve complex operations.
                 CUDA: fused kernel for date filtering + revenue calculation on joined 
                       tensors. Reduces memory traffic by compacting filtered rows 
                       early (one pass vs multiple cuDF/PyTorch operations).
                 PyTorch: GROUP BY aggregation (unique + scatter_add), sort, limit.
    
    Params:
        mktsegment (str): customer market segment filter (default: 'BUILDING').
        orderdate_hi (str): exclusive upper bound on o_orderdate (default: '1995-03-15').
        shipdate_lo (str): exclusive lower bound on l_shipdate (default: '1995-03-15').
        top_n (int): LIMIT value for top results by revenue (default: 10).
    
    Returns:
        cudf.DataFrame with columns: l_orderkey, revenue, o_orderdate, o_shippriority
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    # Convert string dates to int32 epoch days (seconds since epoch / 86400)
    orderdate_hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)

    # Filter customers by mktsegment (string comparison - cuDF handles efficiently)
    cust_f = df_customer[df_customer["c_mktsegment"] == mktsegment][["c_custkey"]]

    # Join customer -> orders (on c_custkey = o_custkey)
    co = cust_f.merge(df_orders, left_on="c_custkey", right_on="o_custkey")

    # Join (customer, orders) -> lineitem (on o_orderkey = l_orderkey)
    col = co.merge(df_lineitem, left_on="o_orderkey", right_on="l_orderkey")

    # Convert date columns to int32 epoch days for CUDA kernel
    o_orderdate_days = (
        (col["o_orderdate"].astype("int64") // 86400).astype("int32")
    )
    l_shipdate_days = (
        (col["l_shipdate"].astype("int64") // 86400).astype("int32")
    )

    # Transfer data to GPU tensors (cuDF -> cupy -> torch)
    lk_t, rev_t, od_t, sp_t = _query_core(
        torch.as_tensor(col["l_orderkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(col["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(col["l_discount"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(l_shipdate_days.to_cupy(), dtype=torch.int32),
        torch.as_tensor(o_orderdate_days.to_cupy(), dtype=torch.int32),
        torch.as_tensor(col["o_shippriority"].to_cupy(), dtype=torch.int32),
        shipdate_lo_days,
        orderdate_hi_days,
        int(top_n),
    )

    # Convert orderdate back to datetime64[s] for cudf output
    od_series = cudf.Series(od_t.to(torch.int64) * 86400).astype("datetime64[s]")

    return cudf.DataFrame({
        "l_orderkey": lk_t,
        "revenue": rev_t,
        "o_orderdate": od_series,
        "o_shippriority": sp_t,
    })
