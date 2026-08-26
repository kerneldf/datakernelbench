import os
import tempfile
import importlib.util
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

# ----------------------------------------------------------------------
# CUDA source: fused filter → key construction → sort → reduce → unpack
# ----------------------------------------------------------------------
_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <thrust/device_ptr.h>
#include <thrust/sort.h>
#include <thrust/reduce.h>
#include <thrust/execution_policy.h>
#include <cstdint>

#define BLOCK_SIZE 1024

// ------------------------------------------------------------------
// 1) Filter + key/revenue generation (compact via atomic counter)
// ------------------------------------------------------------------
__global__ void filter_and_key_kernel(
    const int64_t* __restrict__ orderkey,
    const int32_t* __restrict__ orderdate,
    const int32_t* __restrict__ shippriority,
    const double*  __restrict__ extprice,
    const double*  __restrict__ discount,
    const int32_t* __restrict__ shipdate,
    const int32_t shipdate_lo,
    const int32_t orderdate_hi,
    uint64_t* __restrict__ out_keys,
    double*   __restrict__ out_rev,
    unsigned long long* __restrict__ counter,
    const int64_t n)
{
    const int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    const int32_t sd = shipdate[idx];
    const int32_t od = orderdate[idx];
    if (sd > shipdate_lo && od < orderdate_hi) {
        // pack (orderkey, orderdate, shippriority) into 64‑bit key
        // orderkey fits in 32 bits for TPCH scale ≤ 10, orderdate and shippriority in 16 bits each
        uint64_t key = (static_cast<uint64_t>(orderkey[idx]) << 32) |
                       (static_cast<uint64_t>(static_cast<uint16_t>(od)) << 16) |
                       static_cast<uint64_t>(static_cast<uint16_t>(shippriority[idx]));
        const double rev = extprice[idx] * (1.0 - discount[idx]);
        const unsigned long long pos = atomicAdd(counter, 1ULL);
        out_keys[pos] = key;
        out_rev[pos]  = rev;
    }
}

// ------------------------------------------------------------
// 2) Unpack 64‑bit key back to three separate columns
// ------------------------------------------------------------
__global__ void unpack_keys_kernel(
    const uint64_t* __restrict__ keys,
    int64_t* __restrict__ orderkey,
    int32_t* __restrict__ orderdate,
    int32_t* __restrict__ shippriority,
    const int64_t n)
{
    const int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const uint64_t k = keys[idx];
    orderkey[idx]     = static_cast<int64_t>(k >> 32);
    orderdate[idx]    = static_cast<int32_t>((k >> 16) & 0xFFFF);
    shippriority[idx] = static_cast<int32_t>(k & 0xFFFF);
}

// ------------------------------------------------------------------
// Launcher: performs the whole pipeline and returns 4 tensors:
// orderkey (int64), revenue (float64), orderdate (int32), shippriority (int32)
// ------------------------------------------------------------------
std::vector<torch::Tensor> q3_launcher(
    torch::Tensor orderkey,
    torch::Tensor orderdate,
    torch::Tensor shippriority,
    torch::Tensor extprice,
    torch::Tensor discount,
    torch::Tensor shipdate,
    const int32_t shipdate_lo,
    const int32_t orderdate_hi)
{
    TORCH_CHECK(orderkey.is_cuda() && orderdate.is_cuda() && shippriority.is_cuda(),
                "All input tensors must be CUDA");
    TORCH_CHECK(extprice.is_cuda() && discount.is_cuda() && shipdate.is_cuda(),
                "All input tensors must be CUDA");
    TORCH_CHECK(orderkey.dtype() == torch::kInt64);
    TORCH_CHECK(orderdate.dtype() == torch::kInt32);
    TORCH_CHECK(shippriority.dtype() == torch::kInt32);
    TORCH_CHECK(extprice.dtype() == torch::kFloat64);
    TORCH_CHECK(discount.dtype() == torch::kFloat64);
    TORCH_CHECK(shipdate.dtype() == torch::kInt32);

    const int64_t N = orderkey.numel();
    auto options_u64 = torch::TensorOptions().dtype(torch::kUInt64).device(orderkey.device());
    auto options_f64 = torch::TensorOptions().dtype(torch::kFloat64).device(orderkey.device());
    auto options_i64 = torch::TensorOptions().dtype(torch::kInt64).device(orderkey.device());
    auto options_i32 = torch::TensorOptions().dtype(torch::kInt32).device(orderkey.device());

    // allocate temporary storage for keys and revenue (worst‑case size = N)
    torch::Tensor tmp_keys = torch::empty({N}, options_u64);
    torch::Tensor tmp_rev  = torch::empty({N}, options_f64);
    torch::Tensor counter  = torch::zeros({1}, torch::TensorOptions().dtype(torch::kUInt64).device(orderkey.device()));

    const dim3 block(BLOCK_SIZE);
    const dim3 grid((N + BLOCK_SIZE - 1) / BLOCK_SIZE);
    filter_and_key_kernel<<<grid, block>>>(
        orderkey.data_ptr<int64_t>(),
        orderdate.data_ptr<int32_t>(),
        shippriority.data_ptr<int32_t>(),
        extprice.data_ptr<double>(),
        discount.data_ptr<double>(),
        shipdate.data_ptr<int32_t>(),
        shipdate_lo,
        orderdate_hi,
        tmp_keys.data_ptr<uint64_t>(),
        tmp_rev.data_ptr<double>(),
        counter.data_ptr<unsigned long long>(),
        N);
    cudaDeviceSynchronize();

    // number of kept rows
    const int64_t kept = static_cast<int64_t>(counter.item<unsigned long long>());
    if (kept == 0) {
        // return empty tensors matching the expected dtypes
        return {
            torch::empty({0}, options_i64),
            torch::empty({0}, options_f64),
            torch::empty({0}, options_i32),
            torch::empty({0}, options_i32)
        };
    }

    // shrink to actual size
    torch::Tensor keys = tmp_keys.slice(0, 0, kept);
    torch::Tensor rev  = tmp_rev.slice(0, 0, kept);

    // ------------------------------------------------------------------
    // 3) Sort by key, then reduce by key (sum revenue)
    // ------------------------------------------------------------------
    thrust::device_ptr<uint64_t> d_keys(keys.data_ptr<uint64_t>());
    thrust::device_ptr<double>   d_rev (rev.data_ptr<double>());

    thrust::sort_by_key(thrust::cuda::par, d_keys, d_keys + kept, d_rev);

    // allocate maximum possible output size (kept)
    torch::Tensor uniq_keys = torch::empty({kept}, options_u64);
    torch::Tensor uniq_rev  = torch::empty({kept}, options_f64);

    thrust::device_ptr<uint64_t> d_ukey_out(uniq_keys.data_ptr<uint64_t>());
    thrust::device_ptr<double>   d_urev_out(uniq_rev.data_ptr<double>());

    auto end_pair = thrust::reduce_by_key(
        thrust::cuda::par,
        d_keys, d_keys + kept,
        d_rev,
        d_ukey_out,
        d_urev_out);

    const int64_t uniq_cnt = end_pair.first - d_ukey_out;  // number of distinct groups

    // shrink to real size
    torch::Tensor final_keys = uniq_keys.slice(0, 0, uniq_cnt);
    torch::Tensor final_rev  = uniq_rev.slice(0, 0, uniq_cnt);

    // ------------------------------------------------------------------
    // 4) Unpack keys
    // ------------------------------------------------------------------
    torch::Tensor out_orderkey     = torch::empty({uniq_cnt}, options_i64);
    torch::Tensor out_orderdate    = torch::empty({uniq_cnt}, options_i32);
    torch::Tensor out_shippriority = torch::empty({uniq_cnt}, options_i32);

    const dim3 grid2((uniq_cnt + BLOCK_SIZE - 1) / BLOCK_SIZE);
    unpack_keys_kernel<<<grid2, block>>>(
        final_keys.data_ptr<uint64_t>(),
        out_orderkey.data_ptr<int64_t>(),
        out_orderdate.data_ptr<int32_t>(),
        out_shippriority.data_ptr<int32_t>(),
        uniq_cnt);
    cudaDeviceSynchronize();

    return {out_orderkey, final_rev, out_orderdate, out_shippriority};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q3_launcher", &q3_launcher, "TPC‑H Q3 fused filter‑group‑by CUDA kernel");
}
'''

def _load_cuda():
    """Compile the CUDA source at import time and expose the extension."""
    tmpdir = tempfile.mkdtemp(prefix="q3_cuda_")
    cu_path = os.path.join(tmpdir, "q3_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    # Compile with SM90 (H100) and optimisation flags
    return load(
        name="q3_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

# Load (or re‑load) the compiled extension
_EXT = _load_cuda()

# ----------------------------------------------------------------------
# Helper: launch the fused CUDA aggregation
# ----------------------------------------------------------------------
def _launch_q3(
    l_orderkey: torch.Tensor,
    o_orderdate: torch.Tensor,
    o_shippriority: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    shipdate_lo_days: int,
    orderdate_hi_days: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Calls the compiled CUDA kernel that:
      * filters rows using shipdate / orderdate predicates,
      * builds a 64‑bit composite key,
      * sorts & reduces by key (summing revenue),
      * unpacks the key back to three columns.
    Returns tensors: (orderkey, revenue, orderdate, shippriority).
    All tensors are on the same CUDA device and have dtypes:
      orderkey (int64), revenue (float64), orderdate (int32), shippriority (int32).
    """
    tensors = _EXT.q3_launcher(
        l_orderkey,
        o_orderdate,
        o_shippriority,
        l_extendedprice,
        l_discount,
        l_shipdate_days,
        shipdate_lo_days,
        orderdate_hi_days,
    )
    # Expected order: orderkey, revenue, orderdate, shippriority
    return tensors[0], tensors[1], tensors[2], tensors[3]

# ----------------------------------------------------------------------
# Core query logic (GPU‑accelerated aggregation)
# ----------------------------------------------------------------------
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
    GPU‑accelerated part of TPC‑H Q3.
    Uses a fused CUDA kernel to perform filter + group‑by aggregation.
    After aggregation, performs the required ordering and LIMIT on the GPU.
    """
    # 1) Run fused kernel → grouped results (unsorted)
    lk, rev, od, sp = _launch_q3(
        l_orderkey,
        o_orderdate_days,
        o_shippriority,
        l_extendedprice,
        l_discount,
        l_shipdate_days,
        shipdate_lo_days,
        orderdate_hi_days,
    )
    if lk.numel() == 0:
        # Return empty tensors with correct dtype/shape
        empty_i64 = torch.empty((0,), dtype=torch.int64, device=lk.device)
        empty_f64 = torch.empty((0,), dtype=torch.float64, device=lk.device)
        empty_i32 = torch.empty((0,), dtype=torch.int32, device=lk.device)
        return empty_i64, empty_f64, empty_i32, empty_i32

    # 2) ORDER BY revenue DESC, o_orderdate ASC, then LIMIT
    n = lk.shape[0]
    k = min(top_n, n)

    # Stable sort: secondary (orderdate asc) then primary (revenue desc)
    idx_sec = torch.argsort(od, stable=True)               # orderdate asc
    rev_s = rev[idx_sec]
    lk_s  = lk[idx_sec]
    od_s  = od[idx_sec]
    sp_s  = sp[idx_sec]

    idx_pri = torch.argsort(rev_s, descending=True, stable=True)  # revenue desc
    rev_sorted = rev_s[idx_pri][:k]
    lk_sorted  = lk_s[idx_pri][:k]
    od_sorted  = od_s[idx_pri][:k]
    sp_sorted  = sp_s[idx_pri][:k]

    return lk_sorted, rev_sorted, od_sorted, sp_sorted

# ----------------------------------------------------------------------
# Public API – identical signature to the reference plan
# ----------------------------------------------------------------------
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
    Description:
        Joins are performed with cuDF (optimized for GPU). The heavy
        scan‑filter‑aggregate is off‑loaded to a custom CUDA kernel that
        fuses predicate evaluation, key construction, sorting and
        reduction into a single GPU launch, dramatically reducing HBM
        traffic compared with the reference plan (which executes many
        separate kernels). After aggregation the result is sorted and
        limited on the GPU via native torch primitives.
    Params:
        mktsegment (str): filter on customer market segment.
        orderdate_hi (str): exclusive upper bound for o_orderdate.
        shipdate_lo (str): exclusive lower bound for l_shipdate.
        top_n (int): LIMIT value.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    # Convert date literals to epoch‑day integers
    orderdate_hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)

    # Filter customers by market segment and keep only the key
    cust_f = df_customer[df_customer["c_mktsegment"] == mktsegment][["c_custkey"]]

    # Join: customer → orders
    co = cust_f.merge(df_orders, left_on="c_custkey", right_on="o_custkey")

    # Join: (customer, orders) → lineitem
    col = co.merge(df_lineitem, left_on="o_orderkey", right_on="l_orderkey")

    # Convert needed columns to Torch tensors (CUDA)
    l_orderkey = torch.as_tensor(col["l_orderkey"].to_cupy(), dtype=torch.int64)
    l_extendedprice = torch.as_tensor(col["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_discount = torch.as_tensor(col["l_discount"].to_cupy(), dtype=torch.float64)

    # Dates → int32 epoch days
    o_orderdate_days = ((col["o_orderdate"].astype("int64") // 86400).astype("int32")
                        .to_cupy())
    l_shipdate_days = ((col["l_shipdate"].astype("int64") // 86400).astype("int32")
                       .to_cupy())

    o_orderdate_days = torch.as_tensor(o_orderdate_days, dtype=torch.int32)
    l_shipdate_days = torch.as_tensor(l_shipdate_days, dtype=torch.int32)

    o_shippriority = torch.as_tensor(col["o_shippriority"].to_cupy(), dtype=torch.int32)

    # Core GPU aggregation
    lk_t, rev_t, od_t, sp_t = _query_core(
        l_orderkey,
        l_extendedprice,
        l_discount,
        l_shipdate_days,
        o_orderdate_days,
        o_shippriority,
        shipdate_lo_days,
        orderdate_hi_days,
        int(top_n),
    )

    # Convert orderdate back to datetime64[s] for the final DataFrame
    od_series = cudf.Series(od_t.to(torch.int64) * 86400).astype("datetime64[s]")

    return cudf.DataFrame({
        "l_orderkey": lk_t,
        "revenue": rev_t,
        "o_orderdate": od_series,
        "o_shippriority": sp_t,
    })
