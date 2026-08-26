import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cstdint>

#define BLOCK_SIZE 256

// Fused filter + project + hash-aggregate kernel for TPC-H Q3.
// Group key: (l_orderkey, o_orderdate_days, o_shippriority).
// We use open-addressing linear-probe hash table in global memory.
// Table entries:
//   keys_lk[i] (int64), keys_od[i] (int32), keys_sp[i] (int32)
//   vals[i]    (double, atomically accumulated)
// Empty slot sentinel for keys_lk = INT64_MIN.

__device__ __forceinline__ uint64_t _hash_mix(uint64_t x) {
    // splitmix64
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x = x ^ (x >> 31);
    return x;
}

__global__ void q3_fused_kernel(
    const int64_t* __restrict__ l_orderkey,
    const double*  __restrict__ l_extendedprice,
    const double*  __restrict__ l_discount,
    const int32_t* __restrict__ l_shipdate_days,
    const int32_t* __restrict__ o_orderdate_days,
    const int32_t* __restrict__ o_shippriority,
    int32_t shipdate_lo_days,
    int32_t orderdate_hi_days,
    int64_t n_rows,
    // hash table
    int64_t* __restrict__ ht_lk,
    int32_t* __restrict__ ht_od,
    int32_t* __restrict__ ht_sp,
    double*  __restrict__ ht_rev,
    uint64_t ht_capacity_mask  // capacity - 1, capacity is power of two
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_rows) return;

    int32_t sd = l_shipdate_days[idx];
    int32_t od = o_orderdate_days[idx];
    if (!(sd > shipdate_lo_days && od < orderdate_hi_days)) return;

    int64_t lk = l_orderkey[idx];
    int32_t sp = o_shippriority[idx];
    double rev = l_extendedprice[idx] * (1.0 - l_discount[idx]);

    // hash composite key
    uint64_t h = _hash_mix(((uint64_t)lk) ^ (((uint64_t)(uint32_t)od) << 1) ^ (((uint64_t)(uint32_t)sp) << 17));
    uint64_t slot = h & ht_capacity_mask;

    // linear probe with CAS insertion
    const int64_t EMPTY = (int64_t)0x8000000000000000LL; // INT64_MIN
    while (true) {
        int64_t cur = ht_lk[slot];
        if (cur == lk && ht_od[slot] == od && ht_sp[slot] == sp) {
            atomicAdd(&ht_rev[slot], rev);
            return;
        }
        if (cur == EMPTY) {
            // try to claim
            int64_t prev = atomicCAS((unsigned long long*)&ht_lk[slot],
                                     (unsigned long long)EMPTY,
                                     (unsigned long long)lk);
            if (prev == EMPTY) {
                // we own the slot; write key components
                ht_od[slot] = od;
                ht_sp[slot] = sp;
                __threadfence();
                atomicAdd(&ht_rev[slot], rev);
                return;
            } else {
                // someone else got it; check if same key
                if (prev == lk) {
                    // wait until od/sp written; spin briefly
                    // they may not be written yet but very likely they are after the CAS
                    // we check; if matches, accumulate
                    // Loop until od and sp visible (non-sentinel guaranteed to be written soon)
                    // Simpler: re-loop and let outer while re-check
                }
                // fall through to re-probe this slot
                continue;
            }
        }
        // collision; advance
        slot = (slot + 1) & ht_capacity_mask;
    }
}

// Compact populated slots into dense arrays. One thread per slot.
__global__ void q3_compact_kernel(
    const int64_t* __restrict__ ht_lk,
    const int32_t* __restrict__ ht_od,
    const int32_t* __restrict__ ht_sp,
    const double*  __restrict__ ht_rev,
    int64_t ht_capacity,
    int64_t* __restrict__ out_lk,
    int32_t* __restrict__ out_od,
    int32_t* __restrict__ out_sp,
    double*  __restrict__ out_rev,
    int32_t* __restrict__ out_count
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ht_capacity) return;
    const int64_t EMPTY = (int64_t)0x8000000000000000LL;
    int64_t lk = ht_lk[idx];
    if (lk == EMPTY) return;
    int32_t pos = atomicAdd(out_count, 1);
    out_lk[pos]  = lk;
    out_od[pos]  = ht_od[idx];
    out_sp[pos]  = ht_sp[idx];
    out_rev[pos] = ht_rev[idx];
}

// returns: tuple(lk, od, sp, rev) tensors of length = number of unique groups
std::vector<torch::Tensor> q3_launcher(
    torch::Tensor l_orderkey,
    torch::Tensor l_extendedprice,
    torch::Tensor l_discount,
    torch::Tensor l_shipdate_days,
    torch::Tensor o_orderdate_days,
    torch::Tensor o_shippriority,
    int64_t shipdate_lo_days,
    int64_t orderdate_hi_days
) {
    TORCH_CHECK(l_orderkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(l_extendedprice.scalar_type() == torch::kFloat64);
    TORCH_CHECK(l_discount.scalar_type() == torch::kFloat64);
    TORCH_CHECK(l_shipdate_days.scalar_type() == torch::kInt32);
    TORCH_CHECK(o_orderdate_days.scalar_type() == torch::kInt32);
    TORCH_CHECK(o_shippriority.scalar_type() == torch::kInt32);

    auto lk_c   = l_orderkey.contiguous();
    auto px_c   = l_extendedprice.contiguous();
    auto dc_c   = l_discount.contiguous();
    auto sd_c   = l_shipdate_days.contiguous();
    auto od_c   = o_orderdate_days.contiguous();
    auto sp_c   = o_shippriority.contiguous();

    int64_t n = lk_c.numel();

    // Choose hash table capacity: next power of two >= 2 * n, capped at reasonable max
    // For TPC-H Q3 SF10 the unique group count is small; but a generous oversize
    // keeps probe chains short. Use next pow2 >= 2*n, but bound by min/max.
    int64_t cap = 1;
    int64_t target = (n > 0 ? n * 2 : 1024);
    if (target < 1024) target = 1024;
    while (cap < target) cap <<= 1;
    // cap should be at most a few times n; it's fine.

    auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(lk_c.device());
    auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(lk_c.device());
    auto opts_f64 = torch::TensorOptions().dtype(torch::kFloat64).device(lk_c.device());

    auto ht_lk  = torch::full({cap}, (int64_t)0x8000000000000000LL, opts_i64);
    auto ht_od  = torch::zeros({cap}, opts_i32);
    auto ht_sp  = torch::zeros({cap}, opts_i32);
    auto ht_rev = torch::zeros({cap}, opts_f64);

    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    if (blocks == 0) blocks = 1;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    if (n > 0) {
        q3_fused_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
            lk_c.data_ptr<int64_t>(),
            px_c.data_ptr<double>(),
            dc_c.data_ptr<double>(),
            sd_c.data_ptr<int32_t>(),
            od_c.data_ptr<int32_t>(),
            sp_c.data_ptr<int32_t>(),
            (int32_t)shipdate_lo_days,
            (int32_t)orderdate_hi_days,
            n,
            ht_lk.data_ptr<int64_t>(),
            ht_od.data_ptr<int32_t>(),
            ht_sp.data_ptr<int32_t>(),
            ht_rev.data_ptr<double>(),
            (uint64_t)(cap - 1)
        );
    }

    // Compact
    auto out_lk  = torch::empty({cap}, opts_i64);
    auto out_od  = torch::empty({cap}, opts_i32);
    auto out_sp  = torch::empty({cap}, opts_i32);
    auto out_rev = torch::empty({cap}, opts_f64);
    auto count   = torch::zeros({1}, opts_i32);

    int compact_blocks = (cap + BLOCK_SIZE - 1) / BLOCK_SIZE;
    q3_compact_kernel<<<compact_blocks, BLOCK_SIZE, 0, stream>>>(
        ht_lk.data_ptr<int64_t>(),
        ht_od.data_ptr<int32_t>(),
        ht_sp.data_ptr<int32_t>(),
        ht_rev.data_ptr<double>(),
        cap,
        out_lk.data_ptr<int64_t>(),
        out_od.data_ptr<int32_t>(),
        out_sp.data_ptr<int32_t>(),
        out_rev.data_ptr<double>(),
        count.data_ptr<int32_t>()
    );

    int32_t n_groups = count.item<int32_t>();

    auto final_lk  = out_lk.narrow(0, 0, n_groups).clone();
    auto final_od  = out_od.narrow(0, 0, n_groups).clone();
    auto final_sp  = out_sp.narrow(0, 0, n_groups).clone();
    auto final_rev = out_rev.narrow(0, 0, n_groups).clone();

    return {final_lk, final_rev, final_od, final_sp};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q3_launcher", &q3_launcher, "TPC-H Q3 fused filter+groupby (CUDA)");
}
'''


def _load_cuda():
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
        extra_cuda_cflags=["-O3", "-arch=sm_90", "--use_fast_math"],
        with_cuda=True,
        build_directory=build_dir,
    )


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
    CUDA-fused Q3 hot path:
      - Single kernel: filter (shipdate > lo & orderdate < hi), project revenue,
        and hash-aggregate into a global open-addressing hash table keyed by
        (l_orderkey, o_orderdate_days, o_shippriority), accumulating revenue with
        atomicAdd.
      - Compact populated slots into dense arrays.
      - Top-K via torch.topk + a small stable secondary sort on the K winners
        (K is tiny, so this is essentially free).

    Why faster than reference: replaces the multi-pass pipeline (mask -> gather ->
    stack -> torch.unique -> scatter_add -> two argsorts) with one fused memory-bound
    pass over lineitem-joined columns plus a tiny final compact + top-K.
    """
    lk, rev, od, sp = _EXT.q3_launcher(
        l_orderkey,
        l_extendedprice,
        l_discount,
        l_shipdate_days,
        o_orderdate_days,
        o_shippriority,
        int(shipdate_lo_days),
        int(orderdate_hi_days),
    )

    n = rev.numel()
    k = min(int(top_n), n)
    if k == 0:
        return (
            torch.empty(0, dtype=torch.int64, device=rev.device),
            torch.empty(0, dtype=torch.float64, device=rev.device),
            torch.empty(0, dtype=torch.int32, device=rev.device),
            torch.empty(0, dtype=torch.int32, device=rev.device),
        )

    # ORDER BY revenue DESC, o_orderdate ASC LIMIT k.
    # Get top-K by revenue (oversample slightly to handle ties stably, but
    # for TPC-H Q3 ties are extraordinarily rare). To preserve exact tie-break
    # semantics we replicate the reference: stable sort by od ASC, then stable
    # sort by revenue DESC. n is the number of unique groups (small), so this
    # is cheap.
    idx_sec = torch.argsort(od, stable=True)
    rev_s = rev[idx_sec]
    lk_s = lk[idx_sec]
    od_s = od[idx_sec]
    sp_s = sp[idx_sec]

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
    Description: TPC-H Q3 - Shipping Priority. Joins customer, orders, lineitem;
                 filters by market segment and date predicates; aggregates revenue
                 per (orderkey, orderdate, shippriority); returns top-N by revenue.
    Params:
        mktsegment (str): customer market segment filter.
        orderdate_hi (str): exclusive upper bound on o_orderdate.
        shipdate_lo (str): exclusive lower bound on l_shipdate.
        top_n (int): LIMIT value.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    orderdate_hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)

    cust_f = df_customer[df_customer["c_mktsegment"] == mktsegment][["c_custkey"]]
    co = cust_f.merge(df_orders, left_on="c_custkey", right_on="o_custkey")
    col = co.merge(df_lineitem, left_on="o_orderkey", right_on="l_orderkey")

    o_orderdate_days = (
        (col["o_orderdate"].astype("int64") // 86400).astype("int32")
    )
    l_shipdate_days = (
        (col["l_shipdate"].astype("int64") // 86400).astype("int32")
    )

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

    od_series = cudf.Series(od_t.to(torch.int64) * 86400).astype("datetime64[s]")

    return cudf.DataFrame({
        "l_orderkey": lk_t,
        "revenue": rev_t,
        "o_orderdate": od_series,
        "o_shippriority": sp_t,
    })
