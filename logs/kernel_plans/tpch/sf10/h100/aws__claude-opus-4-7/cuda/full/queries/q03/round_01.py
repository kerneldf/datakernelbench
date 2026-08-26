import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define BLOCK_SIZE 256

// Fused filter + project + aggregate kernel for TPC-H Q3.
// After cuDF performs the joins (customer-orders-lineitem) and we already have
// joined columns, this kernel applies the date predicates, computes
// extendedprice * (1 - discount), and accumulates the revenue per row into
// a hash table keyed by (l_orderkey, o_orderdate, o_shippriority).
//
// We use an open-addressing hash table in global memory with linear probing,
// with double-precision atomic add for the revenue accumulator.

__device__ __forceinline__ uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x = x ^ (x >> 31);
    return x;
}

__device__ __forceinline__ uint64_t hash3(int64_t lk, int32_t od, int32_t sp) {
    uint64_t h = splitmix64((uint64_t)lk);
    h ^= splitmix64(((uint64_t)(uint32_t)od) | (((uint64_t)(uint32_t)sp) << 32));
    return h;
}

// EMPTY_KEY for orderkey slot; orderkey is positive in TPC-H so INT64_MIN is safe.
#define EMPTY_KEY ((int64_t)0x8000000000000000LL)

__global__ void q3_filter_agg_kernel(
    const int64_t* __restrict__ l_orderkey,
    const double*  __restrict__ l_extendedprice,
    const double*  __restrict__ l_discount,
    const int32_t* __restrict__ l_shipdate_days,
    const int32_t* __restrict__ o_orderdate_days,
    const int32_t* __restrict__ o_shippriority,
    int32_t shipdate_lo_days,
    int32_t orderdate_hi_days,
    int64_t n_rows,
    int64_t table_size,           // power of two
    int64_t* __restrict__ ht_lk,  // table_size, init EMPTY_KEY
    int32_t* __restrict__ ht_od,  // table_size
    int32_t* __restrict__ ht_sp,  // table_size
    double*  __restrict__ ht_rev  // table_size, init 0
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_rows) return;

    int32_t sd = l_shipdate_days[idx];
    int32_t od = o_orderdate_days[idx];
    if (!(sd > shipdate_lo_days)) return;
    if (!(od < orderdate_hi_days)) return;

    int64_t lk = l_orderkey[idx];
    int32_t sp = o_shippriority[idx];
    double  rev = l_extendedprice[idx] * (1.0 - l_discount[idx]);

    uint64_t mask = (uint64_t)table_size - 1ULL;
    uint64_t slot = hash3(lk, od, sp) & mask;

    // Linear probing insert / accumulate
    while (true) {
        int64_t cur = ht_lk[slot];
        if (cur == lk) {
            // Possibly same composite key; verify od and sp.
            int32_t cur_od = ht_od[slot];
            int32_t cur_sp = ht_sp[slot];
            if (cur_od == od && cur_sp == sp) {
                atomicAdd(&ht_rev[slot], rev);
                return;
            }
            // Collision on lk but different (od,sp); probe next.
        } else if (cur == EMPTY_KEY) {
            // Try to claim
            int64_t prev = atomicCAS(
                (unsigned long long*)&ht_lk[slot],
                (unsigned long long)EMPTY_KEY,
                (unsigned long long)lk
            );
            if (prev == EMPTY_KEY) {
                // We own this slot; write od, sp; then add rev.
                ht_od[slot] = od;
                ht_sp[slot] = sp;
                __threadfence();
                atomicAdd(&ht_rev[slot], rev);
                return;
            } else if (prev == lk) {
                // Another thread inserted same lk; check od, sp.
                // Spin until od, sp are written (they should be by inserter).
                // Read with volatile semantics via atomic loads.
                int32_t cur_od, cur_sp;
                // brief spin
                for (int t = 0; t < 1024; ++t) {
                    cur_od = ht_od[slot];
                    cur_sp = ht_sp[slot];
                    // od/sp can be any int; we can't easily detect "unwritten" sentinel.
                    // Use threadfence to ensure visibility.
                    __threadfence();
                    if (cur_od == od && cur_sp == sp) {
                        atomicAdd(&ht_rev[slot], rev);
                        return;
                    }
                    // If different (od,sp), just probe forward.
                    break;
                }
                if (cur_od == od && cur_sp == sp) {
                    atomicAdd(&ht_rev[slot], rev);
                    return;
                }
                // else fall through to probe next slot
            }
            // Slot taken by different lk; probe next.
        }
        slot = (slot + 1ULL) & mask;
    }
}

// Compact non-empty entries from the hash table into dense output arrays.
__global__ void q3_compact_kernel(
    const int64_t* __restrict__ ht_lk,
    const int32_t* __restrict__ ht_od,
    const int32_t* __restrict__ ht_sp,
    const double*  __restrict__ ht_rev,
    int64_t table_size,
    int64_t* __restrict__ out_lk,
    int32_t* __restrict__ out_od,
    int32_t* __restrict__ out_sp,
    double*  __restrict__ out_rev,
    int32_t* __restrict__ out_count
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= table_size) return;
    int64_t lk = ht_lk[idx];
    if (lk == EMPTY_KEY) return;
    int pos = atomicAdd(out_count, 1);
    out_lk[pos]  = lk;
    out_od[pos]  = ht_od[idx];
    out_sp[pos]  = ht_sp[idx];
    out_rev[pos] = ht_rev[idx];
}

std::vector<torch::Tensor> q3_filter_agg(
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

    l_orderkey = l_orderkey.contiguous();
    l_extendedprice = l_extendedprice.contiguous();
    l_discount = l_discount.contiguous();
    l_shipdate_days = l_shipdate_days.contiguous();
    o_orderdate_days = o_orderdate_days.contiguous();
    o_shippriority = o_shippriority.contiguous();

    int64_t n = l_orderkey.numel();

    // Hash table size: ~2x expected unique groups.
    // Selectivity of date filters is ~25% combined; with ~4 lineitems/order
    // we expect <= n/4 groups. Use 2x rounded up to power of two.
    int64_t expected = n / 2 + 1024;
    int64_t ts = 1;
    while (ts < expected * 2) ts <<= 1;
    if (ts < 1024) ts = 1024;

    auto i64_opts = torch::TensorOptions().dtype(torch::kInt64).device(l_orderkey.device());
    auto i32_opts = torch::TensorOptions().dtype(torch::kInt32).device(l_orderkey.device());
    auto f64_opts = torch::TensorOptions().dtype(torch::kFloat64).device(l_orderkey.device());

    auto ht_lk  = torch::full({ts}, (int64_t)EMPTY_KEY, i64_opts);
    auto ht_od  = torch::zeros({ts}, i32_opts);
    auto ht_sp  = torch::zeros({ts}, i32_opts);
    auto ht_rev = torch::zeros({ts}, f64_opts);

    if (n > 0) {
        int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
        q3_filter_agg_kernel<<<blocks, BLOCK_SIZE>>>(
            l_orderkey.data_ptr<int64_t>(),
            l_extendedprice.data_ptr<double>(),
            l_discount.data_ptr<double>(),
            l_shipdate_days.data_ptr<int32_t>(),
            o_orderdate_days.data_ptr<int32_t>(),
            o_shippriority.data_ptr<int32_t>(),
            (int32_t)shipdate_lo_days,
            (int32_t)orderdate_hi_days,
            n,
            ts,
            ht_lk.data_ptr<int64_t>(),
            ht_od.data_ptr<int32_t>(),
            ht_sp.data_ptr<int32_t>(),
            ht_rev.data_ptr<double>()
        );
    }

    // Compact
    auto out_lk  = torch::empty({ts}, i64_opts);
    auto out_od  = torch::empty({ts}, i32_opts);
    auto out_sp  = torch::empty({ts}, i32_opts);
    auto out_rev = torch::empty({ts}, f64_opts);
    auto out_cnt = torch::zeros({1}, i32_opts);

    {
        int blocks = (int)((ts + BLOCK_SIZE - 1) / BLOCK_SIZE);
        q3_compact_kernel<<<blocks, BLOCK_SIZE>>>(
            ht_lk.data_ptr<int64_t>(),
            ht_od.data_ptr<int32_t>(),
            ht_sp.data_ptr<int32_t>(),
            ht_rev.data_ptr<double>(),
            ts,
            out_lk.data_ptr<int64_t>(),
            out_od.data_ptr<int32_t>(),
            out_sp.data_ptr<int32_t>(),
            out_rev.data_ptr<double>(),
            out_cnt.data_ptr<int32_t>()
        );
    }

    int32_t cnt = out_cnt.item<int32_t>();
    out_lk  = out_lk.narrow(0, 0, cnt).contiguous();
    out_od  = out_od.narrow(0, 0, cnt).contiguous();
    out_sp  = out_sp.narrow(0, 0, cnt).contiguous();
    out_rev = out_rev.narrow(0, 0, cnt).contiguous();

    return {out_lk, out_rev, out_od, out_sp};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q3_filter_agg", &q3_filter_agg, "TPC-H Q3 fused filter + groupby (CUDA)");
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
        TPC-H Q3 - Shipping Priority. cuDF performs the customer/orders/lineitem
        joins. A single fused CUDA kernel then runs the date filters, computes
        revenue = l_extendedprice * (1 - l_discount), and aggregates by
        (l_orderkey, o_orderdate, o_shippriority) directly into an open-
        addressing GPU hash table (linear probing, double atomicAdd for the
        revenue). A second compact kernel materializes dense group columns.
        The final ORDER BY / LIMIT runs on the (small) compacted groups using
        torch sorts. This replaces the reference's torch.unique + scatter_add
        chain (multi-pass, large temporaries) with one HBM read of the joined
        rows, so the memory-bound hot path executes in a single kernel.

    Params:
        mktsegment (str): customer market segment filter.
        orderdate_hi (str): exclusive upper bound on o_orderdate.
        shipdate_lo (str): exclusive lower bound on l_shipdate.
        top_n (int): LIMIT value.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    # Literal normalization: string dates -> epoch-day ints
    orderdate_hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)

    # Filter customers by mktsegment (cuDF)
    cust_f = df_customer[df_customer["c_mktsegment"] == mktsegment][["c_custkey"]]

    # Pre-filter orders by orderdate before the big lineitem join to shrink it.
    od_int = (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")
    orders_mask = od_int < orderdate_hi_days
    orders_f = df_orders[orders_mask][["o_orderkey", "o_custkey", "o_orderdate", "o_shippriority"]]

    # Join customer -> orders
    co = cust_f.merge(orders_f, left_on="c_custkey", right_on="o_custkey")
    co = co[["o_orderkey", "o_orderdate", "o_shippriority"]]

    # Pre-filter lineitem by shipdate to reduce the join size.
    sd_int = (df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")
    li_mask = sd_int > shipdate_lo_days
    li_f = df_lineitem[li_mask][["l_orderkey", "l_extendedprice", "l_discount", "l_shipdate"]]

    # Join (customer, orders) -> lineitem
    col = co.merge(li_f, left_on="o_orderkey", right_on="l_orderkey")

    n_rows = len(col)
    if n_rows == 0:
        return cudf.DataFrame({
            "l_orderkey": cudf.Series([], dtype="int64"),
            "revenue": cudf.Series([], dtype="float64"),
            "o_orderdate": cudf.Series([], dtype="datetime64[s]"),
            "o_shippriority": cudf.Series([], dtype="int32"),
        })

    # Date columns -> int32 epoch-day tensors
    o_orderdate_days = (col["o_orderdate"].astype("int64") // 86400).astype("int32")
    l_shipdate_days = (col["l_shipdate"].astype("int64") // 86400).astype("int32")

    t_lk    = torch.as_tensor(col["l_orderkey"].to_cupy(), dtype=torch.int64)
    t_price = torch.as_tensor(col["l_extendedprice"].to_cupy(), dtype=torch.float64)
    t_disc  = torch.as_tensor(col["l_discount"].to_cupy(), dtype=torch.float64)
    t_sd    = torch.as_tensor(l_shipdate_days.to_cupy(), dtype=torch.int32)
    t_od    = torch.as_tensor(o_orderdate_days.to_cupy(), dtype=torch.int32)
    t_sp    = torch.as_tensor(col["o_shippriority"].to_cupy(), dtype=torch.int32)

    # Fused filter + groupby on GPU
    out_lk, out_rev, out_od, out_sp = _EXT.q3_filter_agg(
        t_lk, t_price, t_disc, t_sd, t_od, t_sp,
        int(shipdate_lo_days), int(orderdate_hi_days),
    )

    n_groups = out_lk.numel()
    if n_groups == 0:
        return cudf.DataFrame({
            "l_orderkey": cudf.Series([], dtype="int64"),
            "revenue": cudf.Series([], dtype="float64"),
            "o_orderdate": cudf.Series([], dtype="datetime64[s]"),
            "o_shippriority": cudf.Series([], dtype="int32"),
        })

    k = min(int(top_n), n_groups)

    # ORDER BY revenue DESC, o_orderdate ASC, LIMIT k
    # Stable sort by secondary key first, then by primary.
    idx_sec = torch.argsort(out_od, stable=True)
    rev_s = out_rev[idx_sec]
    lk_s = out_lk[idx_sec]
    od_s = out_od[idx_sec]
    sp_s = out_sp[idx_sec]

    idx_pri = torch.argsort(rev_s, descending=True, stable=True)
    rev_sorted = rev_s[idx_pri][:k]
    lk_sorted  = lk_s[idx_pri][:k]
    od_sorted  = od_s[idx_pri][:k]
    sp_sorted  = sp_s[idx_pri][:k]

    od_series = cudf.Series(od_sorted.to(torch.int64) * 86400).astype("datetime64[s]")

    return cudf.DataFrame({
        "l_orderkey": lk_sorted,
        "revenue": rev_sorted,
        "o_orderdate": od_series,
        "o_shippriority": sp_sorted,
    })
