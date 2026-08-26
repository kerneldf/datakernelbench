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

// Filter orders by date range, write o_orderkey -> o_custkey mapping into a hash table.
// Hash table: open addressing, linear probing. Keys are int64 orderkeys, values int64 custkeys.
// Empty slot sentinel: keys init to -1.
__global__ void build_orders_hash_kernel(
    const int64_t* __restrict__ o_orderkey,
    const int64_t* __restrict__ o_custkey,
    const int32_t* __restrict__ o_orderdate_days,
    int32_t date_lo,
    int32_t date_hi,
    int64_t n_orders,
    int64_t* __restrict__ ht_keys,
    int64_t* __restrict__ ht_vals,
    int64_t ht_size
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_orders) return;
    int32_t d = o_orderdate_days[idx];
    if (d < date_lo || d >= date_hi) return;
    int64_t key = o_orderkey[idx];
    int64_t val = o_custkey[idx];
    // Hash
    uint64_t h = (uint64_t)key;
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33;
    int64_t slot = (int64_t)(h % (uint64_t)ht_size);
    while (true) {
        int64_t prev = atomicCAS((unsigned long long*)&ht_keys[slot],
                                 (unsigned long long)-1LL,
                                 (unsigned long long)key);
        if (prev == -1LL) {
            ht_vals[slot] = val;
            return;
        }
        // collision; orderkeys unique so we shouldn't see same key, just probe
        slot++;
        if (slot >= ht_size) slot = 0;
    }
}

// Fused probe + filter + revenue accumulation by c_custkey.
// For each lineitem with l_returnflag == 'R' (encoded as flag_match==1):
//   probe orders hash by l_orderkey -> get o_custkey
//   atomicAdd revenue[o_custkey] += extendedprice * (1 - discount)
// Customer revenue array is dense over c_custkey range [custkey_min, custkey_max].
__global__ void probe_and_aggregate_kernel(
    const int64_t* __restrict__ l_orderkey,
    const double* __restrict__ l_extendedprice,
    const double* __restrict__ l_discount,
    const uint8_t* __restrict__ l_returnflag_match,  // 1 if 'R', else 0
    int64_t n_lineitem,
    const int64_t* __restrict__ ht_keys,
    const int64_t* __restrict__ ht_vals,
    int64_t ht_size,
    double* __restrict__ revenue_by_custkey,
    int64_t custkey_min,
    int64_t custkey_range
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_lineitem) return;
    if (l_returnflag_match[idx] == 0) return;
    int64_t key = l_orderkey[idx];
    uint64_t h = (uint64_t)key;
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33;
    int64_t slot = (int64_t)(h % (uint64_t)ht_size);
    // Probe
    int64_t custkey = -1;
    int64_t probes = 0;
    while (probes < ht_size) {
        int64_t k = ht_keys[slot];
        if (k == key) {
            custkey = ht_vals[slot];
            break;
        }
        if (k == -1LL) {
            return;  // not found (order didn't pass date filter)
        }
        slot++;
        if (slot >= ht_size) slot = 0;
        probes++;
    }
    if (custkey < 0) return;
    int64_t off = custkey - custkey_min;
    if (off < 0 || off >= custkey_range) return;
    double rev = l_extendedprice[idx] * (1.0 - l_discount[idx]);
    atomicAdd(&revenue_by_custkey[off], rev);
}

// Init hash table keys to -1
__global__ void init_ht_kernel(int64_t* ht_keys, int64_t ht_size) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < ht_size) ht_keys[idx] = -1LL;
}

void build_orders_hash(
    torch::Tensor o_orderkey,
    torch::Tensor o_custkey,
    torch::Tensor o_orderdate_days,
    int64_t date_lo,
    int64_t date_hi,
    torch::Tensor ht_keys,
    torch::Tensor ht_vals
) {
    TORCH_CHECK(o_orderkey.is_cuda());
    int64_t n = o_orderkey.numel();
    int64_t ht_size = ht_keys.numel();
    int blocks_init = (ht_size + BLOCK_SIZE - 1) / BLOCK_SIZE;
    init_ht_kernel<<<blocks_init, BLOCK_SIZE>>>(ht_keys.data_ptr<int64_t>(), ht_size);
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    build_orders_hash_kernel<<<blocks, BLOCK_SIZE>>>(
        o_orderkey.data_ptr<int64_t>(),
        o_custkey.data_ptr<int64_t>(),
        o_orderdate_days.data_ptr<int32_t>(),
        (int32_t)date_lo,
        (int32_t)date_hi,
        n,
        ht_keys.data_ptr<int64_t>(),
        ht_vals.data_ptr<int64_t>(),
        ht_size
    );
}

void probe_and_aggregate(
    torch::Tensor l_orderkey,
    torch::Tensor l_extendedprice,
    torch::Tensor l_discount,
    torch::Tensor l_returnflag_match,
    torch::Tensor ht_keys,
    torch::Tensor ht_vals,
    torch::Tensor revenue_by_custkey,
    int64_t custkey_min
) {
    TORCH_CHECK(l_orderkey.is_cuda());
    TORCH_CHECK(l_extendedprice.scalar_type() == torch::kFloat64);
    int64_t n = l_orderkey.numel();
    int64_t ht_size = ht_keys.numel();
    int64_t custkey_range = revenue_by_custkey.numel();
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    probe_and_aggregate_kernel<<<blocks, BLOCK_SIZE>>>(
        l_orderkey.data_ptr<int64_t>(),
        l_extendedprice.data_ptr<double>(),
        l_discount.data_ptr<double>(),
        l_returnflag_match.data_ptr<uint8_t>(),
        n,
        ht_keys.data_ptr<int64_t>(),
        ht_vals.data_ptr<int64_t>(),
        ht_size,
        revenue_by_custkey.data_ptr<double>(),
        custkey_min,
        custkey_range
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("build_orders_hash", &build_orders_hash, "Build orders hash table (filtered by date)");
    m.def("probe_and_aggregate", &probe_and_aggregate, "Probe orders HT and aggregate revenue by custkey");
}
'''


def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q10_cuda_")
    cu_path = os.path.join(tmpdir, "_q10_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q10_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90", "--use_fast_math"],
        with_cuda=True,
        build_directory=build_dir,
    )


_EXT = _load_cuda()


def run_query(
    tables: dict[str, cudf.DataFrame],
    orderdate_lo: str = "1993-10-01",
    orderdate_hi: str = "1994-01-01",
    returnflag_val: str = "R",
    top_n: int = 20,
) -> cudf.DataFrame:
    """
    SQL: TPC-H Q10 - Returned Item Reporting (top 20 customers by returned-revenue in a quarter).

    Description:
        Hot path runs in a single fused CUDA pipeline:
          1) build_orders_hash_kernel: filter orders by orderdate range, insert
             (o_orderkey -> o_custkey) into an open-addressing hash table on GPU.
          2) probe_and_aggregate_kernel: for each lineitem with l_returnflag=='R',
             probe the orders hash table to get c_custkey, compute revenue, and
             atomicAdd into a dense per-custkey revenue buffer.
        cuDF handles only: small string equality (l_returnflag), int32 day cast,
        the small final top-N descriptive joins (customer + nation), and result
        materialization. This avoids the two large hash joins (orders/lineitem
        and lineitem/customer) and the final unique+scatter_add of the reference,
        replacing them with two coalesced HBM passes -- memory-bound win on H100.

    Params:
        orderdate_lo (str): inclusive lower bound for o_orderdate.
        orderdate_hi (str): exclusive upper bound for o_orderdate.
        returnflag_val (str): lineitem return flag filter ('R').
        top_n (int): number of top customers to return.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]
    df_nation = tables["nation"]

    lo_days = int(pd.to_datetime(orderdate_lo).timestamp() // 86400)
    hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)

    # Orders: tensors
    o_orderkey = torch.as_tensor(df_orders["o_orderkey"].to_cupy(), dtype=torch.int64)
    o_custkey = torch.as_tensor(df_orders["o_custkey"].to_cupy(), dtype=torch.int64)
    o_days = torch.as_tensor(
        ((df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )

    n_orders = o_orderkey.numel()
    # Hash table size: ~2x filtered orders, but we don't know yet; use ~2x total filtered estimate.
    # Use 2x n_orders to be safe (load factor < 0.5). For SF10 orders=15M -> ht_size 30M * 16B = 480MB.
    # Better: estimate filtered count cheaply via cuDF for sizing.
    # ~3 months out of ~7 years -> ~3.6% of orders; but we'll use a smaller HT keyed on filtered count.
    # Quick estimate using torch:
    mask_orders = (o_days >= lo_days) & (o_days < hi_days)
    n_filtered_orders = int(mask_orders.sum().item())
    if n_filtered_orders == 0:
        # empty result
        return cudf.DataFrame({
            "c_custkey": cudf.Series([], dtype="int64"),
            "c_name": cudf.Series([], dtype="object"),
            "revenue": cudf.Series([], dtype="float64"),
            "c_acctbal": cudf.Series([], dtype="float64"),
            "n_name": cudf.Series([], dtype="object"),
            "c_address": cudf.Series([], dtype="object"),
            "c_phone": cudf.Series([], dtype="object"),
            "c_comment": cudf.Series([], dtype="object"),
        })

    ht_size = max(int(n_filtered_orders * 2) + 16, 64)
    # Round up to next power of 2 isn't required; modulo by ht_size is fine.

    ht_keys = torch.empty(ht_size, dtype=torch.int64, device="cuda")
    ht_vals = torch.empty(ht_size, dtype=torch.int64, device="cuda")

    _EXT.build_orders_hash(
        o_orderkey, o_custkey, o_days, lo_days, hi_days, ht_keys, ht_vals
    )

    # Lineitem tensors
    # Filter returnflag in cuDF (string equality is efficient there) -> boolean -> uint8
    rf_mask = (df_lineitem["l_returnflag"] == returnflag_val).astype("uint8")
    l_returnflag_match = torch.as_tensor(rf_mask.to_cupy(), dtype=torch.uint8)
    l_orderkey = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64)
    l_extendedprice = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_discount = torch.as_tensor(df_lineitem["l_discount"].to_cupy(), dtype=torch.float64)

    # Custkey range
    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    custkey_min = int(c_custkey_t.min().item())
    custkey_max = int(c_custkey_t.max().item())
    custkey_range = custkey_max - custkey_min + 1

    revenue_buf = torch.zeros(custkey_range, dtype=torch.float64, device="cuda")

    _EXT.probe_and_aggregate(
        l_orderkey,
        l_extendedprice,
        l_discount,
        l_returnflag_match,
        ht_keys,
        ht_vals,
        revenue_buf,
        custkey_min,
    )

    # Top-N from revenue_buf
    k = min(int(top_n), custkey_range)
    top_rev, top_idx = torch.topk(revenue_buf, k)
    # Filter out zeros (customers without revenue) -- topk may include them if k>nonzero count
    nonzero_mask = top_rev > 0
    top_rev = top_rev[nonzero_mask]
    top_idx = top_idx[nonzero_mask]
    top_keys = top_idx.to(torch.int64) + custkey_min

    if top_keys.numel() == 0:
        return cudf.DataFrame({
            "c_custkey": cudf.Series([], dtype="int64"),
            "c_name": cudf.Series([], dtype="object"),
            "revenue": cudf.Series([], dtype="float64"),
            "c_acctbal": cudf.Series([], dtype="float64"),
            "n_name": cudf.Series([], dtype="object"),
            "c_address": cudf.Series([], dtype="object"),
            "c_phone": cudf.Series([], dtype="object"),
            "c_comment": cudf.Series([], dtype="object"),
        })

    agg_df = cudf.DataFrame({
        "c_custkey": top_keys,
        "revenue": top_rev,
    })

    cust_cols = df_customer[["c_custkey", "c_name", "c_acctbal", "c_phone", "c_address", "c_comment", "c_nationkey"]]
    agg_df = agg_df.merge(cust_cols, on="c_custkey")
    agg_df = agg_df.merge(df_nation[["n_nationkey", "n_name"]], left_on="c_nationkey", right_on="n_nationkey")
    agg_df = agg_df.sort_values("revenue", ascending=False).head(int(top_n))

    result = cudf.DataFrame({
        "c_custkey": agg_df["c_custkey"].reset_index(drop=True),
        "c_name": agg_df["c_name"].reset_index(drop=True),
        "revenue": agg_df["revenue"].reset_index(drop=True),
        "c_acctbal": agg_df["c_acctbal"].reset_index(drop=True),
        "n_name": agg_df["n_name"].reset_index(drop=True),
        "c_address": agg_df["c_address"].reset_index(drop=True),
        "c_phone": agg_df["c_phone"].reset_index(drop=True),
        "c_comment": agg_df["c_comment"].reset_index(drop=True),
    })
    return result
