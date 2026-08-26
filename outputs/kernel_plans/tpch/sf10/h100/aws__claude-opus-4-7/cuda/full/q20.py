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

// Hash a (partkey, suppkey) pair into a 64-bit value
__device__ __forceinline__ uint64_t pack_key(int64_t p, int64_t s) {
    // Combine two int64 into a single 64-bit hash key.
    // Since partkey/suppkey fit in ~32 bits for TPC-H, use lower bits.
    uint64_t up = (uint64_t)p;
    uint64_t us = (uint64_t)s;
    return (up * 1469598103934665603ULL) ^ (us + 0x9E3779B97F4A7C15ULL + (up << 6) + (up >> 2));
}

__device__ __forceinline__ uint64_t hash64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

// Build hash table from partsupp (filtered) entries.
// Each slot stores: partkey, suppkey, accumulated quantity, ps_index
// We only need to find slots for partsupp keys; lineitem will probe and add.
__global__ void build_ps_table(
    const int64_t* __restrict__ ps_partkey,
    const int64_t* __restrict__ ps_suppkey,
    int64_t n_ps,
    int64_t table_size,
    int64_t* __restrict__ ht_partkey,
    int64_t* __restrict__ ht_suppkey,
    int32_t* __restrict__ ht_ps_idx
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_ps) return;
    int64_t pk = ps_partkey[idx];
    int64_t sk = ps_suppkey[idx];
    uint64_t h = hash64(pack_key(pk, sk));
    int64_t slot = (int64_t)(h % (uint64_t)table_size);
    while (true) {
        int64_t prev = atomicCAS((unsigned long long*)&ht_partkey[slot],
                                 (unsigned long long)(-1LL),
                                 (unsigned long long)pk);
        if (prev == -1LL) {
            ht_suppkey[slot] = sk;
            ht_ps_idx[slot] = (int32_t)idx;
            return;
        } else if (prev == pk && ht_suppkey[slot] == sk) {
            // duplicate (shouldn't happen for ps), still record
            ht_ps_idx[slot] = (int32_t)idx;
            return;
        }
        slot = (slot + 1) % table_size;
    }
}

// Probe with lineitem rows, adding quantity to matching ps slot.
__global__ void probe_lineitem(
    const int64_t* __restrict__ l_partkey,
    const int64_t* __restrict__ l_suppkey,
    const double* __restrict__ l_quantity,
    int64_t n_li,
    int64_t table_size,
    const int64_t* __restrict__ ht_partkey,
    const int64_t* __restrict__ ht_suppkey,
    const int32_t* __restrict__ ht_ps_idx,
    double* __restrict__ ps_sum_qty,
    int64_t n_ps
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_li) return;
    int64_t pk = l_partkey[idx];
    int64_t sk = l_suppkey[idx];
    double q = l_quantity[idx];
    uint64_t h = hash64(pack_key(pk, sk));
    int64_t slot = (int64_t)(h % (uint64_t)table_size);
    // Limit probes to avoid infinite loop on miss
    for (int64_t step = 0; step < table_size; step++) {
        int64_t cur_pk = ht_partkey[slot];
        if (cur_pk == -1LL) return;  // empty -> not present
        if (cur_pk == pk && ht_suppkey[slot] == sk) {
            int32_t ps_idx = ht_ps_idx[slot];
            atomicAdd(&ps_sum_qty[ps_idx], q);
            return;
        }
        slot = (slot + 1) % table_size;
    }
}

// For each partsupp row, check ps_availqty > 0.5 * sum_qty AND sum_qty > 0
// If qualifying, mark suppkey as qualifying in supplier-keyed bitmap.
// We instead output a list of qualifying ps_suppkey by writing 1 into a hash set keyed by suppkey.
// Simpler: write qualifying suppkeys into output array via flag.
__global__ void qualifying_ps(
    const int64_t* __restrict__ ps_suppkey,
    const int64_t* __restrict__ ps_availqty,
    const double* __restrict__ ps_sum_qty,
    int64_t n_ps,
    int64_t* __restrict__ out_suppkey,  // size n_ps, -1 if not qualifying
    int32_t* __restrict__ qual_count
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_ps) return;
    double sq = ps_sum_qty[idx];
    int64_t avail = ps_availqty[idx];
    if (sq > 0.0 && (double)avail > 0.5 * sq) {
        out_suppkey[idx] = ps_suppkey[idx];
        atomicAdd(qual_count, 1);
    } else {
        out_suppkey[idx] = -1;
    }
}

// Build a hash set of qualifying suppkeys
__global__ void build_supp_set(
    const int64_t* __restrict__ qual_suppkey,  // -1 sentinel for non-qualifying
    int64_t n,
    int64_t set_size,
    int64_t* __restrict__ supp_set
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    int64_t sk = qual_suppkey[idx];
    if (sk < 0) return;
    uint64_t h = hash64((uint64_t)sk);
    int64_t slot = (int64_t)(h % (uint64_t)set_size);
    while (true) {
        int64_t prev = atomicCAS((unsigned long long*)&supp_set[slot],
                                 (unsigned long long)(-1LL),
                                 (unsigned long long)sk);
        if (prev == -1LL || prev == sk) return;
        slot = (slot + 1) % set_size;
    }
}

// For each supplier, check membership in qualifying set; write row idx to output if matched.
__global__ void filter_suppliers(
    const int64_t* __restrict__ s_suppkey,
    const int64_t* __restrict__ s_row_idx,
    int64_t n_s,
    int64_t set_size,
    const int64_t* __restrict__ supp_set,
    int64_t* __restrict__ out_idx,
    int32_t* __restrict__ out_count
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_s) return;
    int64_t sk = s_suppkey[idx];
    uint64_t h = hash64((uint64_t)sk);
    int64_t slot = (int64_t)(h % (uint64_t)set_size);
    for (int64_t step = 0; step < set_size; step++) {
        int64_t cur = supp_set[slot];
        if (cur == -1LL) return;
        if (cur == sk) {
            int32_t pos = atomicAdd(out_count, 1);
            out_idx[pos] = s_row_idx[idx];
            return;
        }
        slot = (slot + 1) % set_size;
    }
}

torch::Tensor q20_launcher(
    torch::Tensor l_partkey,
    torch::Tensor l_suppkey,
    torch::Tensor l_quantity,
    torch::Tensor ps_partkey,
    torch::Tensor ps_suppkey,
    torch::Tensor ps_availqty,
    torch::Tensor s_suppkey,
    torch::Tensor s_row_idx
) {
    TORCH_CHECK(l_partkey.is_cuda());
    auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(l_partkey.device());
    auto opts_f64 = torch::TensorOptions().dtype(torch::kFloat64).device(l_partkey.device());
    auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(l_partkey.device());

    int64_t n_ps = ps_partkey.numel();
    int64_t n_li = l_partkey.numel();
    int64_t n_s = s_suppkey.numel();

    if (n_ps == 0 || n_s == 0) {
        return torch::empty({0}, opts_i64);
    }

    // Build hash table for partsupp pairs (load factor ~2x)
    int64_t ht_size = 1;
    while (ht_size < n_ps * 2) ht_size <<= 1;
    if (ht_size < 16) ht_size = 16;

    auto ht_partkey = torch::full({ht_size}, -1LL, opts_i64);
    auto ht_suppkey = torch::full({ht_size}, -1LL, opts_i64);
    auto ht_ps_idx = torch::full({ht_size}, -1, opts_i32);
    auto ps_sum_qty = torch::zeros({n_ps}, opts_f64);

    int blocks = (int)((n_ps + BLOCK_SIZE - 1) / BLOCK_SIZE);
    build_ps_table<<<blocks, BLOCK_SIZE>>>(
        ps_partkey.data_ptr<int64_t>(),
        ps_suppkey.data_ptr<int64_t>(),
        n_ps, ht_size,
        ht_partkey.data_ptr<int64_t>(),
        ht_suppkey.data_ptr<int64_t>(),
        ht_ps_idx.data_ptr<int32_t>()
    );

    if (n_li > 0) {
        int blocks_li = (int)((n_li + BLOCK_SIZE - 1) / BLOCK_SIZE);
        probe_lineitem<<<blocks_li, BLOCK_SIZE>>>(
            l_partkey.data_ptr<int64_t>(),
            l_suppkey.data_ptr<int64_t>(),
            l_quantity.data_ptr<double>(),
            n_li, ht_size,
            ht_partkey.data_ptr<int64_t>(),
            ht_suppkey.data_ptr<int64_t>(),
            ht_ps_idx.data_ptr<int32_t>(),
            ps_sum_qty.data_ptr<double>(),
            n_ps
        );
    }

    auto qual_suppkey = torch::full({n_ps}, -1LL, opts_i64);
    auto qual_count = torch::zeros({1}, opts_i32);
    qualifying_ps<<<blocks, BLOCK_SIZE>>>(
        ps_suppkey.data_ptr<int64_t>(),
        ps_availqty.data_ptr<int64_t>(),
        ps_sum_qty.data_ptr<double>(),
        n_ps,
        qual_suppkey.data_ptr<int64_t>(),
        qual_count.data_ptr<int32_t>()
    );

    // Build supp set
    int64_t set_size = 1;
    while (set_size < n_ps * 2) set_size <<= 1;
    if (set_size < 16) set_size = 16;
    auto supp_set = torch::full({set_size}, -1LL, opts_i64);
    build_supp_set<<<blocks, BLOCK_SIZE>>>(
        qual_suppkey.data_ptr<int64_t>(),
        n_ps, set_size,
        supp_set.data_ptr<int64_t>()
    );

    // Filter suppliers
    auto out_idx = torch::empty({n_s}, opts_i64);
    auto out_count = torch::zeros({1}, opts_i32);
    int blocks_s = (int)((n_s + BLOCK_SIZE - 1) / BLOCK_SIZE);
    filter_suppliers<<<blocks_s, BLOCK_SIZE>>>(
        s_suppkey.data_ptr<int64_t>(),
        s_row_idx.data_ptr<int64_t>(),
        n_s, set_size,
        supp_set.data_ptr<int64_t>(),
        out_idx.data_ptr<int64_t>(),
        out_count.data_ptr<int32_t>()
    );

    int32_t cnt = out_count.cpu().item<int32_t>();
    return out_idx.narrow(0, 0, cnt);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q20_launcher", &q20_launcher, "TPC-H Q20 hashed pipeline");
}
'''


def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q20_cuda_")
    cu_path = os.path.join(tmpdir, "_q20_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q20_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )


_EXT = _load_cuda()


def run_query(
    tables: dict,
    name_prefix: str = "forest",
    nation_name: str = "CANADA",
    shipdate_lo: str = "1994-01-01",
    shipdate_hi: str = "1995-01-01",
) -> cudf.DataFrame:
    """
    SQL: TPC-H Q20 — suppliers in `nation_name` with excess inventory of parts whose
         name starts with `name_prefix` during [shipdate_lo, shipdate_hi).

    Description:
        cuDF handles small-dimension joins and string filters (part name LIKE,
        nation filter, partsupp ⨝ part). The hot path runs in a single CUDA
        extension via three fused kernels: (1) build a hash table over filtered
        partsupp (partkey,suppkey)→ps_idx, (2) probe filtered lineitem and
        atomically accumulate quantities into ps_sum_qty, (3) test
        ps_availqty > 0.5*sum and build a hash set of qualifying suppkeys, then
        (4) gather supplier rows whose suppkey is in the set. This avoids the
        reference's torch.unique/scatter_add over a 2D pair tensor and the final
        torch.isin, replacing them with O(N) hashed probes.

    Params:
        name_prefix (str): prefix filter for p_name (LIKE '<prefix>%').
        nation_name (str): nation filter for supplier's nation.
        shipdate_lo (str): inclusive lower bound on l_shipdate.
        shipdate_hi (str): exclusive upper bound on l_shipdate.
    """
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]
    df_partsupp = tables["partsupp"]
    df_part = tables["part"]
    df_lineitem = tables["lineitem"]

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # cuDF small-dim work
    part_mask = df_part["p_name"].str.startswith(name_prefix)
    filtered_part = df_part[part_mask][["p_partkey"]]

    filtered_partsupp = df_partsupp.merge(
        filtered_part, left_on="ps_partkey", right_on="p_partkey", how="inner"
    )[["ps_partkey", "ps_suppkey", "ps_availqty"]]

    l_shipdate_days = (df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")
    li_mask = (l_shipdate_days >= shipdate_lo_days) & (l_shipdate_days < shipdate_hi_days)
    filtered_lineitem = df_lineitem[li_mask][["l_partkey", "l_suppkey", "l_quantity"]]

    nation_filtered = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supplier_in_nation = df_supplier.merge(
        nation_filtered, left_on="s_nationkey", right_on="n_nationkey", how="inner"
    ).reset_index(drop=True)

    n_supp = len(supplier_in_nation)
    if n_supp == 0 or len(filtered_partsupp) == 0:
        return supplier_in_nation.iloc[0:0][["s_name", "s_address"]].reset_index(drop=True)

    # To tensors
    l_partkey_t = torch.as_tensor(filtered_lineitem["l_partkey"].to_cupy(), dtype=torch.int64)
    l_suppkey_t = torch.as_tensor(filtered_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(filtered_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)

    ps_partkey_t = torch.as_tensor(filtered_partsupp["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_suppkey_t = torch.as_tensor(filtered_partsupp["ps_suppkey"].to_cupy(), dtype=torch.int64)
    ps_availqty_t = torch.as_tensor(filtered_partsupp["ps_availqty"].to_cupy(), dtype=torch.int64)

    s_suppkey_t = torch.as_tensor(supplier_in_nation["s_suppkey"].to_cupy(), dtype=torch.int64)
    s_row_idx_t = torch.arange(n_supp, dtype=torch.int64, device=s_suppkey_t.device)

    selected_idx_t = _EXT.q20_launcher(
        l_partkey_t.contiguous(),
        l_suppkey_t.contiguous(),
        l_quantity_t.contiguous(),
        ps_partkey_t.contiguous(),
        ps_suppkey_t.contiguous(),
        ps_availqty_t.contiguous(),
        s_suppkey_t.contiguous(),
        s_row_idx_t.contiguous(),
    )

    if selected_idx_t.numel() == 0:
        return supplier_in_nation.iloc[0:0][["s_name", "s_address"]].reset_index(drop=True)

    selected_idx_cudf = cudf.Series(selected_idx_t)
    result = supplier_in_nation.iloc[selected_idx_cudf.to_pandas().tolist()][["s_name", "s_address"]]
    result = result.sort_values("s_name").reset_index(drop=True)
    return result
