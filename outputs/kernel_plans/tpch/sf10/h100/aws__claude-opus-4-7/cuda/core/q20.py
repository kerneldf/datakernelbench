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

// Hash table with open addressing (linear probing).
// Key = (partkey << 32) | (suppkey & 0xffffffff) packed into int64.
// Empty slot sentinel: key == -1 (we assume positive keys).

__device__ __forceinline__ uint64_t _hash64(uint64_t x) {
    // splitmix64
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

// Step 1: insert ps (partkey, suppkey) keys into hash table.
// Each ps row gets a unique slot. We store the key and the row index (to be able to
// retrieve ps_availqty and ps_suppkey later, although we'll write back per-slot).
__global__ void insert_ps_kernel(
    const int64_t* __restrict__ ps_partkey,
    const int64_t* __restrict__ ps_suppkey,
    int64_t* __restrict__ ht_keys,
    int32_t* __restrict__ ht_ps_idx,
    int64_t n_ps,
    int64_t ht_size,
    uint64_t ht_mask
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_ps) return;
    int64_t pk = ps_partkey[idx];
    int64_t sk = ps_suppkey[idx];
    uint64_t key = ((uint64_t)pk << 32) | ((uint64_t)sk & 0xffffffffULL);
    // Avoid using -1 as a real key (won't happen for positive partkeys/suppkeys).
    uint64_t h = _hash64(key) & ht_mask;
    while (true) {
        int64_t cur = ht_keys[h];
        if (cur == (int64_t)key) {
            // Already there (shouldn't occur if (partkey, suppkey) is unique in partsupp,
            // but handle anyway: keep first index).
            return;
        }
        if (cur == -1) {
            int64_t prev = atomicCAS((unsigned long long*)&ht_keys[h],
                                     (unsigned long long)(int64_t)-1,
                                     (unsigned long long)(int64_t)key);
            if (prev == -1) {
                ht_ps_idx[h] = (int32_t)idx;
                return;
            }
            if (prev == (int64_t)key) {
                return;
            }
        }
        h = (h + 1) & ht_mask;
    }
}

// Step 2: For each lineitem row, probe hash table; if found, atomicAdd quantity to slot.
__global__ void probe_li_kernel(
    const int64_t* __restrict__ l_partkey,
    const int64_t* __restrict__ l_suppkey,
    const double*  __restrict__ l_quantity,
    const int64_t* __restrict__ ht_keys,
    double* __restrict__ ht_sum,
    int64_t n_li,
    uint64_t ht_mask
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_li) return;
    int64_t pk = l_partkey[idx];
    int64_t sk = l_suppkey[idx];
    uint64_t key = ((uint64_t)pk << 32) | ((uint64_t)sk & 0xffffffffULL);
    double q = l_quantity[idx];
    uint64_t h = _hash64(key) & ht_mask;
    // Bounded probe; for safety break after ht_size attempts (mask+1).
    uint64_t limit = ht_mask + 1ULL;
    for (uint64_t step = 0; step < limit; ++step) {
        int64_t cur = ht_keys[h];
        if (cur == (int64_t)key) {
            atomicAdd(&ht_sum[h], q);
            return;
        }
        if (cur == -1) {
            return;
        }
        h = (h + 1) & ht_mask;
    }
}

// Step 3: For each ps row index, look up its slot's sum and emit qualifying suppkeys
// into an output buffer (with atomic counter), if availqty > 0.5 * sum and sum > 0.
__global__ void check_ps_kernel(
    const int64_t* __restrict__ ps_partkey,
    const int64_t* __restrict__ ps_suppkey,
    const int64_t* __restrict__ ps_availqty,
    const int64_t* __restrict__ ht_keys,
    const double*  __restrict__ ht_sum,
    int64_t* __restrict__ out_suppkeys,
    int32_t* __restrict__ out_count,
    int64_t n_ps,
    uint64_t ht_mask
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_ps) return;
    int64_t pk = ps_partkey[idx];
    int64_t sk = ps_suppkey[idx];
    uint64_t key = ((uint64_t)pk << 32) | ((uint64_t)sk & 0xffffffffULL);
    uint64_t h = _hash64(key) & ht_mask;
    double s = 0.0;
    uint64_t limit = ht_mask + 1ULL;
    for (uint64_t step = 0; step < limit; ++step) {
        int64_t cur = ht_keys[h];
        if (cur == (int64_t)key) {
            s = ht_sum[h];
            break;
        }
        if (cur == -1) {
            return; // not found, but we just inserted so this shouldn't happen
        }
        h = (h + 1) & ht_mask;
    }
    if (s > 0.0) {
        double avail = (double)ps_availqty[idx];
        if (avail > 0.5 * s) {
            int32_t pos = atomicAdd(out_count, 1);
            out_suppkeys[pos] = sk;
        }
    }
}

// Step 4: For each supplier, check membership in qualifying suppkey set (via second hash table).
__global__ void build_supp_set_kernel(
    const int64_t* __restrict__ qual_suppkeys,
    int64_t* __restrict__ supp_ht,
    int32_t n_qual,
    uint64_t supp_ht_mask
) {
    int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_qual) return;
    int64_t sk = qual_suppkeys[idx];
    uint64_t h = _hash64((uint64_t)sk) & supp_ht_mask;
    uint64_t limit = supp_ht_mask + 1ULL;
    for (uint64_t step = 0; step < limit; ++step) {
        int64_t cur = supp_ht[h];
        if (cur == sk) return; // dup
        if (cur == -1) {
            int64_t prev = atomicCAS((unsigned long long*)&supp_ht[h],
                                     (unsigned long long)(int64_t)-1,
                                     (unsigned long long)sk);
            if (prev == -1) return;
            if (prev == sk) return;
        }
        h = (h + 1) & supp_ht_mask;
    }
}

__global__ void filter_supp_kernel(
    const int64_t* __restrict__ s_suppkey,
    const int64_t* __restrict__ s_row_idx,
    const int64_t* __restrict__ supp_ht,
    int64_t* __restrict__ out_idx,
    int32_t* __restrict__ out_count,
    int64_t n_supp,
    uint64_t supp_ht_mask
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_supp) return;
    int64_t sk = s_suppkey[idx];
    uint64_t h = _hash64((uint64_t)sk) & supp_ht_mask;
    uint64_t limit = supp_ht_mask + 1ULL;
    for (uint64_t step = 0; step < limit; ++step) {
        int64_t cur = supp_ht[h];
        if (cur == sk) {
            int32_t pos = atomicAdd(out_count, 1);
            out_idx[pos] = s_row_idx[idx];
            return;
        }
        if (cur == -1) return;
        h = (h + 1) & supp_ht_mask;
    }
}

static int64_t next_pow2(int64_t x) {
    int64_t p = 1;
    while (p < x) p <<= 1;
    return p;
}

torch::Tensor q20_launcher(
    torch::Tensor l_partkey, torch::Tensor l_suppkey, torch::Tensor l_quantity,
    torch::Tensor ps_partkey, torch::Tensor ps_suppkey, torch::Tensor ps_availqty,
    torch::Tensor s_suppkey, torch::Tensor s_row_idx
) {
    auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(l_partkey.device());
    auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(l_partkey.device());
    auto opts_f64 = torch::TensorOptions().dtype(torch::kFloat64).device(l_partkey.device());

    int64_t n_ps = ps_partkey.numel();
    int64_t n_li = l_partkey.numel();
    int64_t n_supp = s_suppkey.numel();

    if (n_ps == 0 || n_supp == 0) {
        return torch::empty({0}, opts_i64);
    }

    // Hash table size: ~2x n_ps, power of 2.
    int64_t ht_size = next_pow2(n_ps * 2);
    if (ht_size < 16) ht_size = 16;
    uint64_t ht_mask = (uint64_t)(ht_size - 1);

    auto ht_keys = torch::full({ht_size}, -1, opts_i64);
    auto ht_ps_idx = torch::full({ht_size}, -1, opts_i32);
    auto ht_sum = torch::zeros({ht_size}, opts_f64);

    int blocks_ps = (int)((n_ps + BLOCK_SIZE - 1) / BLOCK_SIZE);
    int blocks_li = (int)((n_li + BLOCK_SIZE - 1) / BLOCK_SIZE);

    insert_ps_kernel<<<blocks_ps, BLOCK_SIZE>>>(
        ps_partkey.data_ptr<int64_t>(),
        ps_suppkey.data_ptr<int64_t>(),
        ht_keys.data_ptr<int64_t>(),
        ht_ps_idx.data_ptr<int32_t>(),
        n_ps, ht_size, ht_mask
    );

    if (n_li > 0) {
        probe_li_kernel<<<blocks_li, BLOCK_SIZE>>>(
            l_partkey.data_ptr<int64_t>(),
            l_suppkey.data_ptr<int64_t>(),
            l_quantity.data_ptr<double>(),
            ht_keys.data_ptr<int64_t>(),
            ht_sum.data_ptr<double>(),
            n_li, ht_mask
        );
    }

    auto qual_suppkeys = torch::empty({n_ps}, opts_i64);
    auto qual_count = torch::zeros({1}, opts_i32);

    check_ps_kernel<<<blocks_ps, BLOCK_SIZE>>>(
        ps_partkey.data_ptr<int64_t>(),
        ps_suppkey.data_ptr<int64_t>(),
        ps_availqty.data_ptr<int64_t>(),
        ht_keys.data_ptr<int64_t>(),
        ht_sum.data_ptr<double>(),
        qual_suppkeys.data_ptr<int64_t>(),
        qual_count.data_ptr<int32_t>(),
        n_ps, ht_mask
    );

    int32_t n_qual = qual_count.item<int32_t>();
    if (n_qual == 0) {
        return torch::empty({0}, opts_i64);
    }

    int64_t supp_ht_size = next_pow2((int64_t)n_qual * 2);
    if (supp_ht_size < 16) supp_ht_size = 16;
    uint64_t supp_ht_mask = (uint64_t)(supp_ht_size - 1);

    auto supp_ht = torch::full({supp_ht_size}, -1, opts_i64);
    int blocks_qual = (int)((n_qual + BLOCK_SIZE - 1) / BLOCK_SIZE);
    build_supp_set_kernel<<<blocks_qual, BLOCK_SIZE>>>(
        qual_suppkeys.data_ptr<int64_t>(),
        supp_ht.data_ptr<int64_t>(),
        n_qual, supp_ht_mask
    );

    auto out_idx = torch::empty({n_supp}, opts_i64);
    auto out_count = torch::zeros({1}, opts_i32);
    int blocks_supp = (int)((n_supp + BLOCK_SIZE - 1) / BLOCK_SIZE);
    filter_supp_kernel<<<blocks_supp, BLOCK_SIZE>>>(
        s_suppkey.data_ptr<int64_t>(),
        s_row_idx.data_ptr<int64_t>(),
        supp_ht.data_ptr<int64_t>(),
        out_idx.data_ptr<int64_t>(),
        out_count.data_ptr<int32_t>(),
        n_supp, supp_ht_mask
    );

    int32_t n_out = out_count.item<int32_t>();
    return out_idx.narrow(0, 0, n_out).clone();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q20_launcher", &q20_launcher, "TPC-H Q20 hash-join (CUDA)");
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
        extra_cuda_cflags=["-O3", "-arch=sm_90", "--use_fast_math"],
        with_cuda=True,
        build_directory=build_dir,
    )


_EXT = _load_cuda()


def _query_core(
    l_partkey: torch.Tensor,
    l_suppkey: torch.Tensor,
    l_quantity: torch.Tensor,
    ps_partkey: torch.Tensor,
    ps_suppkey: torch.Tensor,
    ps_availqty: torch.Tensor,
    s_suppkey: torch.Tensor,
    s_row_idx: torch.Tensor,
) -> torch.Tensor:
    """
    CUDA hash-join hot path for TPC-H Q20.

    Replaces the reference's torch.unique + scatter_add + isin pipeline (which builds
    huge intermediate group-id tables) with three fused CUDA kernels operating on a
    single open-addressing hash table keyed on packed (partkey, suppkey):
      1) insert_ps: insert each partsupp (pk,sk) into the hash table
      2) probe_li : probe lineitem and atomicAdd quantity into the matched slot
      3) check_ps : check ps_availqty > 0.5 * sum and emit qualifying suppkeys
    Then a small second hash table de-duplicates qualifying suppkeys and is probed
    by suppliers to produce the final row indices. All steps are memory-bound 1D
    coalesced scans with at most one global atomic per row, far cheaper than
    sort-based torch.unique on a 2D pair of length (Nps + Nli).
    """
    # Ensure contiguous, on CUDA, correct dtype.
    def _prep_i64(t: torch.Tensor) -> torch.Tensor:
        if not t.is_cuda:
            t = t.cuda()
        if t.dtype != torch.int64:
            t = t.to(torch.int64)
        return t.contiguous()

    def _prep_f64(t: torch.Tensor) -> torch.Tensor:
        if not t.is_cuda:
            t = t.cuda()
        if t.dtype != torch.float64:
            t = t.to(torch.float64)
        return t.contiguous()

    l_partkey = _prep_i64(l_partkey)
    l_suppkey = _prep_i64(l_suppkey)
    l_quantity = _prep_f64(l_quantity)
    ps_partkey = _prep_i64(ps_partkey)
    ps_suppkey = _prep_i64(ps_suppkey)
    ps_availqty = _prep_i64(ps_availqty)
    s_suppkey = _prep_i64(s_suppkey)
    s_row_idx = _prep_i64(s_row_idx)

    return _EXT.q20_launcher(
        l_partkey, l_suppkey, l_quantity,
        ps_partkey, ps_suppkey, ps_availqty,
        s_suppkey, s_row_idx,
    )


def run_query(
    tables: dict[str, cudf.DataFrame],
    name_prefix: str = "forest",
    nation_name: str = "CANADA",
    shipdate_lo: str = "1994-01-01",
    shipdate_hi: str = "1995-01-01",
) -> cudf.DataFrame:
    """
    SQL: SELECT s_name, s_address FROM supplier, nation WHERE s_suppkey IN (
            SELECT ps_suppkey FROM partsupp WHERE ps_partkey IN (
                SELECT p_partkey FROM part WHERE p_name LIKE 'forest%')
            AND ps_availqty > (SELECT 0.5 * sum(l_quantity) FROM lineitem
                               WHERE l_partkey = ps_partkey AND l_suppkey = ps_suppkey
                               AND l_shipdate >= DATE '1994-01-01'
                               AND l_shipdate <  DATE '1995-01-01'))
          AND s_nationkey = n_nationkey AND n_name = 'CANADA'
          ORDER BY s_name;
    Description: TPC-H Q20 — finds suppliers in a specific nation who have excess inventory
                 of parts whose name starts with a given prefix during a date range.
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

    # Convert date parameters to epoch days (int32)
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # --- Filter part by p_name LIKE 'prefix%' ---
    part_mask = df_part["p_name"].str.startswith(name_prefix)
    filtered_part = df_part[part_mask][["p_partkey"]]

    # --- Filter partsupp by ps_partkey IN filtered_part ---
    filtered_partsupp = df_partsupp.merge(
        filtered_part, left_on="ps_partkey", right_on="p_partkey", how="inner"
    )[["ps_partkey", "ps_suppkey", "ps_availqty"]]

    # --- Filter lineitem by shipdate range ---
    l_shipdate_days = (df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")
    li_mask = (l_shipdate_days >= shipdate_lo_days) & (l_shipdate_days < shipdate_hi_days)
    filtered_lineitem = df_lineitem[li_mask][["l_partkey", "l_suppkey", "l_quantity"]]

    # --- Filter supplier by nation = CANADA ---
    nation_filtered = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supplier_in_nation = df_supplier.merge(
        nation_filtered, left_on="s_nationkey", right_on="n_nationkey", how="inner"
    ).reset_index(drop=True)

    # Add a row index column so we can recover s_name / s_address by tensor index
    supplier_in_nation = supplier_in_nation.reset_index(drop=True)
    s_row_idx_series = cudf.Series(cudf.core.column.arange(0, len(supplier_in_nation), dtype="int64")) if False else cudf.Series(range(len(supplier_in_nation))).astype("int64")

    # Convert tensors
    l_partkey_t = torch.as_tensor(filtered_lineitem["l_partkey"].to_cupy(), dtype=torch.int64)
    l_suppkey_t = torch.as_tensor(filtered_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(filtered_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)

    ps_partkey_t = torch.as_tensor(filtered_partsupp["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_suppkey_t = torch.as_tensor(filtered_partsupp["ps_suppkey"].to_cupy(), dtype=torch.int64)
    ps_availqty_t = torch.as_tensor(filtered_partsupp["ps_availqty"].to_cupy(), dtype=torch.int64)

    s_suppkey_t = torch.as_tensor(supplier_in_nation["s_suppkey"].to_cupy(), dtype=torch.int64)
    s_row_idx_t = torch.as_tensor(s_row_idx_series.to_cupy(), dtype=torch.int64)

    selected_idx_t = _query_core(
        l_partkey_t, l_suppkey_t, l_quantity_t,
        ps_partkey_t, ps_suppkey_t, ps_availqty_t,
        s_suppkey_t, s_row_idx_t,
    )

    # Materialize result via gather on cuDF side
    selected_idx_cudf = cudf.Series(selected_idx_t)
    result = supplier_in_nation.iloc[selected_idx_cudf.to_pandas().tolist()][["s_name", "s_address"]]
    result = result.sort_values("s_name").reset_index(drop=True)
    return result
