import os
import tempfile

import cudf
import pandas as pd
import torch
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cstdint>

#define BLOCK_SIZE 256

// Better 64-bit hash function to combine partkey and suppkey
__device__ __forceinline__ unsigned long long hash_combine(unsigned long long partkey, unsigned long long suppkey) {
    // Use splitmix64-like hash for better distribution
    unsigned long long x = partkey + 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x = x ^ (x >> 31);
    
    unsigned long long y = suppkey + 0x9e3779b97f4a7c15ULL;
    y = (y ^ (y >> 30)) * 0xbf58476d1ce4e5b9ULL;
    y = (y ^ (y >> 27)) * 0x94d049bb133111ebULL;
    y = y ^ (y >> 31);
    
    return x ^ (y << 1);
}

// Build a hash table (key -> sum of quantities) from the filtered lineitem.
__global__ void build_hash_kernel(
    const int64_t* __restrict__ partkey_in,
    const int64_t* __restrict__ suppkey_in,
    const double* __restrict__ qty_in,
    unsigned long long* __restrict__ hash_keys,
    double* __restrict__ hash_sums,
    int64_t n,
    unsigned long long mask) {
    int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    unsigned long long pk = (unsigned long long)partkey_in[i];
    unsigned long long sk = (unsigned long long)suppkey_in[i];
    double qty = qty_in[i];

    unsigned long long key = hash_combine(pk, sk);
    unsigned long long idx = key & mask;

    // Linear probing with atomicCAS for insert / atomicAdd for accumulate
    for (int attempt = 0; attempt < 8; ++attempt) {
        unsigned long long expected = 0ULL;
        unsigned long long found = atomicCAS(&hash_keys[idx], expected, key);
        if (found == expected) {
            // slot was empty – we inserted the key, initialise sum
            hash_sums[idx] = qty;
            break;
        } else if (found == key) {
            // key already present – accumulate quantity
            atomicAdd(&hash_sums[idx], qty);
            break;
        } else {
            // collision – probe next slot
            idx = (idx + 1ULL) & mask;
        }
    }
}

// For each partsupp row, look up the sum of quantities for its (partkey,suppkey)
__global__ void lookup_filter_kernel(
    const int64_t* __restrict__ ps_partkey,
    const int64_t* __restrict__ ps_suppkey,
    const int64_t* __restrict__ ps_availqty,
    const unsigned long long* __restrict__ hash_keys,
    const double* __restrict__ hash_sums,
    int64_t* __restrict__ out_suppkeys,
    int64_t n_ps,
    unsigned long long mask) {
    int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_ps) {
        out_suppkeys[i] = -1LL;
        return;
    }

    unsigned long long pk = (unsigned long long)ps_partkey[i];
    unsigned long long sk = (unsigned long long)ps_suppkey[i];
    double avail = (double)ps_availqty[i];

    unsigned long long key = hash_combine(pk, sk);
    unsigned long long idx = key & mask;

    double sum_qty = 0.0;
    bool found = false;
    
    // Probe the hash table - match the same number of attempts as insertion
    for (int attempt = 0; attempt < 8; ++attempt) {
        unsigned long long k = hash_keys[idx];
        if (k == 0ULL) {
            break;
        } else if (k == key) {
            sum_qty = hash_sums[idx];
            found = true;
            break;
        }
        idx = (idx + 1ULL) & mask;
    }

    // Match reference logic: ps_availqty > 0.5 * sum_qty AND sum_qty > 0
    if (found && sum_qty > 0.0 && avail > 0.5 * sum_qty) {
        out_suppkeys[i] = (int64_t)sk;
    } else {
        out_suppkeys[i] = -1LL;
    }
}

// Wrapper exposed to Python
torch::Tensor q20_process(
    torch::Tensor l_partkey,
    torch::Tensor l_suppkey,
    torch::Tensor l_quantity,
    torch::Tensor ps_partkey,
    torch::Tensor ps_suppkey,
    torch::Tensor ps_availqty) {

    TORCH_CHECK(l_partkey.is_cuda());
    TORCH_CHECK(l_suppkey.is_cuda());
    TORCH_CHECK(l_quantity.is_cuda());
    TORCH_CHECK(ps_partkey.is_cuda());
    TORCH_CHECK(ps_suppkey.is_cuda());
    TORCH_CHECK(ps_availqty.is_cuda());

    // make sure data is contiguous
    l_partkey = l_partkey.contiguous();
    l_suppkey = l_suppkey.contiguous();
    l_quantity = l_quantity.contiguous();
    ps_partkey = ps_partkey.contiguous();
    ps_suppkey = ps_suppkey.contiguous();
    ps_availqty = ps_availqty.contiguous();

    int64_t n_line = l_partkey.size(0);
    int64_t n_ps   = ps_partkey.size(0);

    // Use a much larger table: at least 4x the number of unique keys expected
    // Use 2^22 = 4M entries minimum, or 8x n_line if larger
    unsigned long long size = 1ULL << 22;  // 4M entries
    while (size < (unsigned long long)n_line * 8ULL) size <<= 1;
    unsigned long long mask = size - 1ULL;

    // allocate hash table (key + sum)
    auto hash_keys = torch::empty({static_cast<int64_t>(size)}, torch::kUInt64).cuda();
    auto hash_sums = torch::empty({static_cast<int64_t>(size)}, torch::kFloat64).cuda();
    hash_keys.zero_();
    hash_sums.zero_();

    // ---------- build hash table ----------
    int blocks = (n_line + BLOCK_SIZE - 1) / BLOCK_SIZE;
    build_hash_kernel<<<blocks, BLOCK_SIZE>>>(
        l_partkey.data_ptr<int64_t>(),
        l_suppkey.data_ptr<int64_t>(),
        l_quantity.data_ptr<double>(),
        (unsigned long long*)hash_keys.data_ptr<uint64_t>(),
        hash_sums.data_ptr<double>(),
        n_line,
        mask);
    cudaDeviceSynchronize();

    // ---------- lookup & filter ----------
    auto out_suppkeys = torch::full({n_ps}, -1LL, torch::kInt64).cuda();

    blocks = (n_ps + BLOCK_SIZE - 1) / BLOCK_SIZE;
    lookup_filter_kernel<<<blocks, BLOCK_SIZE>>>(
        ps_partkey.data_ptr<int64_t>(),
        ps_suppkey.data_ptr<int64_t>(),
        ps_availqty.data_ptr<int64_t>(),
        (unsigned long long*)hash_keys.data_ptr<uint64_t>(),
        hash_sums.data_ptr<double>(),
        out_suppkeys.data_ptr<int64_t>(),
        n_ps,
        mask);
    cudaDeviceSynchronize();

    // keep only qualifying suppkeys (sentinel != -1)
    auto mask_tensor = torch::ne(out_suppkeys, -1LL);
    auto qual_suppkeys = out_suppkeys.index({mask_tensor});

    return qual_suppkeys;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q20_process", &q20_process,
          "TPC-H Q20: find qualifying supplier keys using a GPU hash table");
}
'''


def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q20_cuda_")
    cu_path = os.path.join(tmpdir, "_kernels.cu")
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


def _process_q20(
    l_partkey: torch.Tensor,
    l_suppkey: torch.Tensor,
    l_quantity: torch.Tensor,
    ps_partkey: torch.Tensor,
    ps_suppkey: torch.Tensor,
    ps_availqty: torch.Tensor,
) -> torch.Tensor:
    """Drive the CUDA kernels: build hash table, filter partsupp, return qualifying suppkeys."""
    l_partkey = l_partkey.cuda()
    l_suppkey = l_suppkey.cuda()
    l_quantity = l_quantity.cuda()
    ps_partkey = ps_partkey.cuda()
    ps_suppkey = ps_suppkey.cuda()
    ps_availqty = ps_availqty.cuda()
    return _EXT.q20_process(
        l_partkey, l_suppkey, l_quantity,
        ps_partkey, ps_suppkey, ps_availqty,
    )


def run_query(
    tables: dict[str, cudf.DataFrame],
    name_prefix: str = "forest",
    nation_name: str = "CANADA",
    shipdate_lo: str = "1994-01-01",
    shipdate_hi: str = "1995-01-01",
) -> cudf.DataFrame:
    """
    SQL (TPC-H Q20):
        SELECT s_name, s_address
        FROM supplier, nation
        WHERE s_suppkey IN (
            SELECT ps_suppkey
            FROM partsupp
            WHERE ps_partkey IN (SELECT p_partkey FROM part WHERE p_name LIKE 'forest%')
              AND ps_availqty > (SELECT 0.5 * sum(l_quantity) FROM lineitem
                                 WHERE l_partkey = ps_partkey
                                   AND l_suppkey = ps_suppkey
                                   AND l_shipdate >= DATE '1994-01-01'
                                   AND l_shipdate <  DATE '1995-01-01')
        )
          AND s_nationkey = n_nationkey
          AND n_name = 'CANADA'
        ORDER BY s_name;

    Description:
        - cuDF handles string filtering (part name prefix), joins (part->partsupp, supplier->nation)
          and date-range filtering on lineitem.
        - The heavy aggregation (sum of l_quantity per (partkey,suppkey) and the subsequent
          partsupp filter) is offloaded to a hand-written CUDA kernel that builds a
          GPU hash table in a single pass, then scans the filtered partsupp rows.
        - The unique supplier keys are computed on the Python side with torch.unique.
        - The resulting unique supplier keys are used to mask the supplier table,
          yielding the final result set which is sorted by s_name.

    Parameters
    ----------
    tables : dict[str, cudf.DataFrame]
        Input tables (customer, lineitem, nation, orders, part, partsupp, region, supplier).
    name_prefix : str, optional
        Prefix for p_name (default 'forest').
    nation_name : str, optional
        Nation name for supplier (default 'CANADA').
    shipdate_lo : str, optional
        Lower bound (inclusive) for l_shipdate as ISO string (default '1994-01-01').
    shipdate_hi : str, optional
        Upper bound (exclusive) for l_shipdate as ISO string (default '1995-01-01').

    Returns
    -------
    cudf.DataFrame
        Columns: s_name, s_address, sorted by s_name.
    """
    # -----------------------------------------------------------------
    # cuDF side: filtering and joins
    # -----------------------------------------------------------------
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]
    df_partsupp = tables["partsupp"]
    df_part = tables["part"]
    df_lineitem = tables["lineitem"]

    # Convert date bounds to integer epoch days (int32) – matches reference
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # 1) part rows with name starting with `name_prefix`
    part_mask = df_part["p_name"].str.startswith(name_prefix)
    filtered_part = df_part[part_mask][["p_partkey"]]

    # 2) partsupp rows whose ps_partkey is in the filtered part set
    filtered_partsupp = df_partsupp.merge(
        filtered_part, left_on="ps_partkey", right_on="p_partkey", how="inner"
    )[["ps_partkey", "ps_suppkey", "ps_availqty"]]

    # 3) lineitem rows with shipdate in the given range
    l_shipdate_days = (df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")
    li_mask = (l_shipdate_days >= shipdate_lo_days) & (l_shipdate_days < shipdate_hi_days)
    filtered_lineitem = df_lineitem[li_mask][["l_partkey", "l_suppkey", "l_quantity"]]

    # 4) suppliers whose nation is the requested one
    nation_filtered = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supplier_in_nation = df_supplier.merge(
        nation_filtered, left_on="s_nationkey", right_on="n_nationkey", how="inner"
    ).reset_index(drop=True)

    # -----------------------------------------------------------------
    # Convert filtered columns to GPU tensors (float64 for quantities)
    # -----------------------------------------------------------------
    l_partkey_t = torch.as_tensor(
        filtered_lineitem["l_partkey"].to_cupy(), dtype=torch.int64
    )
    l_suppkey_t = torch.as_tensor(
        filtered_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64
    )
    l_quantity_t = torch.as_tensor(
        filtered_lineitem["l_quantity"].to_cupy(), dtype=torch.float64
    )

    ps_partkey_t = torch.as_tensor(
        filtered_partsupp["ps_partkey"].to_cupy(), dtype=torch.int64
    )
    ps_suppkey_t = torch.as_tensor(
        filtered_partsupp["ps_suppkey"].to_cupy(), dtype=torch.int64
    )
    ps_availqty_t = torch.as_tensor(
        filtered_partsupp["ps_availqty"].to_cupy(), dtype=torch.int64
    )

    # -----------------------------------------------------------------
    # CUDA hot path: hash-table aggregation + partsupp filter
    # Returns qualifying (possibly duplicate) suppkeys
    # -----------------------------------------------------------------
    qual_suppkeys = _process_q20(
        l_partkey_t,
        l_suppkey_t,
        l_quantity_t,
        ps_partkey_t,
        ps_suppkey_t,
        ps_availqty_t,
    )

    # Compute unique supplier keys on GPU
    unique_qual_supp = torch.unique(qual_suppkeys)

    # -----------------------------------------------------------------
    # Supplier filtering using the qualifying suppkeys
    # -----------------------------------------------------------------
    # Bring supplier suppkeys to GPU
    s_suppkey_t = torch.as_tensor(
        supplier_in_nation["s_suppkey"].to_cupy(), dtype=torch.int64
    ).cuda()

    # Boolean mask: which supplier rows have a suppkey in the qualifying set
    supp_mask = torch.isin(s_suppkey_t, unique_qual_supp)  # both on GPU

    # Move mask to CPU for cuDF boolean indexing
    supp_mask_cpu = supp_mask.cpu().numpy()
    mask_series = cudf.Series(supp_mask_cpu)

    # Apply mask, keep only needed columns, sort by s_name
    result = supplier_in_nation[mask_series][["s_name", "s_address"]]
    result = result.sort_values("s_name").reset_index(drop=True)

    return result
