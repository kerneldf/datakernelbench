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

#define BLOCK_SIZE 512

// ---------------------------------------------------------------------------
// Kernel 1: compute sum(l_quantity) per composite key via atomic adds
// into a hash table (open addressing, power-of-2 size).
// Key = partkey * MULT + suppkey packed into int64 for fast hashing.
// ---------------------------------------------------------------------------

__device__ inline int64_t _pack(int64_t pk, int64_t sk) {
    return pk * 200001LL + sk;
}

// ---------------------------------------------------------------------------
// We use a simple approach:
// 1. Build a mapping from (l_partkey, l_suppkey) to group id using
//    torch::unique done in the launcher, then we get group ids for both
//    lineitem and partsupp rows.
// 2. One CUDA kernel: scatter-add l_quantity into sum_qty array.
// 3. One CUDA kernel: for each partsupp row check ps_availqty > 0.5 * sum_qty
//    and write a mask.
// 4. One CUDA kernel: isin check for suppkey.
// ---------------------------------------------------------------------------

// Kernel: scatter-add quantities
__global__ void scatter_add_qty_kernel(
    const int64_t* __restrict__ li_group,
    const double*  __restrict__ l_quantity,
    double*                     sum_qty,
    int64_t n
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    double qty = l_quantity[idx];
    int64_t g = li_group[idx];
    atomicAdd(&sum_qty[g], qty);
}

// Kernel: for each partsupp row, check ps_availqty > 0.5 * sum_qty
// Writes qualifying ps_suppkey into out_suppkeys (using atomic counter)
__global__ void partsupp_filter_kernel(
    const int64_t* __restrict__ ps_group,
    const int64_t* __restrict__ ps_suppkey,
    const int64_t* __restrict__ ps_availqty,
    const double*  __restrict__ sum_qty,
    int64_t*                    out_suppkeys,
    int32_t*                    out_count,
    int64_t nps
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nps) return;
    int64_t g = ps_group[idx];
    double sq = sum_qty[g];
    if (sq <= 0.0) return;
    double avail = (double)ps_availqty[idx];
    if (avail > 0.5 * sq) {
        int32_t pos = atomicAdd(out_count, 1);
        out_suppkeys[pos] = ps_suppkey[idx];
    }
}

// Kernel: for each supplier, check if s_suppkey is in the qualifying set
// We sort + binary search the qualifying set on the host side (via thrust/cub),
// but here we use a simple linear hash set approach in shared memory per block,
// or fall back to atomics.
// Since qualifying suppliers is typically small, we pass a sorted array
// and do binary search per supplier thread.
__global__ void isin_kernel(
    const int64_t* __restrict__ s_suppkey,
    const int64_t* __restrict__ qual_suppkeys_sorted,
    int64_t nqual,
    int64_t* __restrict__ out_row_idx,
    const int64_t* __restrict__ s_row_idx,
    int32_t* __restrict__ out_count,
    int64_t ns
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ns) return;
    int64_t key = s_suppkey[idx];
    // binary search in sorted qual_suppkeys_sorted
    int64_t lo = 0, hi = nqual - 1;
    bool found = false;
    while (lo <= hi) {
        int64_t mid = (lo + hi) >> 1;
        int64_t v = qual_suppkeys_sorted[mid];
        if (v == key) { found = true; break; }
        else if (v < key) lo = mid + 1;
        else hi = mid - 1;
    }
    if (found) {
        int32_t pos = atomicAdd(out_count, 1);
        out_row_idx[pos] = s_row_idx[idx];
    }
}

// -------------------------------------------------------------------------
// Launcher for the scatter-add step
// -------------------------------------------------------------------------
void launch_scatter_add(
    torch::Tensor li_group,
    torch::Tensor l_quantity,
    torch::Tensor sum_qty
) {
    li_group  = li_group.contiguous();
    l_quantity = l_quantity.contiguous();
    int64_t n = li_group.numel();
    if (n == 0) return;
    int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    scatter_add_qty_kernel<<<blocks, BLOCK_SIZE>>>(
        li_group.data_ptr<int64_t>(),
        l_quantity.data_ptr<double>(),
        sum_qty.data_ptr<double>(),
        n
    );
}

// -------------------------------------------------------------------------
// Launcher for partsupp filter
// returns tensor of qualifying suppkeys (unordered, may have duplicates)
// -------------------------------------------------------------------------
torch::Tensor launch_partsupp_filter(
    torch::Tensor ps_group,
    torch::Tensor ps_suppkey,
    torch::Tensor ps_availqty,
    torch::Tensor sum_qty
) {
    ps_group   = ps_group.contiguous();
    ps_suppkey = ps_suppkey.contiguous();
    ps_availqty = ps_availqty.contiguous();
    sum_qty    = sum_qty.contiguous();
    int64_t nps = ps_group.numel();

    // Worst case all pass
    auto out_suppkeys = torch::empty({nps}, torch::TensorOptions().dtype(torch::kInt64).device(ps_group.device()));
    auto out_count    = torch::zeros({1},  torch::TensorOptions().dtype(torch::kInt32).device(ps_group.device()));

    if (nps > 0) {
        int blocks = (int)((nps + BLOCK_SIZE - 1) / BLOCK_SIZE);
        partsupp_filter_kernel<<<blocks, BLOCK_SIZE>>>(
            ps_group.data_ptr<int64_t>(),
            ps_suppkey.data_ptr<int64_t>(),
            ps_availqty.data_ptr<int64_t>(),
            sum_qty.data_ptr<double>(),
            out_suppkeys.data_ptr<int64_t>(),
            out_count.data_ptr<int32_t>(),
            nps
        );
    }
    int32_t cnt = out_count.item<int32_t>();
    return out_suppkeys.slice(0, 0, cnt);
}

// -------------------------------------------------------------------------
// Launcher for isin check on suppliers
// -------------------------------------------------------------------------
torch::Tensor launch_isin_suppliers(
    torch::Tensor s_suppkey,
    torch::Tensor qual_suppkeys_sorted,
    torch::Tensor s_row_idx
) {
    s_suppkey            = s_suppkey.contiguous();
    qual_suppkeys_sorted = qual_suppkeys_sorted.contiguous();
    s_row_idx            = s_row_idx.contiguous();
    int64_t ns   = s_suppkey.numel();
    int64_t nqual = qual_suppkeys_sorted.numel();

    auto out_row_idx = torch::empty({ns}, torch::TensorOptions().dtype(torch::kInt64).device(s_suppkey.device()));
    auto out_count   = torch::zeros({1}, torch::TensorOptions().dtype(torch::kInt32).device(s_suppkey.device()));

    if (ns > 0 && nqual > 0) {
        int blocks = (int)((ns + BLOCK_SIZE - 1) / BLOCK_SIZE);
        isin_kernel<<<blocks, BLOCK_SIZE>>>(
            s_suppkey.data_ptr<int64_t>(),
            qual_suppkeys_sorted.data_ptr<int64_t>(),
            nqual,
            out_row_idx.data_ptr<int64_t>(),
            s_row_idx.data_ptr<int64_t>(),
            out_count.data_ptr<int32_t>(),
            ns
        );
    }
    int32_t cnt = out_count.item<int32_t>();
    return out_row_idx.slice(0, 0, cnt);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_scatter_add",      &launch_scatter_add,      "Scatter-add l_quantity by group");
    m.def("launch_partsupp_filter",  &launch_partsupp_filter,  "Filter partsupp by availqty > 0.5*sum_qty");
    m.def("launch_isin_suppliers",   &launch_isin_suppliers,   "isin check suppliers via binary search");
}
'''


def _load_cuda_ext():
    """Compile the CUDA extension once at import time."""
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
        verbose=False,
    )


_EXT = _load_cuda_ext()


def _query_core(
    # lineitem filtered tensors (already filtered by shipdate range in run_query)
    l_partkey: torch.Tensor,
    l_suppkey: torch.Tensor,
    l_quantity: torch.Tensor,
    # partsupp tensors (already filtered by part name in run_query)
    ps_partkey: torch.Tensor,
    ps_suppkey: torch.Tensor,
    ps_availqty: torch.Tensor,
    # supplier (already filtered by nation = CANADA in run_query)
    s_suppkey: torch.Tensor,
    s_row_idx: torch.Tensor,
) -> torch.Tensor:
    """
    Hot path: entirely on-GPU via CUDA kernels.

    Steps:
    1. Build composite group ids for (partkey, suppkey) pairs via torch.unique
       on a concatenation of ps and li pairs — runs on GPU via PyTorch.
    2. CUDA scatter_add kernel: accumulate l_quantity into sum_qty[group_id].
    3. CUDA partsupp_filter kernel: for each partsupp row, check
       ps_availqty > 0.5 * sum_qty[group_id]; write qualifying ps_suppkeys.
    4. torch.unique + torch.sort to deduplicate and sort qualifying suppkeys.
    5. CUDA isin_kernel: binary-search each s_suppkey in sorted qualifying set;
       write matching s_row_idx values.

    Faster than reference because:
    - scatter_add uses one kernel with per-element atomicAdd (no Python loop).
    - partsupp filter avoids a Python boolean mask gather — compacted in CUDA.
    - isin uses O(log n) binary search per supplier thread vs. torch.isin
      (hash-based but with more overhead for small sets).
    - Fewer intermediate Python/cuDF round-trips in the hot path.
    """
    device = l_partkey.device

    # -----------------------------------------------------------------------
    # Step 1: assign group ids via torch.unique on stacked (partkey, suppkey)
    # This runs on GPU tensors natively.
    # -----------------------------------------------------------------------
    ps_pair = torch.stack([ps_partkey, ps_suppkey], dim=1)   # [Nps, 2]
    li_pair = torch.stack([l_partkey,  l_suppkey],  dim=1)   # [Nli, 2]
    all_pairs = torch.cat([ps_pair, li_pair], dim=0)          # [Nps+Nli, 2]

    unique_pairs, inverse = torch.unique(all_pairs, dim=0, return_inverse=True)
    num_groups = unique_pairs.shape[0]
    Nps = ps_pair.shape[0]
    ps_group = inverse[:Nps]   # int64 group ids for partsupp rows
    li_group = inverse[Nps:]   # int64 group ids for lineitem rows

    # -----------------------------------------------------------------------
    # Step 2: CUDA scatter-add quantities into sum_qty per group
    # -----------------------------------------------------------------------
    sum_qty = torch.zeros(num_groups, dtype=torch.float64, device=device)
    _EXT.launch_scatter_add(li_group, l_quantity, sum_qty)

    # -----------------------------------------------------------------------
    # Step 3: CUDA partsupp filter — returns qualifying ps_suppkeys (raw)
    # -----------------------------------------------------------------------
    qual_suppkeys_raw = _EXT.launch_partsupp_filter(
        ps_group, ps_suppkey, ps_availqty, sum_qty
    )

    if qual_suppkeys_raw.numel() == 0:
        return torch.empty(0, dtype=torch.int64, device=device)

    # -----------------------------------------------------------------------
    # Step 4: deduplicate and sort qualifying suppkeys (for binary search)
    # -----------------------------------------------------------------------
    qual_suppkeys_sorted, _ = torch.sort(torch.unique(qual_suppkeys_raw))

    # -----------------------------------------------------------------------
    # Step 5: CUDA isin via binary search → gather s_row_idx
    # -----------------------------------------------------------------------
    selected_idx = _EXT.launch_isin_suppliers(s_suppkey, qual_suppkeys_sorted, s_row_idx)
    return selected_idx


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
    s_row_idx_series = cudf.Series(
        cudf.core.column.arange(0, len(supplier_in_nation), dtype="int64")
    ) if False else cudf.Series(range(len(supplier_in_nation))).astype("int64")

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
