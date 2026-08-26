import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

# ---------------------------------------------------------------------------
# CUDA device code: fused scatter-add for (partkey, suppkey) grouped quantity
# sums, plus a final filter pass.
# ---------------------------------------------------------------------------
_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define BLOCK_SIZE 512

// ---------------------------------------------------------------------------
// Kernel 1: scatter-add l_quantity into per-group buckets.
//   group_id[i] is the group index for lineitem row i.
//   out_qty[group] accumulates sum(l_quantity) for that group.
// ---------------------------------------------------------------------------
__global__ void scatter_add_qty_kernel(
    const int64_t* __restrict__ group_id,
    const double*  __restrict__ l_quantity,
    double*        out_qty,
    int64_t        n_elements
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elements) return;
    double qty = l_quantity[idx];
    int64_t g   = group_id[idx];
    atomicAdd(&out_qty[g], qty);
}

// ---------------------------------------------------------------------------
// Kernel 2: for each partsupp row, check ps_availqty > 0.5 * sum_qty,
//   write 1/0 into a mask array.
// ---------------------------------------------------------------------------
__global__ void ps_filter_kernel(
    const int64_t* __restrict__ ps_group_id,
    const int64_t* __restrict__ ps_availqty,
    const double*  __restrict__ sum_qty,
    int8_t*        ps_mask,
    int64_t        n_ps
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_ps) return;
    int64_t g     = ps_group_id[idx];
    double  sq    = sum_qty[g];
    double  avail = (double)ps_availqty[idx];
    ps_mask[idx]  = (sq > 0.0 && avail > 0.5 * sq) ? 1 : 0;
}

// ---------------------------------------------------------------------------
// Kernel 3: check supplier suppkey against a boolean set.
//   supp_present[suppkey] == 1 means that suppkey is qualifying.
// ---------------------------------------------------------------------------
__global__ void supp_filter_kernel(
    const int64_t* __restrict__ s_suppkey,
    const int8_t*  __restrict__ supp_present,
    int8_t*        s_mask,
    int64_t        n_supp,
    int64_t        max_suppkey
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_supp) return;
    int64_t sk = s_suppkey[idx];
    s_mask[idx] = (sk >= 0 && sk <= max_suppkey && supp_present[sk]) ? 1 : 0;
}

// ---------------------------------------------------------------------------
// Launcher: builds group sums, filters PS rows, builds suppkey set,
//           filters suppliers. Returns row indices into supplier table.
// ---------------------------------------------------------------------------
torch::Tensor q20_launcher(
    // lineitem (already date-filtered)
    torch::Tensor li_group_id,   // int64, [N_li]
    torch::Tensor l_quantity,    // float64, [N_li]
    // partsupp (already part-filtered)
    torch::Tensor ps_group_id,   // int64, [N_ps]
    torch::Tensor ps_availqty,   // int64, [N_ps]
    // supplier (nation-filtered)
    torch::Tensor s_suppkey,     // int64, [N_s]
    torch::Tensor ps_suppkey,    // int64, [N_ps]  (for building suppkey set)
    int64_t       num_groups,
    int64_t       max_suppkey
) {
    // ensure CUDA contiguous
    li_group_id  = li_group_id.contiguous().cuda();
    l_quantity   = l_quantity.contiguous().cuda();
    ps_group_id  = ps_group_id.contiguous().cuda();
    ps_availqty  = ps_availqty.contiguous().cuda();
    s_suppkey    = s_suppkey.contiguous().cuda();
    ps_suppkey   = ps_suppkey.contiguous().cuda();

    int64_t N_li = li_group_id.numel();
    int64_t N_ps = ps_group_id.numel();
    int64_t N_s  = s_suppkey.numel();

    // --- Step 1: accumulate sum_qty per group ---
    auto sum_qty = torch::zeros({num_groups},
        torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCUDA));

    if (N_li > 0) {
        int blocks_li = (int)((N_li + BLOCK_SIZE - 1) / BLOCK_SIZE);
        scatter_add_qty_kernel<<<blocks_li, BLOCK_SIZE>>>(
            li_group_id.data_ptr<int64_t>(),
            l_quantity.data_ptr<double>(),
            sum_qty.data_ptr<double>(),
            N_li
        );
    }

    // --- Step 2: compute ps_mask ---
    auto ps_mask = torch::zeros({N_ps},
        torch::TensorOptions().dtype(torch::kInt8).device(torch::kCUDA));

    if (N_ps > 0) {
        int blocks_ps = (int)((N_ps + BLOCK_SIZE - 1) / BLOCK_SIZE);
        ps_filter_kernel<<<blocks_ps, BLOCK_SIZE>>>(
            ps_group_id.data_ptr<int64_t>(),
            ps_availqty.data_ptr<int64_t>(),
            sum_qty.data_ptr<double>(),
            ps_mask.data_ptr<int8_t>(),
            N_ps
        );
    }

    // --- Step 3: gather qualifying suppkeys from ps ---
    // ps_suppkey where ps_mask == 1
    auto mask_bool = ps_mask.to(torch::kBool);
    auto qual_suppkeys = ps_suppkey.masked_select(mask_bool);

    // --- Step 4: build presence table indexed by suppkey ---
    auto supp_present = torch::zeros({max_suppkey + 1},
        torch::TensorOptions().dtype(torch::kInt8).device(torch::kCUDA));
    if (qual_suppkeys.numel() > 0) {
        // clamp to valid range and scatter ones
        auto clamped = qual_suppkeys.clamp(0, max_suppkey);
        supp_present.scatter_(0, clamped, torch::ones_like(clamped, torch::kInt8));
    }

    // --- Step 5: filter suppliers ---
    auto s_mask = torch::zeros({N_s},
        torch::TensorOptions().dtype(torch::kInt8).device(torch::kCUDA));
    if (N_s > 0) {
        int blocks_s = (int)((N_s + BLOCK_SIZE - 1) / BLOCK_SIZE);
        supp_filter_kernel<<<blocks_s, BLOCK_SIZE>>>(
            s_suppkey.data_ptr<int64_t>(),
            supp_present.data_ptr<int8_t>(),
            s_mask.data_ptr<int8_t>(),
            N_s,
            max_suppkey
        );
    }

    // return indices
    return s_mask.to(torch::kBool).nonzero().squeeze(1);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q20_launcher", &q20_launcher,
          "TPC-H Q20 fused CUDA kernel (H100 sm_90)");
}
'''


def _load_cuda_ext():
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
    # lineitem (date-filtered)
    l_partkey: torch.Tensor,   # int64
    l_suppkey: torch.Tensor,   # int64
    l_quantity: torch.Tensor,  # float64
    # partsupp (part-filtered)
    ps_partkey: torch.Tensor,  # int64
    ps_suppkey: torch.Tensor,  # int64
    ps_availqty: torch.Tensor, # int64
    # supplier (nation-filtered)
    s_suppkey: torch.Tensor,   # int64
) -> torch.Tensor:
    """
    Fused CUDA pipeline:
      1. Build composite (partkey, suppkey) group IDs via torch.unique across
         both lineitem and partsupp pairs (single host-side call, result is int64).
      2. CUDA scatter-add l_quantity per group (one atomicAdd per element).
      3. CUDA filter partsupp rows: ps_availqty > 0.5 * sum_qty.
      4. Build suppkey presence bitmap on GPU.
      5. CUDA filter suppliers against bitmap.
    Returns indices into the supplier array.
    """
    # --- Build group IDs (host, torch.unique) ---
    ps_pair = torch.stack([ps_partkey, ps_suppkey], dim=1)   # [N_ps, 2]
    li_pair = torch.stack([l_partkey,  l_suppkey],  dim=1)   # [N_li, 2]

    all_pairs = torch.cat([ps_pair, li_pair], dim=0)           # [N_ps+N_li, 2]
    _unique_pairs, inverse = torch.unique(all_pairs, dim=0, return_inverse=True)

    N_ps = ps_pair.shape[0]
    N_li = li_pair.shape[0]
    num_groups = _unique_pairs.shape[0]

    ps_group_id = inverse[:N_ps].contiguous()   # int64
    li_group_id = inverse[N_ps:].contiguous()   # int64

    max_sk = int(s_suppkey.max().item()) if s_suppkey.numel() > 0 else 0
    # also consider ps_suppkey for the presence table upper bound
    if ps_suppkey.numel() > 0:
        ps_max = int(ps_suppkey.max().item())
        max_sk = max(max_sk, ps_max)

    selected_rows = _EXT.q20_launcher(
        li_group_id,
        l_quantity,
        ps_group_id,
        ps_availqty,
        s_suppkey,
        ps_suppkey,
        int(num_groups),
        int(max_sk),
    )
    return selected_rows


def run_query(
    tables: dict[str, cudf.DataFrame],
    name_prefix: str = "forest",
    nation_name: str = "CANADA",
    shipdate_lo: str = "1994-01-01",
    shipdate_hi: str = "1995-01-01",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT s_name, s_address
        FROM supplier, nation
        WHERE s_suppkey IN (
            SELECT ps_suppkey FROM partsupp
            WHERE ps_partkey IN (
                SELECT p_partkey FROM part WHERE p_name LIKE 'forest%')
            AND ps_availqty > (
                SELECT 0.5 * sum(l_quantity) FROM lineitem
                WHERE l_partkey = ps_partkey AND l_suppkey = ps_suppkey
                  AND l_shipdate >= DATE '1994-01-01'
                  AND l_shipdate < DATE '1995-01-01'))
          AND s_nationkey = n_nationkey AND n_name = 'CANADA'
        ORDER BY s_name;

    Description:
        TPC-H Q20 — finds suppliers in a specific nation whose parts exceed
        available-inventory thresholds vs. a date-range shipment aggregate.

        Hot path (CUDA, memory-bound):
        • cuDF handles string prefix filter (part), date filter (lineitem),
          nation join (supplier), and part join (partsupp) — small cuDF ops.
        • Group IDs for (partkey, suppkey) pairs are assigned via torch.unique
          on the GPU tensors.
        • A single fused CUDA pass does:
            - scatter-add l_quantity into per-group accumulators (one
              atomicAdd per lineitem row);
            - per-partsupp row check (ps_availqty > 0.5 * sum_qty);
            - suppkey presence bitmap construction;
            - supplier filter against the bitmap.
        This replaces the reference's 4-pass eager PyTorch pipeline with a
        3-kernel CUDA pipeline, reducing HBM traffic and Python overhead.

    Params:
        tables      : dict of cuDF DataFrames from TPC-H.
        name_prefix : prefix for p_name LIKE '<prefix>%'.
        nation_name : nation filter for suppliers.
        shipdate_lo : inclusive lower bound on l_shipdate (YYYY-MM-DD).
        shipdate_hi : exclusive upper bound on l_shipdate (YYYY-MM-DD).
    """
    df_supplier  = tables["supplier"]
    df_nation    = tables["nation"]
    df_partsupp  = tables["partsupp"]
    df_part      = tables["part"]
    df_lineitem  = tables["lineitem"]

    # --- Convert date bounds to epoch days ---
    lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # --- cuDF: filter part by p_name LIKE 'prefix%' ---
    part_mask = df_part["p_name"].str.startswith(name_prefix)
    filtered_part = df_part[part_mask][["p_partkey"]]

    # --- cuDF: filter partsupp by ps_partkey IN filtered_part ---
    filtered_partsupp = df_partsupp.merge(
        filtered_part, left_on="ps_partkey", right_on="p_partkey", how="inner"
    )[["ps_partkey", "ps_suppkey", "ps_availqty"]]

    # --- cuDF: filter lineitem by shipdate range ---
    l_days = (df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")
    li_mask = (l_days >= lo_days) & (l_days < hi_days)
    filtered_lineitem = df_lineitem[li_mask][["l_partkey", "l_suppkey", "l_quantity"]]

    # --- cuDF: filter supplier by nation ---
    nation_filtered = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supplier_in_nation = df_supplier.merge(
        nation_filtered, left_on="s_nationkey", right_on="n_nationkey", how="inner"
    ).reset_index(drop=True)

    # --- Tensorize ---
    l_partkey_t  = torch.as_tensor(filtered_lineitem["l_partkey"].to_cupy(),  dtype=torch.int64)
    l_suppkey_t  = torch.as_tensor(filtered_lineitem["l_suppkey"].to_cupy(),  dtype=torch.int64)
    l_quantity_t = torch.as_tensor(filtered_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)

    ps_partkey_t  = torch.as_tensor(filtered_partsupp["ps_partkey"].to_cupy(),  dtype=torch.int64)
    ps_suppkey_t  = torch.as_tensor(filtered_partsupp["ps_suppkey"].to_cupy(),  dtype=torch.int64)
    ps_availqty_t = torch.as_tensor(filtered_partsupp["ps_availqty"].to_cupy(), dtype=torch.int64)

    s_suppkey_t = torch.as_tensor(supplier_in_nation["s_suppkey"].to_cupy(), dtype=torch.int64)

    # --- CUDA hot path ---
    selected_rows_t = _query_core(
        l_partkey_t, l_suppkey_t, l_quantity_t,
        ps_partkey_t, ps_suppkey_t, ps_availqty_t,
        s_suppkey_t,
    )

    # --- Materialize result ---
    if selected_rows_t.numel() == 0:
        return cudf.DataFrame({"s_name": [], "s_address": []})

    idx_list = selected_rows_t.cpu().tolist()
    result = supplier_in_nation.iloc[idx_list][["s_name", "s_address"]]
    result = result.sort_values("s_name").reset_index(drop=True)
    return result
