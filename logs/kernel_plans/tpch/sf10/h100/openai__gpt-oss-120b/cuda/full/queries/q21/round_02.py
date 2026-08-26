"""
Optimized CUDA implementation for TPC‑H Q21.

SQL: TPC‑H Q21 - Suppliers Who Kept Orders Waiting.
Description:
  - cuDF handles relational preprocessing (joins, distinct aggregations, small
    dictionary work).
  - The hot path (filter → per‑order lookup → per‑supplier count) is fused into a
    single CUDA kernel (`q21_kernel`).  The kernel:
        * binary‑searches the per‑order aggregates (sorted by orderkey),
        * evaluates the EXISTS / NOT‑EXISTS predicates,
        * atomically increments a per‑supplier counter.
    This eliminates multiple cuDF passes and the Python‑level `searchsorted`
    + `scatter_add` sequence, reducing HBM traffic and latency.
Parameters:
  nation_name (str): nation filter (default "SAUDI ARABIA").
  orderstatus (str): order status filter (default "F").
Returns:
  cudf.DataFrame with columns ["s_name", "numwait"] sorted by `numwait` desc,
  then `s_name` asc, limited to the top 100 rows.
"""

import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

# --------------------------------------------------------------------------- #
# CUDA source – embedded as a string and compiled at import time.
# --------------------------------------------------------------------------- #
_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 1024

extern "C" __global__
void q21_kernel(
    const int64_t* __restrict__ orderkey,       // l1.l_orderkey
    const int32_t* __restrict__ supp_id,       // supplier index (or -1)
    const uint8_t* __restrict__ is_late,       // bool flag (0/1)
    const int64_t* __restrict__ agg_orderkey,  // distinct orderkeys (sorted)
    const int32_t* __restrict__ agg_distinct,  // distinct suppliers per order
    const int32_t* __restrict__ agg_late_dist, // distinct late suppliers per order
    const int64_t n_rows,                      // number of l1 rows
    const int64_t agg_len,                     // length of aggregated arrays
    int64_t* __restrict__ out_counts)          // per‑supplier counters
{
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_rows) return;

    int32_t sid = supp_id[idx];
    if (sid < 0) return;                 // supplier not in selected nation
    if (!is_late[idx]) return;           // l1 must be late

    int64_t key = orderkey[idx];

    // ---- binary search in agg_orderkey (sorted) ----
    int64_t lo = 0, hi = agg_len;
    while (lo < hi) {
        int64_t mid = (lo + hi) >> 1;
        int64_t val = agg_orderkey[mid];
        if (val < key)
            lo = mid + 1;
        else
            hi = mid;
    }
    int64_t pos = lo; // key always present after the joins above

    int32_t distinct = agg_distinct[pos];
    int32_t late_dist = agg_late_dist[pos];

    bool exists_other = (distinct >= 2);
    bool not_exists_other_late = (late_dist <= 1); // only possibly this row is late

    if (exists_other && not_exists_other_late) {
        // atomicAdd for int64 – cast to unsigned long long as required by CUDA
        atomicAdd((unsigned long long*)&out_counts[sid], 1ULL);
    }
}

// ------------------------------------------------------------------------- //
// Launcher: prepares tensors, launches kernel, returns per‑supplier counts.
// ------------------------------------------------------------------------- //
torch::Tensor q21_launcher(
    torch::Tensor orderkey,      // int64
    torch::Tensor supp_id,       // int32
    torch::Tensor is_late,       // uint8 (bool)
    torch::Tensor agg_orderkey,  // int64, sorted
    torch::Tensor agg_distinct,  // int32
    torch::Tensor agg_late_dist, // int32
    int64_t num_suppliers)
{
    TORCH_CHECK(orderkey.is_cuda(),       "orderkey must be CUDA tensor");
    TORCH_CHECK(supp_id.is_cuda(),        "supp_id must be CUDA tensor");
    TORCH_CHECK(is_late.is_cuda(),        "is_late must be CUDA tensor");
    TORCH_CHECK(agg_orderkey.is_cuda(),   "agg_orderkey must be CUDA tensor");
    TORCH_CHECK(agg_distinct.is_cuda(),   "agg_distinct must be CUDA tensor");
    TORCH_CHECK(agg_late_dist.is_cuda(),  "agg_late_dist must be CUDA tensor");

    orderkey      = orderkey.contiguous();
    supp_id       = supp_id.contiguous();
    is_late       = is_late.contiguous();
    agg_orderkey  = agg_orderkey.contiguous();
    agg_distinct  = agg_distinct.contiguous();
    agg_late_dist = agg_late_dist.contiguous();

    int64_t n_rows = orderkey.numel();
    int64_t agg_len = agg_orderkey.numel();

    // output counters, zero‑initialized
    auto options = torch::TensorOptions()
                       .dtype(torch::kInt64)
                       .device(orderkey.device());
    torch::Tensor out_counts = torch::zeros({num_suppliers}, options);

    int blocks = static_cast<int>((n_rows + BLOCK_SIZE - 1) / BLOCK_SIZE);
    q21_kernel<<<blocks, BLOCK_SIZE>>>(
        orderkey.data_ptr<int64_t>(),
        supp_id.data_ptr<int32_t>(),
        is_late.data_ptr<uint8_t>(),
        agg_orderkey.data_ptr<int64_t>(),
        agg_distinct.data_ptr<int32_t>(),
        agg_late_dist.data_ptr<int32_t>(),
        n_rows,
        agg_len,
        out_counts.data_ptr<int64_t>()
    );

    // Check for launch errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA kernel launch error: ")
                                 + cudaGetErrorString(err));
    }
    return out_counts;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q21_launcher", &q21_launcher, "TPC‑H Q21 fused kernel (CUDA)");
}
'''

# --------------------------------------------------------------------------- #
# Compile the embedded CUDA source once and expose the extension.
# --------------------------------------------------------------------------- #
def _load_cuda():
    """Compile the CUDA source and return the loaded extension module."""
    tmpdir = tempfile.mkdtemp(prefix="q21_cuda_")
    cu_path = os.path.join(tmpdir, "q21_kernel.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q21_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )

_EXT = _load_cuda()

# --------------------------------------------------------------------------- #
# Core fused computation – thin wrapper around the compiled CUDA launcher.
# --------------------------------------------------------------------------- #
def _query_core(
    l1_orderkey: torch.Tensor,
    l1_suppkey: torch.Tensor,               # retained for signature compatibility
    l1_late: torch.Tensor,
    supp_ids: torch.Tensor,
    lo_orderkeys: torch.Tensor,
    lo_distinct_supp: torch.Tensor,
    lo_late_distinct_supp: torch.Tensor,
    num_suppliers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Execute the fused scan kernel.

    Returns:
        (supplier_indices, counts) where `supplier_indices` is
        torch.arange(num_suppliers) and `counts` is an int64 tensor of
        waiting‑order counts per supplier.
    """
    # Ensure expected dtypes for the launcher
    orderkey = l1_orderkey.contiguous()                         # int64
    # Kernel expects int32 supplier indices; convert from int64
    supp_id = supp_ids.to(dtype=torch.int32).contiguous()
    is_late = l1_late.to(dtype=torch.uint8).contiguous()        # uint8 (bool)
    agg_orderkey = lo_orderkeys.contiguous()                    # int64, sorted
    agg_distinct = lo_distinct_supp.to(dtype=torch.int32).contiguous()
    agg_late_dist = lo_late_distinct_supp.to(dtype=torch.int32).contiguous()

    counts = _EXT.q21_launcher(
        orderkey,
        supp_id,
        is_late,
        agg_orderkey,
        agg_distinct,
        agg_late_dist,
        num_suppliers,
    )
    supplier_idx = torch.arange(num_suppliers, device=counts.device, dtype=torch.int64)
    return supplier_idx, counts


# --------------------------------------------------------------------------- #
# Public entry point – unchanged signature.
# --------------------------------------------------------------------------- #
def run_query(
    tables: dict[str, cudf.DataFrame],
    nation_name: str = "SAUDI ARABIA",
    orderstatus: str = "F",
) -> cudf.DataFrame:
    """
    SQL: TPC‑H Q21 - Suppliers Who Kept Orders Waiting.

    Description:
      * cuDF performs the relational plumbing (filters, joins, distinct
        aggregations) which are cheap relative to the final scan.
      * The final per‑row scan is executed by a fused CUDA kernel
        (`_query_core` → `q21_kernel`) that does a binary search on per‑order
        aggregates and atomically increments per‑supplier counters.
      * This reduces the number of GPU kernels from many cuDF passes + a
        Python‑level `searchsorted` + `scatter_add` to a single kernel,
        cutting HBM traffic and latency.

    Params:
      nation_name (str): filter on `n_name` (default "SAUDI ARABIA").
      orderstatus (str): filter on `o_orderstatus` (default "F").

    Returns:
      cudf.DataFrame with columns ["s_name", "numwait"] sorted by
      `numwait` descending, `s_name` ascending, limited to top 100 rows.
    """
    # --------------------------------------------------------------------- #
    # 1) Load input tables
    # --------------------------------------------------------------------- #
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_nation = tables["nation"]

    # --------------------------------------------------------------------- #
    # 2) Nation → Supplier filter
    # --------------------------------------------------------------------- #
    nation_f = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supp_n = df_supplier.merge(nation_f, left_on="s_nationkey", right_on="n_nationkey")
    supp_n = supp_n[["s_suppkey", "s_name"]].sort_values("s_name").reset_index(drop=True)
    supp_n["supp_id"] = cudf.Series(range(len(supp_n)), dtype="int32")

    # --------------------------------------------------------------------- #
    # 3) Orders filter by status
    # --------------------------------------------------------------------- #
    orders_f = df_orders[df_orders["o_orderstatus"] == orderstatus][["o_orderkey"]]

    # --------------------------------------------------------------------- #
    # 4) Full lineitem aggregates: distinct suppliers and distinct late suppliers
    # --------------------------------------------------------------------- #
    li_all = df_lineitem[[
        "l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"
    ]].merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")
    li_all["late"] = (li_all["l_receiptdate"] > li_all["l_commitdate"]).astype("int8")

    # distinct suppliers per orderkey
    distinct_supp = (
        li_all[["l_orderkey", "l_suppkey"]]
        .drop_duplicates()
        .groupby("l_orderkey")
        .size()
        .reset_index()
    )
    distinct_supp.columns = ["l_orderkey", "distinct_supp"]

    # distinct late suppliers per orderkey
    late_rows = li_all[li_all["late"] == 1][["l_orderkey", "l_suppkey"]].drop_duplicates()
    late_distinct = late_rows.groupby("l_orderkey").size().reset_index()
    late_distinct.columns = ["l_orderkey", "late_distinct_supp"]

    agg = distinct_supp.merge(late_distinct, on="l_orderkey", how="left")
    agg["late_distinct_supp"] = agg["late_distinct_supp"].fillna(0).astype("int32")
    agg["distinct_supp"] = agg["distinct_supp"].astype("int32")
    agg = agg.sort_values("l_orderkey").reset_index(drop=True)

    # --------------------------------------------------------------------- #
    # 5) Build l1 rows: join lineitem with filtered suppliers + filtered orders
    # --------------------------------------------------------------------- #
    l1 = df_lineitem[[
        "l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"
    ]].merge(supp_n, left_on="l_suppkey", right_on="s_suppkey")
    l1 = l1.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")
    l1["late"] = (l1["l_receiptdate"] > l1["l_commitdate"]).astype("bool")

    # --------------------------------------------------------------------- #
    # 6) Transfer required columns to GPU tensors
    # --------------------------------------------------------------------- #
    l1_orderkey_t = torch.as_tensor(l1["l_orderkey"].to_cupy(), dtype=torch.int64)
    l1_suppkey_t = torch.as_tensor(l1["l_suppkey"].to_cupy(), dtype=torch.int64)  # kept for signature
    l1_late_t = torch.as_tensor(l1["late"].to_cupy(), dtype=torch.bool)
    supp_ids_t = torch.as_tensor(l1["supp_id"].to_cupy(), dtype=torch.int64)

    lo_orderkeys_t = torch.as_tensor(agg["l_orderkey"].to_cupy(), dtype=torch.int64)
    lo_distinct_supp_t = torch.as_tensor(agg["distinct_supp"].to_cupy(), dtype=torch.int32)
    lo_late_distinct_supp_t = torch.as_tensor(agg["late_distinct_supp"].to_cupy(), dtype=torch.int32)

    num_suppliers = len(supp_n)

    # --------------------------------------------------------------------- #
    # 7) Execute fused CUDA kernel
    # --------------------------------------------------------------------- #
    supp_idx_t, counts_t = _query_core(
        l1_orderkey_t,
        l1_suppkey_t,
        l1_late_t,
        supp_ids_t,
        lo_orderkeys_t,
        lo_distinct_supp_t,
        lo_late_distinct_supp_t,
        num_suppliers,
    )

    # --------------------------------------------------------------------- #
    # 8) Assemble final cuDF result
    # --------------------------------------------------------------------- #
    result = cudf.DataFrame({
        "s_name": supp_n["s_name"].iloc[cudf.Series(supp_idx_t)].reset_index(drop=True),
        "numwait": cudf.Series(counts_t),
    })
    result = result[result["numwait"] > 0]
    result = result.sort_values(
        ["numwait", "s_name"], ascending=[False, True]
    ).head(100).reset_index(drop=True)
    return result
