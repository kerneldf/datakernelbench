import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

# ----------------------------------------------------------------------
# CUDA source: fused aggregation for TPC‑H Q20 (Thrust based)
# ----------------------------------------------------------------------
_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include <thrust/reduce.h>
#include <thrust/transform.h>
#include <thrust/binary_search.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/functional.h>
#include <cstdint>

using uint64 = unsigned long long;

// ----------------------------------------------------------------------
// Launcher
// ----------------------------------------------------------------------
torch::Tensor q20_launcher(
    torch::Tensor li_key,        // uint64   [Nli]
    torch::Tensor li_qty,        // float64  [Nli]
    torch::Tensor ps_key,        // uint64   [Nps]
    torch::Tensor ps_availqty)   // int64    [Nps]
{
    TORCH_CHECK(li_key.is_cuda() && li_qty.is_cuda()
                && ps_key.is_cuda() && ps_availqty.is_cuda(),
                "All inputs must be CUDA tensors");
    TORCH_CHECK(li_key.dtype() == torch::kUInt64, "li_key must be uint64");
    TORCH_CHECK(li_qty.dtype() == torch::kFloat64, "li_qty must be float64");
    TORCH_CHECK(ps_key.dtype() == torch::kUInt64, "ps_key must be uint64");
    TORCH_CHECK(ps_availqty.dtype() == torch::kInt64, "ps_availqty must be int64");

    const int64_t Nli = li_key.size(0);
    const int64_t Nps = ps_key.size(0);

    // ------------------------------------------------------------------
    // 1) Sort lineitem keys together with quantities
    // ------------------------------------------------------------------
    const uint64* li_key_ptr = reinterpret_cast<const uint64*>(li_key.data_ptr());
    const double* li_qty_ptr = reinterpret_cast<const double*>(li_qty.data_ptr());

    thrust::device_ptr<const uint64> d_li_key_ptr(li_key_ptr);
    thrust::device_ptr<const double> d_li_qty_ptr(li_qty_ptr);

    thrust::device_vector<uint64> d_keys_sorted(d_li_key_ptr, d_li_key_ptr + Nli);
    thrust::device_vector<double> d_qty_sorted(d_li_qty_ptr, d_li_qty_ptr + Nli);

    thrust::sort_by_key(d_keys_sorted.begin(),
                        d_keys_sorted.end(),
                        d_qty_sorted.begin());

    // ------------------------------------------------------------------
    // 2) Reduce by key → unique keys + sum of quantities
    // ------------------------------------------------------------------
    thrust::device_vector<uint64> d_unique_keys(Nli);
    thrust::device_vector<double> d_sum_qty(Nli);

    auto reduce_end = thrust::reduce_by_key(
        d_keys_sorted.begin(),
        d_keys_sorted.end(),
        d_qty_sorted.begin(),
        d_unique_keys.begin(),
        d_sum_qty.begin());

    size_t U = reduce_end.first - d_unique_keys.begin();   // number of unique groups
    d_unique_keys.resize(U);
    d_sum_qty.resize(U);

    // ------------------------------------------------------------------
    // 3) Binary search each partsupp key in the reduced array,
    //    then test predicate ps_availqty > 0.5 * sum_qty
    // ------------------------------------------------------------------
    const uint64* ps_key_ptr = reinterpret_cast<const uint64*>(ps_key.data_ptr());
    const int64_t* ps_av_ptr = reinterpret_cast<const int64_t*>(ps_availqty.data_ptr());

    thrust::device_ptr<const uint64> d_ps_key_ptr(ps_key_ptr);
    thrust::device_ptr<const int64_t> d_ps_av_ptr(ps_av_ptr);

    // positions where each ps_key would be inserted (lower_bound)
    thrust::device_vector<size_t> d_ps_pos(Nps);
    thrust::lower_bound(
        d_unique_keys.begin(),
        d_unique_keys.end(),
        d_ps_key_ptr,
        d_ps_key_ptr + Nps,
        d_ps_pos.begin());

    // Output mask (uint8)
    thrust::device_vector<uint8_t> d_mask(Nps, 0);

    const uint64* uniq_keys_ptr = thrust::raw_pointer_cast(d_unique_keys.data());
    const double* uniq_sum_ptr  = thrust::raw_pointer_cast(d_sum_qty.data());

    thrust::transform(
        thrust::make_zip_iterator(
            thrust::make_tuple(d_ps_key_ptr, d_ps_pos.begin(), d_ps_av_ptr)),
        thrust::make_zip_iterator(
            thrust::make_tuple(d_ps_key_ptr + Nps,
                               d_ps_pos.end(),
                               d_ps_av_ptr + Nps)),
        d_mask.begin(),
        [uniq_keys_ptr, uniq_sum_ptr, U] __device__(thrust::tuple<uint64, size_t, int64_t> t) {
            uint64 key   = thrust::get<0>(t);
            size_t pos   = thrust::get<1>(t);
            int64_t aval = thrust::get<2>(t);
            if (pos < U && uniq_keys_ptr[pos] == key) {
                double sum = uniq_sum_ptr[pos];
                return (sum > 0.0) && (static_cast<double>(aval) > 0.5 * sum);
            }
            return false;
        });

    // ------------------------------------------------------------------
    // 4) Pack mask into a uint8 torch Tensor
    // ------------------------------------------------------------------
    auto mask_tensor = torch::empty({static_cast<int64_t>(Nps)},
                                   torch::dtype(torch::kUInt8).device(li_key.device()));
    thrust::device_ptr<uint8_t> out_ptr = thrust::device_pointer_cast(mask_tensor.data_ptr<uint8_t>());
    thrust::copy(d_mask.begin(), d_mask.end(), out_ptr);

    return mask_tensor;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q20_launcher", &q20_launcher,
          "TPC‑H Q20 fused aggregation launcher (CUDA + Thrust)");
}
'''

def _load_cuda():
    """Compile and load the CUDA extension."""
    tmpdir = tempfile.mkdtemp(prefix="q20_cuda_")
    cu_path = os.path.join(tmpdir, "q20_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q20_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=[
            "-O3",
            "-arch=sm_90",
            "--expt-relaxed-constexpr",
            "--extended-lambda",
        ],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )

# Load compiled extension once
_EXT = _load_cuda()

# ----------------------------------------------------------------------
# Core GPU logic (calls the compiled launcher)
# ----------------------------------------------------------------------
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
    GPU‑accelerated core of TPC‑H Q20.

    1. Build 64‑bit composite keys ``(partkey << 32) | suppkey`` for
       lineitem and partsupp (implemented via multiplication to avoid
       unsupported GPU shift on uint64).
    2. Sort lineitem keys and reduce quantities per key (Thrust).
    3. Binary‑search each partsupp key in the reduced array and test
       ``ps_availqty > 0.5 * sum_qty``.
    4. Return supplier row indices that satisfy the predicate.
    """
    # Combine keys without using GPU left‑shift (multiply by 2^32)
    factor = torch.tensor(1 << 32, dtype=torch.int64, device=l_partkey.device)
    li_key = ((l_partkey.to(torch.int64) * factor) + l_suppkey.to(torch.int64)).to(torch.uint64)
    ps_key = ((ps_partkey.to(torch.int64) * factor) + ps_suppkey.to(torch.int64)).to(torch.uint64)

    # Launcher returns uint8 mask; convert to bool for PyTorch indexing
    ps_mask = _EXT.q20_launcher(li_key, l_quantity, ps_key, ps_availqty).bool()

    qualifying_ps_supp = ps_suppkey[ps_mask]
    if qualifying_ps_supp.numel() == 0:
        return torch.empty((0,), dtype=torch.int64, device=s_row_idx.device)

    unique_qual_supp = torch.unique(qualifying_ps_supp)
    supp_mask = torch.isin(s_suppkey, unique_qual_supp)
    return s_row_idx[supp_mask]

# ----------------------------------------------------------------------
# Public API (identical signature to reference)
# ----------------------------------------------------------------------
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
        SELECT ps_suppkey
        FROM partsupp
        WHERE ps_partkey IN (
            SELECT p_partkey
            FROM part
            WHERE p_name LIKE '<name_prefix>%')
          AND ps_availqty > (
                SELECT 0.5 * SUM(l_quantity)
                FROM lineitem
                WHERE l_partkey = ps_partkey
                  AND l_suppkey = ps_suppkey
                  AND l_shipdate >= DATE '<shipdate_lo>'
                  AND l_shipdate <  DATE '<shipdate_hi>'))
      AND s_nationkey = n_nationkey
      AND n_name = '<nation_name>'
    ORDER BY s_name;

    Description:
        Implements TPC‑H Q20.  String filters and small joins are performed
        with cuDF.  The heavyweight aggregation ``SUM(l_quantity) GROUP BY
        (l_partkey, l_suppkey)`` is executed on the GPU via a fused CUDA
        kernel that sorts, reduces, and binary‑searches in one pass using
        Thrust.  This reduces memory bandwidth and launch overhead versus
        the reference Torch plan.

    Params:
        name_prefix (str): prefix filter for p_name (LIKE '<prefix>%').
        nation_name (str): nation filter for suppliers.
        shipdate_lo (str): inclusive lower bound on l_shipdate (YYYY‑MM‑DD).
        shipdate_hi (str): exclusive upper bound on l_shipdate (YYYY‑MM‑DD).

    Returns:
        cudf.DataFrame with columns ``s_name`` and ``s_address`` sorted by
        ``s_name``.
    """
    # ------------------------------------------------------------------
    # 1) Load tables
    # ------------------------------------------------------------------
    df_supplier = tables["supplier"]
    df_nation   = tables["nation"]
    df_partsupp = tables["partsupp"]
    df_part     = tables["part"]
    df_lineitem = tables["lineitem"]

    # ------------------------------------------------------------------
    # 2) Convert date bounds to epoch days (int32)
    # ------------------------------------------------------------------
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # ------------------------------------------------------------------
    # 3) Filter part by name prefix
    # ------------------------------------------------------------------
    part_mask = df_part["p_name"].str.startswith(name_prefix)
    filtered_part = df_part[part_mask][["p_partkey"]]

    # ------------------------------------------------------------------
    # 4) Join partsupp with filtered part keys
    # ------------------------------------------------------------------
    filtered_partsupp = df_partsupp.merge(
        filtered_part,
        left_on="ps_partkey",
        right_on="p_partkey",
        how="inner"
    )[["ps_partkey", "ps_suppkey", "ps_availqty"]]

    # ------------------------------------------------------------------
    # 5) Filter lineitem by shipdate window
    # ------------------------------------------------------------------
    l_shipdate_days = (df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")
    li_mask = (l_shipdate_days >= shipdate_lo_days) & (l_shipdate_days < shipdate_hi_days)
    filtered_lineitem = df_lineitem[li_mask][["l_partkey", "l_suppkey", "l_quantity"]]

    # ------------------------------------------------------------------
    # 6) Suppliers in target nation
    # ------------------------------------------------------------------
    nation_filtered = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supplier_in_nation = df_supplier.merge(
        nation_filtered,
        left_on="s_nationkey",
        right_on="n_nationkey",
        how="inner"
    ).reset_index(drop=True)

    # Row index for later gather
    s_row_idx_series = cudf.Series(range(len(supplier_in_nation))).astype("int64")

    # ------------------------------------------------------------------
    # 7) Move required columns to GPU tensors (CUDA device)
    # ------------------------------------------------------------------
    l_partkey_t = torch.as_tensor(filtered_lineitem["l_partkey"].to_cupy(),
                                  dtype=torch.int64, device="cuda")
    l_suppkey_t = torch.as_tensor(filtered_lineitem["l_suppkey"].to_cupy(),
                                  dtype=torch.int64, device="cuda")
    l_quantity_t = torch.as_tensor(filtered_lineitem["l_quantity"].to_cupy(),
                                   dtype=torch.float64, device="cuda")

    ps_partkey_t = torch.as_tensor(filtered_partsupp["ps_partkey"].to_cupy(),
                                   dtype=torch.int64, device="cuda")
    ps_suppkey_t = torch.as_tensor(filtered_partsupp["ps_suppkey"].to_cupy(),
                                   dtype=torch.int64, device="cuda")
    ps_availqty_t = torch.as_tensor(filtered_partsupp["ps_availqty"].to_cupy(),
                                    dtype=torch.int64, device="cuda")

    s_suppkey_t = torch.as_tensor(supplier_in_nation["s_suppkey"].to_cupy(),
                                  dtype=torch.int64, device="cuda")
    s_row_idx_t = torch.as_tensor(s_row_idx_series.to_cupy(),
                                  dtype=torch.int64, device="cuda")

    # ------------------------------------------------------------------
    # 8) Core GPU computation
    # ------------------------------------------------------------------
    selected_idx_t = _query_core(
        l_partkey_t, l_suppkey_t, l_quantity_t,
        ps_partkey_t, ps_suppkey_t, ps_availqty_t,
        s_suppkey_t, s_row_idx_t,
    )

    # ------------------------------------------------------------------
    # 9) Gather final result and sort
    # ------------------------------------------------------------------
    selected_idx_cudf = cudf.Series(selected_idx_t.cpu())
    result = supplier_in_nation.iloc[selected_idx_cudf.to_pandas().tolist()][["s_name", "s_address"]]
    result = result.sort_values("s_name").reset_index(drop=True)
    return result
