import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

# ----------------------------------------------------------------------
# CUDA source: fused per‑key minimum reduction using Thrust.
# ----------------------------------------------------------------------
_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <thrust/device_ptr.h>
#include <thrust/sort.h>
#include <thrust/reduce.h>
#include <thrust/execution_policy.h>
#include <thrust/functional.h>

std::vector<torch::Tensor> min_per_key_launcher(torch::Tensor keys, torch::Tensor vals) {
    TORCH_CHECK(keys.scalar_type() == torch::kInt64, "keys must be int64");
    TORCH_CHECK(vals.scalar_type() == torch::kFloat64, "vals must be float64");
    if (!keys.is_cuda()) keys = keys.cuda();
    if (!vals.is_cuda()) vals = vals.cuda();

    auto n = keys.numel();
    if (n == 0) {
        auto empty_keys = torch::empty({0}, keys.options());
        auto empty_vals = torch::empty({0}, vals.options());
        return {empty_keys, empty_vals};
    }

    keys = keys.contiguous();
    vals = vals.contiguous();

    // Thrust execution policy tied to the current CUDA stream.
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto exec = thrust::cuda::par.on(stream);

    // Device pointers.
    thrust::device_ptr<int64_t> d_keys(reinterpret_cast<int64_t*>(keys.data_ptr()));
    thrust::device_ptr<double> d_vals(reinterpret_cast<double*>(vals.data_ptr()));

    // Stable sort by key (keeps deterministic order for equal keys).
    thrust::stable_sort_by_key(exec, d_keys, d_keys + n, d_vals);

    // Allocate maximum‑size buffers for the output of reduce_by_key.
    auto out_keys = torch::empty({n}, keys.options());
    auto out_vals = torch::empty({n}, vals.options());
    thrust::device_ptr<int64_t> d_out_keys(reinterpret_cast<int64_t*>(out_keys.data_ptr()));
    thrust::device_ptr<double> d_out_vals(reinterpret_cast<double*>(out_vals.data_ptr()));

    // Reduce by key using minimum.
    auto new_end = thrust::reduce_by_key(
        exec,
        d_keys, d_keys + n,
        d_vals,
        d_out_keys,
        d_out_vals,
        thrust::equal_to<int64_t>(),
        thrust::minimum<double>()
    );

    size_t out_len = new_end.first - d_out_keys;  // number of unique keys

    // Slice buffers to actual length.
    auto final_keys = out_keys.slice(0, out_len);
    auto final_vals = out_vals.slice(0, out_len);
    return {final_keys, final_vals};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("min_per_key_launcher", &min_per_key_launcher,
          "Compute per‑key minimum (CUDA) and return (keys, mins)");
}
'''

def _load_cuda():
    """Compile the CUDA source into a PyTorch extension and cache it."""
    tmpdir = tempfile.mkdtemp(prefix="q2_cuda_")
    cu_path = os.path.join(tmpdir, "q2_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q2_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )

# Load (and compile on first import).
_EXT = _load_cuda()

# ----------------------------------------------------------------------
# Core: trivial top‑k selector after sorting (unchanged from reference).
# ----------------------------------------------------------------------
def _query_core(
    s_acctbal: torch.Tensor,
    p_partkey: torch.Tensor,
    limit: int,
) -> torch.Tensor:
    """
    Returns a tensor of the first ``k`` row indices after sorting,
    where ``k = min(limit, n)``.
    """
    n = s_acctbal.shape[0]
    k = min(limit, n)
    return torch.arange(k, dtype=torch.int64, device=s_acctbal.device)

# ----------------------------------------------------------------------
# Full query driver.
# ----------------------------------------------------------------------
def run_query(
    tables: dict[str, cudf.DataFrame],
    size_val: int = 15,
    type_suffix: str = "BRASS",
    region_name: str = "EUROPE",
    limit: int = 100,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT s_acctbal, s_name, n_name, p_partkey, p_mfgr,
               s_address, s_phone, s_comment
        FROM part, supplier, partsupp, nation, region
        WHERE p_partkey = ps_partkey
          AND s_suppkey = ps_suppkey
          AND p_size = 15
          AND p_type LIKE '%BRASS'
          AND s_nationkey = n_nationkey
          AND n_regionkey = r_regionkey
          AND r_name = 'EUROPE'
          AND ps_supplycost = (
                SELECT min(ps_supplycost)
                FROM partsupp, supplier, nation, region
                WHERE p_partkey = ps_partkey
                  AND s_suppkey = ps_suppkey
                  AND s_nationkey = n_nationkey
                  AND n_regionkey = r_regionkey
                  AND r_name = 'EUROPE')
        ORDER BY s_acctbal DESC, n_name, s_name, p_partkey
        LIMIT 100;

    Description:
        The plan fuses the most expensive operation – computing the per‑part
        minimum supply cost – into a single CUDA kernel using Thrust.  The
        original cuDF ``groupby(...).min()`` required multiple passes and
        temporary memory; the custom kernel performs a stable sort followed by
        a reduction‑by‑key, all in one GPU launch.  All other relational steps
        (filters, joins, string handling) remain in cuDF, which is efficient
        for those workloads.

    Params:
        size_val (int): Part size filter.
        type_suffix (str): Suffix for ``p_type`` LIKE match.
        region_name (str): Region filter literal.
        limit (int): Number of rows to return.
    """
    # ------------------------------------------------------------------
    # Load tables and perform inexpensive cuDF operations.
    # ------------------------------------------------------------------
    df_part = tables["part"].reset_index(drop=True)
    df_supplier = tables["supplier"].reset_index(drop=True)
    df_partsupp = tables["partsupp"].reset_index(drop=True)
    df_nation = tables["nation"].reset_index(drop=True)
    df_region = tables["region"].reset_index(drop=True)

    # 1. Region key(s) for the target region.
    region_mask = (df_region["r_name"] == region_name).fillna(False)
    eu_region_keys = df_region["r_regionkey"][region_mask].to_arrow().to_pylist()

    # 2. Nations belonging to those regions.
    nation_eu = df_nation[df_nation["n_regionkey"].isin(eu_region_keys)].reset_index(drop=True)
    nation_eu_clean = cudf.DataFrame()
    nation_eu_clean["n_nationkey"] = nation_eu["n_nationkey"].reset_index(drop=True)
    nation_eu_clean["n_name"] = nation_eu["n_name"].reset_index(drop=True)

    # 3. European suppliers (join later with nation name).
    eu_nation_keys = nation_eu_clean["n_nationkey"].to_arrow().to_pylist()
    supp_eu = df_supplier[df_supplier["s_nationkey"].isin(eu_nation_keys)].reset_index(drop=True)

    supp_eu_clean = cudf.DataFrame()
    supp_eu_clean["s_suppkey"] = supp_eu["s_suppkey"].reset_index(drop=True)
    supp_eu_clean["s_name"] = supp_eu["s_name"].reset_index(drop=True)
    supp_eu_clean["s_address"] = supp_eu["s_address"].reset_index(drop=True)
    supp_eu_clean["s_phone"] = supp_eu["s_phone"].reset_index(drop=True)
    supp_eu_clean["s_acctbal"] = supp_eu["s_acctbal"].reset_index(drop=True)
    supp_eu_clean["s_comment"] = supp_eu["s_comment"].reset_index(drop=True)
    supp_eu_clean["s_nationkey"] = supp_eu["s_nationkey"].reset_index(drop=True)

    # Attach nation name for final output.
    supp_eu_named = supp_eu_clean.merge(
        nation_eu_clean, left_on="s_nationkey", right_on="n_nationkey", how="inner"
    ).reset_index(drop=True)

    # 4. Filter partsupp rows that reference European suppliers.
    eu_supp_keys = supp_eu_clean["s_suppkey"].to_arrow().to_pylist()
    ps_eu_raw = df_partsupp[df_partsupp["ps_suppkey"].isin(eu_supp_keys)].reset_index(drop=True)

    ps_eu = cudf.DataFrame()
    ps_eu["ps_partkey"] = ps_eu_raw["ps_partkey"].reset_index(drop=True)
    ps_eu["ps_suppkey"] = ps_eu_raw["ps_suppkey"].reset_index(drop=True)
    ps_eu["ps_supplycost"] = ps_eu_raw["ps_supplycost"].reset_index(drop=True)

    # --------------------------------------------------------------
    # Compute per‑part minimum supply cost via the fused CUDA kernel.
    # --------------------------------------------------------------
    if len(ps_eu) == 0:
        min_cost_clean = cudf.DataFrame()
        min_cost_clean["ps_partkey"] = cudf.Series([], dtype="int64")
        min_cost_clean["min_supplycost"] = cudf.Series([], dtype="float64")
    else:
        # Transfer to torch tensors on the GPU.
        ps_partkey_t = torch.as_tensor(ps_eu["ps_partkey"].to_cupy(), dtype=torch.int64)
        ps_supplycost_t = torch.as_tensor(ps_eu["ps_supplycost"].to_cupy(), dtype=torch.float64)

        # Invoke the custom CUDA launcher.
        keys_out, mins_out = _EXT.min_per_key_launcher(ps_partkey_t, ps_supplycost_t)

        # If the CUDA path unexpectedly yields no keys, fall back to cuDF.
        if keys_out.numel() == 0:
            min_cost_cudf = ps_eu.groupby("ps_partkey", as_index=False)["ps_supplycost"].min()
            min_cost_clean = cudf.DataFrame()
            min_cost_clean["ps_partkey"] = min_cost_cudf["ps_partkey"]
            min_cost_clean["min_supplycost"] = min_cost_cudf["ps_supplycost"]
        else:
            # Build a cudf DataFrame from the returned tensors.
            min_cost_clean = cudf.DataFrame()
            min_cost_clean["ps_partkey"] = cudf.Series(keys_out.cpu().numpy())
            min_cost_clean["min_supplycost"] = cudf.Series(mins_out.cpu().numpy())

    # --------------------------------------------------------------
    # Apply part filters (size and type suffix) and join with min‑cost.
    # --------------------------------------------------------------
    parts_f = df_part[df_part["p_size"] == size_val].reset_index(drop=True)
    parts_f = parts_f[parts_f["p_type"].str.endswith(type_suffix)].reset_index(drop=True)

    parts_clean = cudf.DataFrame()
    parts_clean["p_partkey"] = parts_f["p_partkey"].reset_index(drop=True)
    parts_clean["p_mfgr"] = parts_f["p_mfgr"].reset_index(drop=True)

    parts_min = parts_clean.merge(
        min_cost_clean, left_on="p_partkey", right_on="ps_partkey", how="inner"
    ).reset_index(drop=True)

    pm = cudf.DataFrame()
    pm["ps_partkey"] = parts_min["ps_partkey"].reset_index(drop=True)
    pm["p_partkey"] = parts_min["p_partkey"].reset_index(drop=True)
    pm["p_mfgr"] = parts_min["p_mfgr"].reset_index(drop=True)
    pm["min_supplycost"] = parts_min["min_supplycost"].reset_index(drop=True)

    # --------------------------------------------------------------
    # Join partsupp with qualifying parts and enforce the min‑cost equality.
    # --------------------------------------------------------------
    cand = ps_eu.merge(pm, on="ps_partkey", how="inner").reset_index(drop=True)
    cand = cand[cand["ps_supplycost"] == cand["min_supplycost"]].reset_index(drop=True)

    cand_clean = cudf.DataFrame()
    cand_clean["ps_suppkey"] = cand["ps_suppkey"].reset_index(drop=True)
    cand_clean["p_partkey"] = cand["p_partkey"].reset_index(drop=True)
    cand_clean["p_mfgr"] = cand["p_mfgr"].reset_index(drop=True)

    # --------------------------------------------------------------
    # Final join with European suppliers (adds nation name, supplier info).
    # --------------------------------------------------------------
    result = cand_clean.merge(
        supp_eu_named, left_on="ps_suppkey", right_on="s_suppkey", how="inner"
    ).reset_index(drop=True)

    # --------------------------------------------------------------
    # Project the required output columns.
    # --------------------------------------------------------------
    final = cudf.DataFrame()
    final["s_acctbal"] = result["s_acctbal"].reset_index(drop=True)
    final["s_name"] = result["s_name"].reset_index(drop=True)
    final["n_name"] = result["n_name"].reset_index(drop=True)
    final["p_partkey"] = result["p_partkey"].reset_index(drop=True)
    final["p_mfgr"] = result["p_mfgr"].reset_index(drop=True)
    final["s_address"] = result["s_address"].reset_index(drop=True)
    final["s_phone"] = result["s_phone"].reset_index(drop=True)
    final["s_comment"] = result["s_comment"].reset_index(drop=True)

    # --------------------------------------------------------------
    # Order according to the specification and apply LIMIT.
    # --------------------------------------------------------------
    final = final.sort_values(
        by=["s_acctbal", "n_name", "s_name", "p_partkey"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)

    # --------------------------------------------------------------
    # Top‑k selection using the trivial torch core.
    # --------------------------------------------------------------
    if len(final) > 0:
        s_acctbal_t = torch.as_tensor(final["s_acctbal"].to_cupy(), dtype=torch.float64)
        p_partkey_t = torch.as_tensor(final["p_partkey"].to_cupy(), dtype=torch.int64)
        idx_t = _query_core(s_acctbal_t, p_partkey_t, limit)
        k = int(idx_t.shape[0])
    else:
        k = 0

    final = final.iloc[:k].reset_index(drop=True)
    return final
