import os
import tempfile
import torch
import cudf
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <thrust/device_vector.h>
#include <thrust/device_ptr.h>
#include <thrust/sort.h>
#include <thrust/reduce.h>
#include <thrust/iterator/constant_iterator.h>
#include <thrust/functional.h>
#include <thrust/copy.h>
#include <thrust/sequence.h>
#include <cub/cub.cuh>

#define BLOCK_SIZE 1024

// Compute min(ps_supplycost) per ps_partkey using Thrust sort+reduce_by_key.
// Uses a single allocation for output to reduce overhead.
std::tuple<torch::Tensor, torch::Tensor> q2_min_cost_launcher(
    torch::Tensor partkey,
    torch::Tensor supplycost) {
    TORCH_CHECK(partkey.scalar_type() == torch::kInt64,
                "partkey must be int64");
    TORCH_CHECK(supplycost.scalar_type() == torch::kFloat64,
                "supplycost must be float64");

    if (partkey.numel() == 0) {
        return std::make_tuple(
            torch::empty({0}, partkey.options()),
            torch::empty({0}, supplycost.options()));
    }

    // Ensure GPU and contiguous
    if (!partkey.is_cuda()) partkey = partkey.cuda();
    if (!supplycost.is_cuda()) supplycost = supplycost.cuda();
    partkey = partkey.contiguous();
    supplycost = supplycost.contiguous();

    int64_t n = partkey.size(0);

    // Copy to Thrust vectors
    thrust::device_vector<int64_t> keys(n);
    thrust::device_vector<double> vals(n);
    thrust::copy(thrust::device_ptr<int64_t>(partkey.data_ptr<int64_t>()),
                 thrust::device_ptr<int64_t>(partkey.data_ptr<int64_t>()) + n,
                 keys.begin());
    thrust::copy(thrust::device_ptr<double>(supplycost.data_ptr<double>()),
                 thrust::device_ptr<double>(supplycost.data_ptr<double>()) + n,
                 vals.begin());

    // Sort by partkey (stable sort to preserve order if needed)
    thrust::sort_by_key(keys.begin(), keys.end(), vals.begin());

    // Reduce by key (minimum) - this is the core aggregation
    thrust::device_vector<int64_t> out_keys(n);
    thrust::device_vector<double> out_vals(n);
    auto new_end = thrust::reduce_by_key(
        keys.begin(), keys.end(),
        vals.begin(),
        out_keys.begin(),
        out_vals.begin(),
        thrust::equal_to<int64_t>(),
        thrust::minimum<double>());

    size_t out_size = new_end.first - out_keys.begin();

    // Resize to actual output size
    out_keys.resize(out_size);
    out_vals.resize(out_size);

    // Copy back to torch tensors (pre-allocate for speed)
    auto out_key_tensor = torch::empty({static_cast<int64_t>(out_size)},
                                        partkey.options());
    auto out_val_tensor = torch::empty({static_cast<int64_t>(out_size)},
                                        supplycost.options());

    thrust::copy(out_keys.begin(), out_keys.end(),
                 out_key_tensor.data_ptr<int64_t>());
    thrust::copy(out_vals.begin(), out_vals.end(),
                 out_val_tensor.data_ptr<double>());

    return std::make_tuple(out_key_tensor, out_val_tensor);
}

// Generate a range [0, n) on the GPU using thrust::sequence.
torch::Tensor range_launcher(int64_t n) {
    auto tensor = torch::empty({n},
                               torch::TensorOptions()
                                   .dtype(torch::kInt64)
                                   .device(torch::kCUDA));
    thrust::device_ptr<int64_t> ptr(tensor.data_ptr<int64_t>());
    thrust::sequence(ptr, ptr + n);
    return tensor;
}

// PyBind11 module
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q2_min_cost_launcher", &q2_min_cost_launcher,
          "Compute min(ps_supplycost) per ps_partkey (CUDA+Thrust)");
    m.def("range_launcher", &range_launcher,
          "Generate range of indices on GPU");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q2_cuda_")
    cu_path = os.path.join(tmpdir, "_q2_kernels.cu")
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
    )

_EXT = _load_cuda()


def _query_core(s_acctbal: torch.Tensor, p_partkey: torch.Tensor, limit: int) -> torch.Tensor:
    """Return the first `limit` row indices (0 .. limit-1)."""
    if limit <= 0:
        return torch.empty(0, dtype=torch.int64, device="cuda")
    return _EXT.range_launcher(limit)


def run_query(
    tables: dict[str, cudf.DataFrame],
    size_val: int = 15,
    type_suffix: str = "BRASS",
    region_name: str = "EUROPE",
    limit: int = 100,
) -> cudf.DataFrame:
    """
    SQL: TPC‑H Q2 – Supplier selection in EUROPE with minimum supply cost per qualifying part.
    Description:
        The query joins part, supplier, partsupp, nation, and region, filters by size,
        type suffix, region, and finds the minimum supply cost per part among European
        suppliers.  The heavy group‑by (minimum per part) is accelerated with a CUDA
        kernel using Thrust; the rest of the pipeline uses cuDF.
    Params:
        size_val (int): part size filter (default 15).
        type_suffix (str): part type suffix (default "BRASS").
        region_name (str): region name filter (default "EUROPE").
        limit (int): number of rows to return (default 100).
    """
    # Load base tables and reset indices
    df_part = tables["part"].reset_index(drop=True)
    df_supplier = tables["supplier"].reset_index(drop=True)
    df_partsupp = tables["partsupp"].reset_index(drop=True)
    df_nation = tables["nation"].reset_index(drop=True)
    df_region = tables["region"].reset_index(drop=True)

    # ---- European region keys ----
    region_mask = (df_region["r_name"] == region_name).fillna(False)
    eu_region_keys = df_region["r_regionkey"][region_mask].to_arrow().to_pylist()

    # ---- European nations ----
    nation_eu = df_nation[df_nation["n_regionkey"].isin(eu_region_keys)].reset_index(drop=True)
    nation_eu_clean = cudf.DataFrame()
    nation_eu_clean["n_nationkey"] = nation_eu["n_nationkey"].reset_index(drop=True)
    nation_eu_clean["n_name"] = nation_eu["n_name"].reset_index(drop=True)

    # ---- European suppliers ----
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

    supp_eu_named = supp_eu_clean.merge(
        nation_eu_clean, left_on="s_nationkey", right_on="n_nationkey", how="inner"
    ).reset_index(drop=True)

    # ---- European partsupp rows ----
    eu_supp_keys = supp_eu_clean["s_suppkey"].to_arrow().to_pylist()
    ps_eu_raw = df_partsupp[df_partsupp["ps_suppkey"].isin(eu_supp_keys)].reset_index(drop=True)
    ps_eu = cudf.DataFrame()
    ps_eu["ps_partkey"] = ps_eu_raw["ps_partkey"].reset_index(drop=True)
    ps_eu["ps_suppkey"] = ps_eu_raw["ps_suppkey"].reset_index(drop=True)
    ps_eu["ps_supplycost"] = ps_eu_raw["ps_supplycost"].reset_index(drop=True)

    # ---- Minimum supply cost per partkey (CUDA accelerated) ----
    if len(ps_eu) > 0:
        ps_partkey_t = torch.as_tensor(ps_eu["ps_partkey"].to_cupy(), dtype=torch.int64)
        ps_supplycost_t = torch.as_tensor(ps_eu["ps_supplycost"].to_cupy(), dtype=torch.float64)
        ps_partkey_t = ps_partkey_t.contiguous()
        ps_supplycost_t = ps_supplycost_t.contiguous()
        uniq_keys, min_vals = _EXT.q2_min_cost_launcher(ps_partkey_t, ps_supplycost_t)
        min_cost_df = cudf.DataFrame({
            "ps_partkey": cudf.Series(uniq_keys.cpu().numpy()),
            "min_supplycost": cudf.Series(min_vals.cpu().numpy())
        })
    else:
        min_cost_df = cudf.DataFrame(columns=["ps_partkey", "min_supplycost"])

    # ---- Filter parts by size and type suffix ----
    parts_f = df_part[df_part["p_size"] == size_val].reset_index(drop=True)
    parts_f = parts_f[parts_f["p_type"].str.endswith(type_suffix)].reset_index(drop=True)
    parts_clean = cudf.DataFrame()
    parts_clean["p_partkey"] = parts_f["p_partkey"].reset_index(drop=True)
    parts_clean["p_mfgr"] = parts_f["p_mfgr"].reset_index(drop=True)

    # ---- Join parts with minimum cost ----
    parts_min = parts_clean.merge(
        min_cost_df, left_on="p_partkey", right_on="ps_partkey", how="inner"
    ).reset_index(drop=True)

    pm = cudf.DataFrame()
    pm["ps_partkey"] = parts_min["ps_partkey"].reset_index(drop=True)
    pm["p_partkey"] = parts_min["p_partkey"].reset_index(drop=True)
    pm["p_mfgr"] = parts_min["p_mfgr"].reset_index(drop=True)
    pm["min_supplycost"] = parts_min["min_supplycost"].reset_index(drop=True)

    # ---- Join with partsupp to get the exact rows matching min cost ----
    cand = ps_eu.merge(pm, on="ps_partkey", how="inner").reset_index(drop=True)
    cand = cand[cand["ps_supplycost"] == cand["min_supplycost"]].reset_index(drop=True)

    cand_clean = cudf.DataFrame()
    cand_clean["ps_suppkey"] = cand["ps_suppkey"].reset_index(drop=True)
    cand_clean["p_partkey"] = cand["p_partkey"].reset_index(drop=True)
    cand_clean["p_mfgr"] = cand["p_mfgr"].reset_index(drop=True)

    # ---- Join with European suppliers (includes nation name) ----
    result = cand_clean.merge(
        supp_eu_named, left_on="ps_suppkey", right_on="s_suppkey", how="inner"
    ).reset_index(drop=True)

    # ---- Project final columns ----
    final = cudf.DataFrame()
    final["s_acctbal"] = result["s_acctbal"].reset_index(drop=True)
    final["s_name"] = result["s_name"].reset_index(drop=True)
    final["n_name"] = result["n_name"].reset_index(drop=True)
    final["p_partkey"] = result["p_partkey"].reset_index(drop=True)
    final["p_mfgr"] = result["p_mfgr"].reset_index(drop=True)
    final["s_address"] = result["s_address"].reset_index(drop=True)
    final["s_phone"] = result["s_phone"].reset_index(drop=True)
    final["s_comment"] = result["s_comment"].reset_index(drop=True)

    # ---- Sort ----
    final = final.sort_values(
        by=["s_acctbal", "n_name", "s_name", "p_partkey"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)

    # ---- Limit rows ----
    final = final.iloc[:limit].reset_index(drop=True)

    return final
