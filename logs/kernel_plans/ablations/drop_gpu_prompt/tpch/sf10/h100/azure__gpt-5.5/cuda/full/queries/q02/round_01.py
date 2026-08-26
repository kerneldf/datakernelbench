import os
import tempfile
from typing import Any, Tuple

import cupy as cp
import cudf
import torch
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <limits>
#include <vector>

#define BLOCK_SIZE 256

__device__ inline double atomicMinDouble(double* address, double val) {
    unsigned long long int* address_as_ull =
        reinterpret_cast<unsigned long long int*>(address);
    unsigned long long int old = *address_as_ull;
    unsigned long long int assumed;

    while (true) {
        assumed = old;
        double assumed_val = __longlong_as_double(static_cast<long long>(assumed));
        if (assumed_val <= val) {
            break;
        }
        old = atomicCAS(
            address_as_ull,
            assumed,
            static_cast<unsigned long long int>(__double_as_longlong(val))
        );
        if (old == assumed) {
            break;
        }
    }
    return __longlong_as_double(static_cast<long long>(old));
}

__global__ void mark_int64_keys_kernel(
    const int64_t* __restrict__ keys,
    uint8_t* __restrict__ map,
    int64_t n_keys,
    int64_t max_key
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_keys) {
        int64_t k = keys[idx];
        if (k >= 0 && k <= max_key) {
            map[k] = static_cast<uint8_t>(1);
        }
    }
}

__global__ void min_supplycost_kernel(
    const int64_t* __restrict__ ps_partkey,
    const int64_t* __restrict__ ps_suppkey,
    const double* __restrict__ ps_supplycost,
    const uint8_t* __restrict__ supp_is_eu,
    double* __restrict__ min_cost,
    int64_t n_partsupp,
    int64_t max_suppkey,
    int64_t max_partkey
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_partsupp) {
        int64_t sk = ps_suppkey[idx];
        if (sk >= 0 && sk <= max_suppkey && supp_is_eu[sk]) {
            int64_t pk = ps_partkey[idx];
            if (pk >= 0 && pk <= max_partkey) {
                atomicMinDouble(&min_cost[pk], ps_supplycost[idx]);
            }
        }
    }
}

__global__ void candidate_mask_kernel(
    const int64_t* __restrict__ ps_partkey,
    const int64_t* __restrict__ ps_suppkey,
    const double* __restrict__ ps_supplycost,
    const uint8_t* __restrict__ supp_is_eu,
    const uint8_t* __restrict__ part_is_qualified,
    const double* __restrict__ min_cost,
    uint8_t* __restrict__ out_mask,
    int64_t n_partsupp,
    int64_t max_suppkey,
    int64_t max_partkey
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint8_t keep = static_cast<uint8_t>(0);

    if (idx < n_partsupp) {
        int64_t sk = ps_suppkey[idx];
        int64_t pk = ps_partkey[idx];

        if (sk >= 0 && sk <= max_suppkey &&
            pk >= 0 && pk <= max_partkey &&
            supp_is_eu[sk] &&
            part_is_qualified[pk]) {
            double c = ps_supplycost[idx];
            double m = min_cost[pk];
            keep = static_cast<uint8_t>(c == m);
        }
        out_mask[idx] = keep;
    }
}

static inline int blocks_for(int64_t n) {
    return static_cast<int>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
}

std::vector<torch::Tensor> q2_min_launcher(
    torch::Tensor ps_partkey,
    torch::Tensor ps_suppkey,
    torch::Tensor ps_supplycost,
    torch::Tensor eu_suppkeys,
    int64_t max_suppkey,
    int64_t max_partkey
) {
    TORCH_CHECK(ps_partkey.scalar_type() == torch::kInt64, "ps_partkey must be int64");
    TORCH_CHECK(ps_suppkey.scalar_type() == torch::kInt64, "ps_suppkey must be int64");
    TORCH_CHECK(ps_supplycost.scalar_type() == torch::kFloat64, "ps_supplycost must be float64");
    TORCH_CHECK(eu_suppkeys.scalar_type() == torch::kInt64, "eu_suppkeys must be int64");
    TORCH_CHECK(max_suppkey >= 0, "max_suppkey must be non-negative");
    TORCH_CHECK(max_partkey >= 0, "max_partkey must be non-negative");

    if (!ps_partkey.is_cuda()) ps_partkey = ps_partkey.cuda();
    if (!ps_suppkey.is_cuda()) ps_suppkey = ps_suppkey.cuda();
    if (!ps_supplycost.is_cuda()) ps_supplycost = ps_supplycost.cuda();
    if (!eu_suppkeys.is_cuda()) eu_suppkeys = eu_suppkeys.cuda();

    ps_partkey = ps_partkey.contiguous();
    ps_suppkey = ps_suppkey.contiguous();
    ps_supplycost = ps_supplycost.contiguous();
    eu_suppkeys = eu_suppkeys.contiguous();

    TORCH_CHECK(ps_partkey.numel() == ps_suppkey.numel(), "partsupp key columns length mismatch");
    TORCH_CHECK(ps_partkey.numel() == ps_supplycost.numel(), "partsupp cost column length mismatch");

    auto byte_opts = torch::TensorOptions().dtype(torch::kUInt8).device(ps_partkey.device());
    auto cost_opts = torch::TensorOptions().dtype(torch::kFloat64).device(ps_supplycost.device());

    torch::Tensor supp_is_eu = torch::zeros({max_suppkey + 1}, byte_opts);
    torch::Tensor min_cost = torch::full(
        {max_partkey + 1},
        std::numeric_limits<double>::infinity(),
        cost_opts
    );

    int64_t n_eu = eu_suppkeys.numel();
    if (n_eu > 0) {
        mark_int64_keys_kernel<<<blocks_for(n_eu), BLOCK_SIZE>>>(
            eu_suppkeys.data_ptr<int64_t>(),
            supp_is_eu.data_ptr<uint8_t>(),
            n_eu,
            max_suppkey
        );
    }

    int64_t n_ps = ps_partkey.numel();
    if (n_ps > 0 && n_eu > 0) {
        min_supplycost_kernel<<<blocks_for(n_ps), BLOCK_SIZE>>>(
            ps_partkey.data_ptr<int64_t>(),
            ps_suppkey.data_ptr<int64_t>(),
            ps_supplycost.data_ptr<double>(),
            supp_is_eu.data_ptr<uint8_t>(),
            min_cost.data_ptr<double>(),
            n_ps,
            max_suppkey,
            max_partkey
        );
    }

    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "q2_min_launcher CUDA error: ", cudaGetErrorString(err));
    return {min_cost, supp_is_eu};
}

torch::Tensor q2_mask_launcher(
    torch::Tensor ps_partkey,
    torch::Tensor ps_suppkey,
    torch::Tensor ps_supplycost,
    torch::Tensor qualified_partkeys,
    torch::Tensor min_cost,
    torch::Tensor supp_is_eu,
    int64_t max_suppkey,
    int64_t max_partkey
) {
    TORCH_CHECK(ps_partkey.scalar_type() == torch::kInt64, "ps_partkey must be int64");
    TORCH_CHECK(ps_suppkey.scalar_type() == torch::kInt64, "ps_suppkey must be int64");
    TORCH_CHECK(ps_supplycost.scalar_type() == torch::kFloat64, "ps_supplycost must be float64");
    TORCH_CHECK(qualified_partkeys.scalar_type() == torch::kInt64, "qualified_partkeys must be int64");
    TORCH_CHECK(min_cost.scalar_type() == torch::kFloat64, "min_cost must be float64");
    TORCH_CHECK(supp_is_eu.scalar_type() == torch::kUInt8, "supp_is_eu must be uint8");

    if (!ps_partkey.is_cuda()) ps_partkey = ps_partkey.cuda();
    if (!ps_suppkey.is_cuda()) ps_suppkey = ps_suppkey.cuda();
    if (!ps_supplycost.is_cuda()) ps_supplycost = ps_supplycost.cuda();
    if (!qualified_partkeys.is_cuda()) qualified_partkeys = qualified_partkeys.cuda();
    if (!min_cost.is_cuda()) min_cost = min_cost.cuda();
    if (!supp_is_eu.is_cuda()) supp_is_eu = supp_is_eu.cuda();

    ps_partkey = ps_partkey.contiguous();
    ps_suppkey = ps_suppkey.contiguous();
    ps_supplycost = ps_supplycost.contiguous();
    qualified_partkeys = qualified_partkeys.contiguous();
    min_cost = min_cost.contiguous();
    supp_is_eu = supp_is_eu.contiguous();

    TORCH_CHECK(ps_partkey.numel() == ps_suppkey.numel(), "partsupp key columns length mismatch");
    TORCH_CHECK(ps_partkey.numel() == ps_supplycost.numel(), "partsupp cost column length mismatch");

    auto byte_opts = torch::TensorOptions().dtype(torch::kUInt8).device(ps_partkey.device());
    torch::Tensor part_is_qualified = torch::zeros({max_partkey + 1}, byte_opts);
    torch::Tensor out_mask = torch::zeros({ps_partkey.numel()}, byte_opts);

    int64_t n_qp = qualified_partkeys.numel();
    if (n_qp > 0) {
        mark_int64_keys_kernel<<<blocks_for(n_qp), BLOCK_SIZE>>>(
            qualified_partkeys.data_ptr<int64_t>(),
            part_is_qualified.data_ptr<uint8_t>(),
            n_qp,
            max_partkey
        );
    }

    int64_t n_ps = ps_partkey.numel();
    if (n_ps > 0 && n_qp > 0) {
        candidate_mask_kernel<<<blocks_for(n_ps), BLOCK_SIZE>>>(
            ps_partkey.data_ptr<int64_t>(),
            ps_suppkey.data_ptr<int64_t>(),
            ps_supplycost.data_ptr<double>(),
            supp_is_eu.data_ptr<uint8_t>(),
            part_is_qualified.data_ptr<uint8_t>(),
            min_cost.data_ptr<double>(),
            out_mask.data_ptr<uint8_t>(),
            n_ps,
            max_suppkey,
            max_partkey
        );
    }

    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "q2_mask_launcher CUDA error: ", cudaGetErrorString(err));
    return out_mask;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q2_min_launcher", &q2_min_launcher, "TPC-H Q2 European per-part minimum supply cost (CUDA)");
    m.def("q2_mask_launcher", &q2_mask_launcher, "TPC-H Q2 minimum-cost qualified partsupp mask (CUDA)");
}
'''


def _load_cuda() -> Any:
    """Compile the CUDA extension once at module import; kernels scan partsupp on GPU."""
    tmpdir = tempfile.mkdtemp(prefix="q2_cuda_")
    cu_path = os.path.join(tmpdir, "_q2_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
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


_EXT = _load_cuda()


def _cupy_from_torch(tensor: torch.Tensor) -> cp.ndarray:
    """Create a CuPy view of a CUDA torch tensor through DLPack without copying."""
    try:
        return cp.from_dlpack(tensor)
    except TypeError:
        return cp.from_dlpack(torch.utils.dlpack.to_dlpack(tensor))


def _empty_result(
    df_supplier: cudf.DataFrame,
    df_nation: cudf.DataFrame,
    df_part: cudf.DataFrame,
) -> cudf.DataFrame:
    """Build an empty cuDF result with the exact SELECT column order and source dtypes."""
    out = cudf.DataFrame()
    out["s_acctbal"] = df_supplier["s_acctbal"].iloc[:0].reset_index(drop=True)
    out["s_name"] = df_supplier["s_name"].iloc[:0].reset_index(drop=True)
    out["n_name"] = df_nation["n_name"].iloc[:0].reset_index(drop=True)
    out["p_partkey"] = df_part["p_partkey"].iloc[:0].reset_index(drop=True)
    out["p_mfgr"] = df_part["p_mfgr"].iloc[:0].reset_index(drop=True)
    out["s_address"] = df_supplier["s_address"].iloc[:0].reset_index(drop=True)
    out["s_phone"] = df_supplier["s_phone"].iloc[:0].reset_index(drop=True)
    out["s_comment"] = df_supplier["s_comment"].iloc[:0].reset_index(drop=True)
    return out


def _query_core(
    ps_partkey: torch.Tensor,
    ps_suppkey: torch.Tensor,
    ps_supplycost: torch.Tensor,
    eu_suppkeys: torch.Tensor,
    qualified_partkeys: torch.Tensor,
    max_suppkey: int,
    max_partkey: int,
) -> torch.Tensor:
    """
    Run the bulk Q2 numeric hot path on GPU CUDA.

    The CUDA path replaces the reference cuDF groupby/min and large intermediate joins over
    partsupp. It performs two coalesced partsupp scans: first computes min supply cost per
    part among European suppliers with one atomic min per qualifying row, then emits a compact
    byte mask only for rows whose supplier is European, part is already string-qualified by
    cuDF, and cost equals the per-part minimum.
    """
    min_cost, supp_is_eu = _EXT.q2_min_launcher(
        ps_partkey,
        ps_suppkey,
        ps_supplycost,
        eu_suppkeys,
        int(max_suppkey),
        int(max_partkey),
    )
    return _EXT.q2_mask_launcher(
        ps_partkey,
        ps_suppkey,
        ps_supplycost,
        qualified_partkeys,
        min_cost,
        supp_is_eu,
        int(max_suppkey),
        int(max_partkey),
    )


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
        WHERE p_partkey = ps_partkey AND s_suppkey = ps_suppkey
          AND p_size = 15 AND p_type LIKE '%BRASS'
          AND s_nationkey = n_nationkey AND n_regionkey = r_regionkey
          AND r_name = 'EUROPE'
          AND ps_supplycost = (
              SELECT min(ps_supplycost)
              FROM partsupp, supplier, nation, region
              WHERE p_partkey = ps_partkey AND s_suppkey = ps_suppkey
                AND s_nationkey = n_nationkey AND n_regionkey = r_regionkey
                AND r_name = 'EUROPE')
        ORDER BY s_acctbal DESC, n_name, s_name, p_partkey
        LIMIT 100;

    Description:
        TPC-H Q2. cuDF handles small dimension filtering, string suffix filtering, final
        joins, projection, and ordering. The memory-bound partsupp hot path runs in fused
        hand-written CUDA: it scans the 8M-row partsupp table to compute European per-part
        minimum supply costs and then directly produces the candidate-row mask for already
        qualified parts. This avoids materializing ps_eu, avoids a large cuDF groupby, and
        removes several intermediate joins from the reference pipeline while preserving the
        exact final cuDF schema and ordering.

    Params:
        tables (dict[str, cudf.DataFrame]): TPC-H input tables.
        size_val (int): part size filter.
        type_suffix (str): suffix for p_type LIKE match.
        region_name (str): region filter literal.
        limit (int): number of sorted rows to return.
    """
    df_part = tables["part"].reset_index(drop=True)
    df_supplier = tables["supplier"].reset_index(drop=True)
    df_partsupp = tables["partsupp"].reset_index(drop=True)
    df_nation = tables["nation"].reset_index(drop=True)
    df_region = tables["region"].reset_index(drop=True)

    region_mask = (df_region["r_name"] == region_name).fillna(False)
    eu_region_keys = df_region["r_regionkey"][region_mask].to_arrow().to_pylist()

    if len(eu_region_keys) == 0:
        return _empty_result(df_supplier, df_nation, df_part)

    nation_eu = df_nation[df_nation["n_regionkey"].isin(eu_region_keys)].reset_index(drop=True)
    nation_eu_clean = cudf.DataFrame()
    nation_eu_clean["n_nationkey"] = nation_eu["n_nationkey"].reset_index(drop=True)
    nation_eu_clean["n_name"] = nation_eu["n_name"].reset_index(drop=True)

    if len(nation_eu_clean) == 0:
        return _empty_result(df_supplier, df_nation, df_part)

    supp_eu_named = df_supplier.merge(
        nation_eu_clean,
        left_on="s_nationkey",
        right_on="n_nationkey",
        how="inner",
    ).reset_index(drop=True)

    if len(supp_eu_named) == 0:
        return _empty_result(df_supplier, df_nation, df_part)

    supp_cols = cudf.DataFrame()
    supp_cols["s_suppkey"] = supp_eu_named["s_suppkey"].reset_index(drop=True)
    supp_cols["s_name"] = supp_eu_named["s_name"].reset_index(drop=True)
    supp_cols["s_address"] = supp_eu_named["s_address"].reset_index(drop=True)
    supp_cols["s_phone"] = supp_eu_named["s_phone"].reset_index(drop=True)
    supp_cols["s_acctbal"] = supp_eu_named["s_acctbal"].reset_index(drop=True)
    supp_cols["s_comment"] = supp_eu_named["s_comment"].reset_index(drop=True)
    supp_cols["s_nationkey"] = supp_eu_named["s_nationkey"].reset_index(drop=True)
    supp_cols["n_nationkey"] = supp_eu_named["n_nationkey"].reset_index(drop=True)
    supp_cols["n_name"] = supp_eu_named["n_name"].reset_index(drop=True)
    supp_eu_named = supp_cols

    parts_f = df_part[df_part["p_size"] == size_val].reset_index(drop=True)
    parts_f = parts_f[parts_f["p_type"].str.endswith(type_suffix)].reset_index(drop=True)

    if len(parts_f) == 0:
        return _empty_result(df_supplier, df_nation, df_part)

    parts_clean = cudf.DataFrame()
    parts_clean["p_partkey"] = parts_f["p_partkey"].reset_index(drop=True)
    parts_clean["p_mfgr"] = parts_f["p_mfgr"].reset_index(drop=True)

    ps_partkey_t = torch.as_tensor(df_partsupp["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_suppkey_t = torch.as_tensor(df_partsupp["ps_suppkey"].to_cupy(), dtype=torch.int64)
    ps_supplycost_t = torch.as_tensor(df_partsupp["ps_supplycost"].to_cupy(), dtype=torch.float64)
    eu_suppkeys_t = torch.as_tensor(supp_eu_named["s_suppkey"].to_cupy(), dtype=torch.int64)
    qualified_partkeys_t = torch.as_tensor(parts_clean["p_partkey"].to_cupy(), dtype=torch.int64)

    max_suppkey = int(max(df_supplier["s_suppkey"].max(), df_partsupp["ps_suppkey"].max()))
    max_partkey = int(max(df_part["p_partkey"].max(), df_partsupp["ps_partkey"].max()))

    mask_t = _query_core(
        ps_partkey_t,
        ps_suppkey_t,
        ps_supplycost_t,
        eu_suppkeys_t,
        qualified_partkeys_t,
        max_suppkey,
        max_partkey,
    )
    torch.cuda.synchronize()

    mask_cp = _cupy_from_torch(mask_t).view(cp.bool_)
    mask_s = cudf.Series(mask_cp)

    cand_ps_raw = df_partsupp[mask_s].reset_index(drop=True)

    if len(cand_ps_raw) == 0:
        return _empty_result(df_supplier, df_nation, df_part)

    cand_clean = cudf.DataFrame()
    cand_clean["ps_suppkey"] = cand_ps_raw["ps_suppkey"].reset_index(drop=True)
    cand_clean["p_partkey"] = cand_ps_raw["ps_partkey"].reset_index(drop=True)

    cand_parts = cand_clean.merge(parts_clean, on="p_partkey", how="inner").reset_index(drop=True)

    if len(cand_parts) == 0:
        return _empty_result(df_supplier, df_nation, df_part)

    result = cand_parts.merge(
        supp_eu_named,
        left_on="ps_suppkey",
        right_on="s_suppkey",
        how="inner",
    ).reset_index(drop=True)

    final = cudf.DataFrame()
    final["s_acctbal"] = result["s_acctbal"].reset_index(drop=True)
    final["s_name"] = result["s_name"].reset_index(drop=True)
    final["n_name"] = result["n_name"].reset_index(drop=True)
    final["p_partkey"] = result["p_partkey"].reset_index(drop=True)
    final["p_mfgr"] = result["p_mfgr"].reset_index(drop=True)
    final["s_address"] = result["s_address"].reset_index(drop=True)
    final["s_phone"] = result["s_phone"].reset_index(drop=True)
    final["s_comment"] = result["s_comment"].reset_index(drop=True)

    final = final.sort_values(
        by=["s_acctbal", "n_name", "s_name", "p_partkey"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)

    k = max(0, min(int(limit), len(final)))
    return final.iloc[:k].reset_index(drop=True)
