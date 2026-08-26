import os
import tempfile
from typing import Any

import cupy as cp
import cudf
import torch
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <vector>
#include <limits>

#define BLOCK_SIZE 1024

#define CUDA_CHECK_LAST() do {                                      \
    cudaError_t err__ = cudaGetLastError();                         \
    TORCH_CHECK(err__ == cudaSuccess, cudaGetErrorString(err__));    \
} while (0)

__device__ __forceinline__ double atomicMinDoublePositive(double* address, double val) {
    unsigned long long int* addr_as_ull = reinterpret_cast<unsigned long long int*>(address);
    unsigned long long int old = *addr_as_ull;
    unsigned long long int assumed;
    while (true) {
        assumed = old;
        double old_val = __longlong_as_double(static_cast<long long>(assumed));
        if (old_val <= val) {
            break;
        }
        old = atomicCAS(
            addr_as_ull,
            assumed,
            static_cast<unsigned long long int>(__double_as_longlong(val))
        );
        if (old == assumed) {
            break;
        }
    }
    return __longlong_as_double(static_cast<long long>(old));
}

__global__ void mark_i64_keys_kernel(
    const int64_t* __restrict__ keys,
    int64_t n_keys,
    uint8_t* __restrict__ map,
    int64_t map_size
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_keys) {
        int64_t k = keys[idx];
        if (k >= 0 && k < map_size) {
            map[k] = static_cast<uint8_t>(1);
        }
    }
}

__global__ void init_double_kernel(
    double* __restrict__ out,
    int64_t n,
    double value
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = value;
    }
}

__global__ void q2_min_cost_kernel(
    const int64_t* __restrict__ ps_partkey,
    const int64_t* __restrict__ ps_suppkey,
    const double* __restrict__ ps_supplycost,
    const uint8_t* __restrict__ eu_supp_map,
    int64_t supp_map_size,
    double* __restrict__ min_cost_by_part,
    int64_t part_map_size,
    int64_t n_ps
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_ps) {
        int64_t sk = ps_suppkey[idx];
        if (sk >= 0 && sk < supp_map_size && eu_supp_map[sk] != 0) {
            int64_t pk = ps_partkey[idx];
            if (pk >= 0 && pk < part_map_size) {
                double cost = ps_supplycost[idx];
                atomicMinDoublePositive(&min_cost_by_part[pk], cost);
            }
        }
    }
}

__global__ void q2_emit_candidates_kernel(
    const int64_t* __restrict__ ps_partkey,
    const int64_t* __restrict__ ps_suppkey,
    const double* __restrict__ ps_supplycost,
    const uint8_t* __restrict__ eu_supp_map,
    int64_t supp_map_size,
    const uint8_t* __restrict__ qual_part_map,
    const double* __restrict__ min_cost_by_part,
    int64_t part_map_size,
    int64_t* __restrict__ out_partkey,
    int64_t* __restrict__ out_suppkey,
    unsigned long long* __restrict__ out_count,
    int64_t n_ps
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_ps) {
        int64_t sk = ps_suppkey[idx];
        if (sk < 0 || sk >= supp_map_size || eu_supp_map[sk] == 0) {
            return;
        }

        int64_t pk = ps_partkey[idx];
        if (pk < 0 || pk >= part_map_size || qual_part_map[pk] == 0) {
            return;
        }

        double cost = ps_supplycost[idx];
        double min_cost = min_cost_by_part[pk];
        if (cost == min_cost) {
            unsigned long long pos = atomicAdd(out_count, 1ULL);
            out_partkey[pos] = pk;
            out_suppkey[pos] = sk;
        }
    }
}

std::vector<torch::Tensor> q2_launcher(
    torch::Tensor ps_partkey,
    torch::Tensor ps_suppkey,
    torch::Tensor ps_supplycost,
    torch::Tensor eu_suppkeys,
    torch::Tensor qual_partkeys,
    int64_t max_suppkey,
    int64_t max_partkey
) {
    TORCH_CHECK(max_suppkey >= 0, "max_suppkey must be non-negative");
    TORCH_CHECK(max_partkey >= 0, "max_partkey must be non-negative");

    if (!ps_partkey.is_cuda()) ps_partkey = ps_partkey.cuda();
    if (!ps_suppkey.is_cuda()) ps_suppkey = ps_suppkey.cuda();
    if (!ps_supplycost.is_cuda()) ps_supplycost = ps_supplycost.cuda();
    if (!eu_suppkeys.is_cuda()) eu_suppkeys = eu_suppkeys.cuda();
    if (!qual_partkeys.is_cuda()) qual_partkeys = qual_partkeys.cuda();

    ps_partkey = ps_partkey.contiguous();
    ps_suppkey = ps_suppkey.contiguous();
    ps_supplycost = ps_supplycost.contiguous();
    eu_suppkeys = eu_suppkeys.contiguous();
    qual_partkeys = qual_partkeys.contiguous();

    TORCH_CHECK(ps_partkey.scalar_type() == torch::kInt64, "ps_partkey must be int64");
    TORCH_CHECK(ps_suppkey.scalar_type() == torch::kInt64, "ps_suppkey must be int64");
    TORCH_CHECK(eu_suppkeys.scalar_type() == torch::kInt64, "eu_suppkeys must be int64");
    TORCH_CHECK(qual_partkeys.scalar_type() == torch::kInt64, "qual_partkeys must be int64");
    TORCH_CHECK(ps_supplycost.scalar_type() == torch::kFloat64, "ps_supplycost must be float64");

    int64_t n_ps = ps_partkey.numel();
    int64_t supp_map_size = max_suppkey + 1;
    int64_t part_map_size = max_partkey + 1;

    auto byte_opts = torch::TensorOptions().dtype(torch::kUInt8).device(ps_partkey.device());
    auto i64_opts = torch::TensorOptions().dtype(torch::kInt64).device(ps_partkey.device());
    auto u64_opts = torch::TensorOptions().dtype(torch::kUInt64).device(ps_partkey.device());
    auto f64_opts = torch::TensorOptions().dtype(torch::kFloat64).device(ps_partkey.device());

    torch::Tensor eu_supp_map = torch::zeros({supp_map_size}, byte_opts);
    torch::Tensor qual_part_map = torch::zeros({part_map_size}, byte_opts);
    torch::Tensor min_cost_by_part = torch::empty({part_map_size}, f64_opts);

    int64_t n_eu = eu_suppkeys.numel();
    int64_t n_qual = qual_partkeys.numel();

    int blocks_init = static_cast<int>((part_map_size + BLOCK_SIZE - 1) / BLOCK_SIZE);
    init_double_kernel<<<blocks_init, BLOCK_SIZE>>>(
        min_cost_by_part.data_ptr<double>(),
        part_map_size,
        std::numeric_limits<double>::infinity()
    );
    CUDA_CHECK_LAST();

    if (n_eu > 0) {
        int blocks_eu = static_cast<int>((n_eu + BLOCK_SIZE - 1) / BLOCK_SIZE);
        mark_i64_keys_kernel<<<blocks_eu, BLOCK_SIZE>>>(
            eu_suppkeys.data_ptr<int64_t>(),
            n_eu,
            eu_supp_map.data_ptr<uint8_t>(),
            supp_map_size
        );
        CUDA_CHECK_LAST();
    }

    if (n_qual > 0) {
        int blocks_qual = static_cast<int>((n_qual + BLOCK_SIZE - 1) / BLOCK_SIZE);
        mark_i64_keys_kernel<<<blocks_qual, BLOCK_SIZE>>>(
            qual_partkeys.data_ptr<int64_t>(),
            n_qual,
            qual_part_map.data_ptr<uint8_t>(),
            part_map_size
        );
        CUDA_CHECK_LAST();
    }

    torch::Tensor out_partkey = torch::empty({n_ps}, i64_opts);
    torch::Tensor out_suppkey = torch::empty({n_ps}, i64_opts);
    torch::Tensor out_count = torch::zeros({1}, u64_opts);

    if (n_ps > 0 && n_eu > 0 && n_qual > 0) {
        int blocks_ps = static_cast<int>((n_ps + BLOCK_SIZE - 1) / BLOCK_SIZE);

        q2_min_cost_kernel<<<blocks_ps, BLOCK_SIZE>>>(
            ps_partkey.data_ptr<int64_t>(),
            ps_suppkey.data_ptr<int64_t>(),
            ps_supplycost.data_ptr<double>(),
            eu_supp_map.data_ptr<uint8_t>(),
            supp_map_size,
            min_cost_by_part.data_ptr<double>(),
            part_map_size,
            n_ps
        );
        CUDA_CHECK_LAST();

        q2_emit_candidates_kernel<<<blocks_ps, BLOCK_SIZE>>>(
            ps_partkey.data_ptr<int64_t>(),
            ps_suppkey.data_ptr<int64_t>(),
            ps_supplycost.data_ptr<double>(),
            eu_supp_map.data_ptr<uint8_t>(),
            supp_map_size,
            qual_part_map.data_ptr<uint8_t>(),
            min_cost_by_part.data_ptr<double>(),
            part_map_size,
            out_partkey.data_ptr<int64_t>(),
            out_suppkey.data_ptr<int64_t>(),
            reinterpret_cast<unsigned long long*>(out_count.data_ptr<uint64_t>()),
            n_ps
        );
        CUDA_CHECK_LAST();
    }

    unsigned long long h_count = 0ULL;
    cudaError_t err = cudaMemcpy(
        &h_count,
        out_count.data_ptr<uint64_t>(),
        sizeof(unsigned long long),
        cudaMemcpyDeviceToHost
    );
    TORCH_CHECK(err == cudaSuccess, cudaGetErrorString(err));

    int64_t final_count = static_cast<int64_t>(h_count);
    TORCH_CHECK(final_count <= n_ps, "candidate count exceeded input row count");

    return {
        out_partkey.narrow(0, 0, final_count),
        out_suppkey.narrow(0, 0, final_count)
    };
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q2_launcher", &q2_launcher, "TPC-H Q2 partsupp min-cost candidate scan (CUDA)");
}
'''


def _load_cuda() -> Any:
    """Compile the CUDA extension from the embedded .cu source for H100 (sm_90)."""
    tmpdir = tempfile.mkdtemp(prefix="q2_cuda_")
    cu_path = os.path.join(tmpdir, "_q2_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q2_cuda_ext_h100",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


_EXT: Any = _load_cuda()


def _torch_i64_from_series(s: cudf.Series) -> torch.Tensor:
    """Return a CUDA int64 torch tensor sharing the cuDF/CuPy column buffer when possible."""
    return torch.as_tensor(s.to_cupy(), dtype=torch.int64)


def _torch_f64_from_series(s: cudf.Series) -> torch.Tensor:
    """Return a CUDA float64 torch tensor for decimal-like numeric columns."""
    return torch.as_tensor(s.to_cupy(), dtype=torch.float64)


def _torch_to_cudf_series(t: torch.Tensor) -> cudf.Series:
    """Wrap a CUDA torch tensor as a cuDF Series through DLPack/CuPy without a host copy."""
    return cudf.Series(cp.from_dlpack(t.contiguous()))


def _series_max_int(s: cudf.Series) -> int:
    """Compute a Python int max for key-map sizing; used only for metadata, not the scan hot path."""
    if len(s) == 0:
        return -1
    return int(s.max())


def _empty_result(
    df_supplier: cudf.DataFrame,
    df_nation: cudf.DataFrame,
    df_part: cudf.DataFrame,
) -> cudf.DataFrame:
    """Create an empty result with the exact SELECT column order and source dtypes."""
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
    qual_partkeys: torch.Tensor,
    max_suppkey: int,
    max_partkey: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    CUDA hot path for Q2.

    Runs two coalesced scans of partsupp on the GPU: first computes per-part minimum
    supply cost among European suppliers with a double atomic min, then emits only
    rows whose part is qualifying and whose cost equals that minimum.  This replaces
    the reference cuDF filter + groupby + join chain over partsupp with fused CUDA
    passes and avoids materializing the large European partsupp intermediate.
    """
    cand_partkey, cand_suppkey = _EXT.q2_launcher(
        ps_partkey,
        ps_suppkey,
        ps_supplycost,
        eu_suppkeys,
        qual_partkeys,
        int(max_suppkey),
        int(max_partkey),
    )
    return cand_partkey, cand_suppkey


def run_query(
    tables: dict[str, cudf.DataFrame],
    size_val: int = 15,
    type_suffix: str = "BRASS",
    region_name: str = "EUROPE",
    limit: int = 100,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT s_acctbal, s_name, n_name, p_partkey, p_mfgr, s_address, s_phone, s_comment
        FROM part, supplier, partsupp, nation, region
        WHERE p_partkey = ps_partkey AND s_suppkey = ps_suppkey AND p_size = 15
          AND p_type LIKE '%BRASS' AND s_nationkey = n_nationkey
          AND n_regionkey = r_regionkey AND r_name = 'EUROPE'
          AND ps_supplycost = (
              SELECT min(ps_supplycost)
              FROM partsupp, supplier, nation, region
              WHERE p_partkey = ps_partkey AND s_suppkey = ps_suppkey
                AND s_nationkey = n_nationkey AND n_regionkey = r_regionkey
                AND r_name = 'EUROPE')
        ORDER BY s_acctbal DESC, n_name, s_name, p_partkey
        LIMIT 100;

    Description:
        TPC-H Q2. cuDF handles string predicates, small dimension filtering, final
        joins, and final ORDER BY.  The large partsupp hot path runs in hand-written
        CUDA: supplier/part membership maps are built on GPU, partsupp is scanned
        to compute European per-part minimum supply cost, and a second fused scan
        emits only minimum-cost candidate rows.  This is faster for the memory-bound
        scan/groupby portion because it avoids large temporary DataFrames and replaces
        cuDF filter/groupby/join round-trips with compact coalesced CUDA passes.

    Params:
        tables (dict[str, cudf.DataFrame]): Input TPC-H tables keyed by table name.
        size_val (int): Part size filter.
        type_suffix (str): Suffix for p_type LIKE match.
        region_name (str): Region filter literal.
        limit (int): Number of rows to return.
    """
    df_part = tables["part"].reset_index(drop=True)
    df_supplier = tables["supplier"].reset_index(drop=True)
    df_partsupp = tables["partsupp"].reset_index(drop=True)
    df_nation = tables["nation"].reset_index(drop=True)
    df_region = tables["region"].reset_index(drop=True)

    if limit <= 0:
        return _empty_result(df_supplier, df_nation, df_part)

    region_mask = (df_region["r_name"] == region_name).fillna(False)
    eu_region_keys = df_region["r_regionkey"][region_mask].to_arrow().to_pylist()
    if len(eu_region_keys) == 0:
        return _empty_result(df_supplier, df_nation, df_part)

    nation_eu = df_nation[df_nation["n_regionkey"].isin(eu_region_keys)].reset_index(drop=True)
    if len(nation_eu) == 0:
        return _empty_result(df_supplier, df_nation, df_part)

    nation_eu_clean = cudf.DataFrame()
    nation_eu_clean["n_nationkey"] = nation_eu["n_nationkey"].reset_index(drop=True)
    nation_eu_clean["n_name"] = nation_eu["n_name"].reset_index(drop=True)

    eu_nation_keys = nation_eu_clean["n_nationkey"].to_arrow().to_pylist()
    supp_eu = df_supplier[df_supplier["s_nationkey"].isin(eu_nation_keys)].reset_index(drop=True)
    if len(supp_eu) == 0:
        return _empty_result(df_supplier, df_nation, df_part)

    supp_eu_clean = cudf.DataFrame()
    supp_eu_clean["s_suppkey"] = supp_eu["s_suppkey"].reset_index(drop=True)
    supp_eu_clean["s_name"] = supp_eu["s_name"].reset_index(drop=True)
    supp_eu_clean["s_address"] = supp_eu["s_address"].reset_index(drop=True)
    supp_eu_clean["s_phone"] = supp_eu["s_phone"].reset_index(drop=True)
    supp_eu_clean["s_acctbal"] = supp_eu["s_acctbal"].reset_index(drop=True)
    supp_eu_clean["s_comment"] = supp_eu["s_comment"].reset_index(drop=True)
    supp_eu_clean["s_nationkey"] = supp_eu["s_nationkey"].reset_index(drop=True)

    supp_eu_named = supp_eu_clean.merge(
        nation_eu_clean,
        left_on="s_nationkey",
        right_on="n_nationkey",
        how="inner",
    ).reset_index(drop=True)

    parts_f = df_part[df_part["p_size"] == size_val].reset_index(drop=True)
    parts_f = parts_f[parts_f["p_type"].str.endswith(type_suffix)].reset_index(drop=True)
    if len(parts_f) == 0:
        return _empty_result(df_supplier, df_nation, df_part)

    parts_clean = cudf.DataFrame()
    parts_clean["p_partkey"] = parts_f["p_partkey"].reset_index(drop=True)
    parts_clean["p_mfgr"] = parts_f["p_mfgr"].reset_index(drop=True)

    max_suppkey = max(_series_max_int(df_supplier["s_suppkey"]), _series_max_int(df_partsupp["ps_suppkey"]))
    max_partkey = max(_series_max_int(df_part["p_partkey"]), _series_max_int(df_partsupp["ps_partkey"]))
    if max_suppkey < 0 or max_partkey < 0 or len(df_partsupp) == 0:
        return _empty_result(df_supplier, df_nation, df_part)

    ps_partkey_t = _torch_i64_from_series(df_partsupp["ps_partkey"])
    ps_suppkey_t = _torch_i64_from_series(df_partsupp["ps_suppkey"])
    ps_supplycost_t = _torch_f64_from_series(df_partsupp["ps_supplycost"])
    eu_suppkeys_t = _torch_i64_from_series(supp_eu_clean["s_suppkey"])
    qual_partkeys_t = _torch_i64_from_series(parts_clean["p_partkey"])

    cand_partkey_t, cand_suppkey_t = _query_core(
        ps_partkey_t,
        ps_suppkey_t,
        ps_supplycost_t,
        eu_suppkeys_t,
        qual_partkeys_t,
        max_suppkey,
        max_partkey,
    )

    if int(cand_partkey_t.numel()) == 0:
        return _empty_result(df_supplier, df_nation, df_part)

    cand = cudf.DataFrame()
    cand["p_partkey"] = _torch_to_cudf_series(cand_partkey_t)
    cand["ps_suppkey"] = _torch_to_cudf_series(cand_suppkey_t)

    cand_with_part = cand.merge(parts_clean, on="p_partkey", how="inner").reset_index(drop=True)
    if len(cand_with_part) == 0:
        return _empty_result(df_supplier, df_nation, df_part)

    cand_clean = cudf.DataFrame()
    cand_clean["ps_suppkey"] = cand_with_part["ps_suppkey"].reset_index(drop=True)
    cand_clean["p_partkey"] = cand_with_part["p_partkey"].reset_index(drop=True)
    cand_clean["p_mfgr"] = cand_with_part["p_mfgr"].reset_index(drop=True)

    result = cand_clean.merge(
        supp_eu_named,
        left_on="ps_suppkey",
        right_on="s_suppkey",
        how="inner",
    ).reset_index(drop=True)

    if len(result) == 0:
        return _empty_result(df_supplier, df_nation, df_part)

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

    return final.iloc[: int(limit)].reset_index(drop=True)
