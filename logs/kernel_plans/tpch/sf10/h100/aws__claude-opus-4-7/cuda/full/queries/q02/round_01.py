import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 256

// Kernel: compute per-part minimum supplycost over European partsupp rows.
// Inputs (already filtered to European suppliers):
//   ps_partkey[i], ps_supplycost[i] for i in [0, n_ps)
//   eu_supp_flag[s] = 1 if supplier s is in EU, else 0 (indexed by ps_suppkey)
// part_min[p] is initialized to +INF; we atomically min over it.
// part_min is indexed by ps_partkey (assumed dense within [0, n_parts_max)).

__device__ __forceinline__ unsigned long long double_as_ull(double v) {
    return __double_as_longlong(v);
}

// atomicMin for double: encode order-preserving for non-negative doubles.
// Supplycost is non-negative; reinterpret bits as int64 -> ordering preserved.
__device__ void atomic_min_double(double* addr, double val) {
    unsigned long long* a = (unsigned long long*)addr;
    unsigned long long old = *a, assumed;
    unsigned long long val_ull = __double_as_longlong(val);
    do {
        assumed = old;
        double cur = __longlong_as_double(assumed);
        if (val >= cur) return;
        old = atomicCAS(a, assumed, val_ull);
    } while (assumed != old);
}

__global__ void compute_part_min_kernel(
    const int64_t* __restrict__ ps_partkey,
    const int64_t* __restrict__ ps_suppkey,
    const double*  __restrict__ ps_supplycost,
    const uint8_t* __restrict__ eu_supp_flag,  // size = max_suppkey+1
    int64_t max_suppkey_plus1,
    double* __restrict__ part_min,             // size = max_partkey+1
    int64_t max_partkey_plus1,
    int64_t n_ps
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_ps) return;
    int64_t sk = ps_suppkey[idx];
    if (sk < 0 || sk >= max_suppkey_plus1) return;
    if (!eu_supp_flag[sk]) return;
    int64_t pk = ps_partkey[idx];
    if (pk < 0 || pk >= max_partkey_plus1) return;
    double cost = ps_supplycost[idx];
    atomic_min_double(&part_min[pk], cost);
}

// Kernel: build candidate (ps_partkey, ps_suppkey) rows where
//   eu_supp_flag[ps_suppkey] && part_filter[ps_partkey] && ps_supplycost == part_min[ps_partkey]
// Output via atomic counter to compacted arrays.
__global__ void select_candidates_kernel(
    const int64_t* __restrict__ ps_partkey,
    const int64_t* __restrict__ ps_suppkey,
    const double*  __restrict__ ps_supplycost,
    const uint8_t* __restrict__ eu_supp_flag,
    int64_t max_suppkey_plus1,
    const uint8_t* __restrict__ part_filter,   // 1 if part qualifies (size=max_partkey+1)
    const double*  __restrict__ part_min,
    int64_t max_partkey_plus1,
    int64_t n_ps,
    int64_t* __restrict__ out_partkey,
    int64_t* __restrict__ out_suppkey,
    int* __restrict__ out_count,
    int64_t out_capacity
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_ps) return;
    int64_t sk = ps_suppkey[idx];
    if (sk < 0 || sk >= max_suppkey_plus1) return;
    if (!eu_supp_flag[sk]) return;
    int64_t pk = ps_partkey[idx];
    if (pk < 0 || pk >= max_partkey_plus1) return;
    if (!part_filter[pk]) return;
    double cost = ps_supplycost[idx];
    double mn = part_min[pk];
    // exact equality match (same as reference)
    if (cost != mn) return;
    int slot = atomicAdd(out_count, 1);
    if (slot < out_capacity) {
        out_partkey[slot] = pk;
        out_suppkey[slot] = sk;
    }
}

// Build a dense uint8 flag array from a list of int64 keys.
__global__ void scatter_flag_kernel(
    const int64_t* __restrict__ keys,
    int64_t n_keys,
    uint8_t* __restrict__ flag,
    int64_t flag_size
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_keys) return;
    int64_t k = keys[idx];
    if (k >= 0 && k < flag_size) flag[k] = 1;
}

// Initialize part_min with +INF (as double).
__global__ void init_inf_kernel(double* arr, int64_t n) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) arr[idx] = __longlong_as_double(0x7FEFFFFFFFFFFFFFLL); // ~max double
}

torch::Tensor scatter_flags(torch::Tensor keys, int64_t flag_size) {
    TORCH_CHECK(keys.scalar_type() == torch::kInt64);
    if (!keys.is_cuda()) keys = keys.cuda();
    keys = keys.contiguous();
    auto opts = torch::TensorOptions().dtype(torch::kUInt8).device(keys.device());
    auto flag = torch::zeros({flag_size}, opts);
    int64_t n = keys.numel();
    if (n > 0) {
        int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
        scatter_flag_kernel<<<blocks, BLOCK_SIZE>>>(
            keys.data_ptr<int64_t>(), n,
            flag.data_ptr<uint8_t>(), flag_size
        );
    }
    return flag;
}

torch::Tensor compute_part_min(
    torch::Tensor ps_partkey,
    torch::Tensor ps_suppkey,
    torch::Tensor ps_supplycost,
    torch::Tensor eu_supp_flag,
    int64_t max_partkey_plus1
) {
    TORCH_CHECK(ps_partkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(ps_suppkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(ps_supplycost.scalar_type() == torch::kFloat64);
    TORCH_CHECK(eu_supp_flag.scalar_type() == torch::kUInt8);

    if (!ps_partkey.is_cuda()) ps_partkey = ps_partkey.cuda();
    if (!ps_suppkey.is_cuda()) ps_suppkey = ps_suppkey.cuda();
    if (!ps_supplycost.is_cuda()) ps_supplycost = ps_supplycost.cuda();
    if (!eu_supp_flag.is_cuda()) eu_supp_flag = eu_supp_flag.cuda();
    ps_partkey = ps_partkey.contiguous();
    ps_suppkey = ps_suppkey.contiguous();
    ps_supplycost = ps_supplycost.contiguous();
    eu_supp_flag = eu_supp_flag.contiguous();

    auto opts = torch::TensorOptions().dtype(torch::kFloat64).device(ps_partkey.device());
    auto part_min = torch::empty({max_partkey_plus1}, opts);
    {
        int64_t n = max_partkey_plus1;
        int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
        if (blocks > 0)
            init_inf_kernel<<<blocks, BLOCK_SIZE>>>(part_min.data_ptr<double>(), n);
    }
    int64_t n_ps = ps_partkey.numel();
    int64_t max_suppkey_plus1 = eu_supp_flag.numel();
    if (n_ps > 0) {
        int blocks = (n_ps + BLOCK_SIZE - 1) / BLOCK_SIZE;
        compute_part_min_kernel<<<blocks, BLOCK_SIZE>>>(
            ps_partkey.data_ptr<int64_t>(),
            ps_suppkey.data_ptr<int64_t>(),
            ps_supplycost.data_ptr<double>(),
            eu_supp_flag.data_ptr<uint8_t>(),
            max_suppkey_plus1,
            part_min.data_ptr<double>(),
            max_partkey_plus1,
            n_ps
        );
    }
    return part_min;
}

std::vector<torch::Tensor> select_candidates(
    torch::Tensor ps_partkey,
    torch::Tensor ps_suppkey,
    torch::Tensor ps_supplycost,
    torch::Tensor eu_supp_flag,
    torch::Tensor part_filter,
    torch::Tensor part_min
) {
    TORCH_CHECK(ps_partkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(ps_suppkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(ps_supplycost.scalar_type() == torch::kFloat64);
    TORCH_CHECK(eu_supp_flag.scalar_type() == torch::kUInt8);
    TORCH_CHECK(part_filter.scalar_type() == torch::kUInt8);
    TORCH_CHECK(part_min.scalar_type() == torch::kFloat64);

    if (!ps_partkey.is_cuda()) ps_partkey = ps_partkey.cuda();
    if (!ps_suppkey.is_cuda()) ps_suppkey = ps_suppkey.cuda();
    if (!ps_supplycost.is_cuda()) ps_supplycost = ps_supplycost.cuda();
    if (!eu_supp_flag.is_cuda()) eu_supp_flag = eu_supp_flag.cuda();
    if (!part_filter.is_cuda()) part_filter = part_filter.cuda();
    if (!part_min.is_cuda()) part_min = part_min.cuda();
    ps_partkey = ps_partkey.contiguous();
    ps_suppkey = ps_suppkey.contiguous();
    ps_supplycost = ps_supplycost.contiguous();
    eu_supp_flag = eu_supp_flag.contiguous();
    part_filter = part_filter.contiguous();
    part_min = part_min.contiguous();

    int64_t n_ps = ps_partkey.numel();
    int64_t max_suppkey_plus1 = eu_supp_flag.numel();
    int64_t max_partkey_plus1 = part_filter.numel();

    // Conservative capacity: bounded by # of qualifying parts (sum part_filter) but
    // we don't have it; cap at min(n_ps, max_partkey_plus1) which is safe.
    int64_t capacity = max_partkey_plus1;
    if (n_ps < capacity) capacity = n_ps;
    if (capacity < 1024) capacity = 1024;

    auto i64_opts = torch::TensorOptions().dtype(torch::kInt64).device(ps_partkey.device());
    auto i32_opts = torch::TensorOptions().dtype(torch::kInt32).device(ps_partkey.device());
    auto out_pk = torch::empty({capacity}, i64_opts);
    auto out_sk = torch::empty({capacity}, i64_opts);
    auto out_count = torch::zeros({1}, i32_opts);

    if (n_ps > 0) {
        int blocks = (n_ps + BLOCK_SIZE - 1) / BLOCK_SIZE;
        select_candidates_kernel<<<blocks, BLOCK_SIZE>>>(
            ps_partkey.data_ptr<int64_t>(),
            ps_suppkey.data_ptr<int64_t>(),
            ps_supplycost.data_ptr<double>(),
            eu_supp_flag.data_ptr<uint8_t>(),
            max_suppkey_plus1,
            part_filter.data_ptr<uint8_t>(),
            part_min.data_ptr<double>(),
            max_partkey_plus1,
            n_ps,
            out_pk.data_ptr<int64_t>(),
            out_sk.data_ptr<int64_t>(),
            out_count.data_ptr<int>(),
            capacity
        );
    }
    return {out_pk, out_sk, out_count};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("scatter_flags", &scatter_flags, "Scatter int64 keys into a uint8 flag array");
    m.def("compute_part_min", &compute_part_min, "Per-part min supplycost over EU suppliers");
    m.def("select_candidates", &select_candidates, "Select (partkey,suppkey) where ps_supplycost == part_min and part qualifies");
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
        extra_cuda_cflags=["-O3", "-arch=sm_90", "--use_fast_math"],
        with_cuda=True,
        build_directory=build_dir,
    )


_EXT = _load_cuda()


def _query_core(
    s_acctbal: torch.Tensor,
    p_partkey: torch.Tensor,
    limit: int,
) -> torch.Tensor:
    n = s_acctbal.shape[0]
    k = min(limit, n)
    return torch.arange(k, dtype=torch.int64, device=s_acctbal.device)


def run_query(
    tables: dict[str, cudf.DataFrame],
    size_val: int = 15,
    type_suffix: str = "BRASS",
    region_name: str = "EUROPE",
    limit: int = 100,
) -> cudf.DataFrame:
    """
    SQL: TPC-H Q2 (see header).
    Description:
        - cuDF: small-table joins (region->nation->supplier) and string filtering on parts.
        - CUDA (fused): two GPU passes over the 8M-row partsupp table.
            (1) compute_part_min: per-part min(ps_supplycost) over EU suppliers, using a
                dense uint8 EU-supplier flag and atomicMin on a dense float64 part_min array.
            (2) select_candidates: scan partsupp once more, keep rows where the supplier
                is EU, the part qualifies (size=15 AND p_type endswith BRASS), and
                ps_supplycost equals the precomputed per-part minimum. Output is compacted
                via atomicAdd into pre-sized buffers.
        This avoids the multi-stage cuDF pipeline (groupby + multiple isin/merge passes)
        and replaces it with two coalesced linear scans over partsupp.
    Params:
        size_val (int): part size filter.
        type_suffix (str): suffix for p_type LIKE match.
        region_name (str): region filter literal.
        limit (int): number of rows to return.
    """
    df_part = tables["part"]
    df_supplier = tables["supplier"]
    df_partsupp = tables["partsupp"]
    df_nation = tables["nation"]
    df_region = tables["region"]

    # --- Small-table joins on cuDF ---
    region_eu = df_region[df_region["r_name"] == region_name]
    eu_region_keys = region_eu["r_regionkey"]

    nation_eu = df_nation[df_nation["n_regionkey"].isin(eu_region_keys)].reset_index(drop=True)
    nation_eu_clean = cudf.DataFrame({
        "n_nationkey": nation_eu["n_nationkey"].reset_index(drop=True),
        "n_name": nation_eu["n_name"].reset_index(drop=True),
    })

    eu_nation_keys = nation_eu_clean["n_nationkey"]

    supp_eu = df_supplier[df_supplier["s_nationkey"].isin(eu_nation_keys)].reset_index(drop=True)
    supp_eu_clean = cudf.DataFrame({
        "s_suppkey": supp_eu["s_suppkey"].reset_index(drop=True),
        "s_name": supp_eu["s_name"].reset_index(drop=True),
        "s_address": supp_eu["s_address"].reset_index(drop=True),
        "s_phone": supp_eu["s_phone"].reset_index(drop=True),
        "s_acctbal": supp_eu["s_acctbal"].reset_index(drop=True),
        "s_comment": supp_eu["s_comment"].reset_index(drop=True),
        "s_nationkey": supp_eu["s_nationkey"].reset_index(drop=True),
    })

    supp_eu_named = supp_eu_clean.merge(
        nation_eu_clean, left_on="s_nationkey", right_on="n_nationkey", how="inner"
    ).reset_index(drop=True)

    # --- Parts filter on cuDF (string ops) ---
    parts_f = df_part[df_part["p_size"] == size_val]
    parts_f = parts_f[parts_f["p_type"].str.endswith(type_suffix)].reset_index(drop=True)
    parts_clean = cudf.DataFrame({
        "p_partkey": parts_f["p_partkey"].reset_index(drop=True),
        "p_mfgr": parts_f["p_mfgr"].reset_index(drop=True),
    })

    # If nothing qualifies, return empty
    if len(parts_clean) == 0 or len(supp_eu_clean) == 0:
        empty = cudf.DataFrame({
            "s_acctbal": cudf.Series([], dtype="float64"),
            "s_name": cudf.Series([], dtype="object"),
            "n_name": cudf.Series([], dtype="object"),
            "p_partkey": cudf.Series([], dtype="int64"),
            "p_mfgr": cudf.Series([], dtype="object"),
            "s_address": cudf.Series([], dtype="object"),
            "s_phone": cudf.Series([], dtype="object"),
            "s_comment": cudf.Series([], dtype="object"),
        })
        return empty

    # --- Build dense flag arrays for CUDA scans ---
    # max keys (TPC-H keys are dense from 1; we size arrays to max+1)
    max_suppkey = int(df_supplier["s_suppkey"].max())
    max_partkey = int(df_part["p_partkey"].max())
    # Also account for partsupp keys just in case
    max_suppkey = max(max_suppkey, int(df_partsupp["ps_suppkey"].max()))
    max_partkey = max(max_partkey, int(df_partsupp["ps_partkey"].max()))
    max_suppkey_p1 = max_suppkey + 1
    max_partkey_p1 = max_partkey + 1

    eu_suppkey_t = torch.as_tensor(supp_eu_clean["s_suppkey"].to_cupy(), dtype=torch.int64)
    eu_supp_flag = _EXT.scatter_flags(eu_suppkey_t, max_suppkey_p1)

    part_partkey_t = torch.as_tensor(parts_clean["p_partkey"].to_cupy(), dtype=torch.int64)
    part_filter = _EXT.scatter_flags(part_partkey_t, max_partkey_p1)

    # --- Tensorize partsupp ---
    ps_partkey_t = torch.as_tensor(df_partsupp["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_suppkey_t = torch.as_tensor(df_partsupp["ps_suppkey"].to_cupy(), dtype=torch.int64)
    ps_supplycost_t = torch.as_tensor(df_partsupp["ps_supplycost"].to_cupy(), dtype=torch.float64)

    # --- Pass 1: per-part min over EU suppliers ---
    part_min = _EXT.compute_part_min(
        ps_partkey_t, ps_suppkey_t, ps_supplycost_t,
        eu_supp_flag, max_partkey_p1
    )

    # --- Pass 2: select candidate (partkey, suppkey) pairs ---
    out_pk, out_sk, out_count = _EXT.select_candidates(
        ps_partkey_t, ps_suppkey_t, ps_supplycost_t,
        eu_supp_flag, part_filter, part_min
    )
    n_cand = int(out_count.cpu().item())
    if n_cand == 0:
        empty = cudf.DataFrame({
            "s_acctbal": cudf.Series([], dtype="float64"),
            "s_name": cudf.Series([], dtype="object"),
            "n_name": cudf.Series([], dtype="object"),
            "p_partkey": cudf.Series([], dtype="int64"),
            "p_mfgr": cudf.Series([], dtype="object"),
            "s_address": cudf.Series([], dtype="object"),
            "s_phone": cudf.Series([], dtype="object"),
            "s_comment": cudf.Series([], dtype="object"),
        })
        return empty

    out_pk = out_pk[:n_cand].contiguous()
    out_sk = out_sk[:n_cand].contiguous()

    cand = cudf.DataFrame({
        "p_partkey": cudf.Series(out_pk),
        "ps_suppkey": cudf.Series(out_sk),
    })

    # Join candidate -> parts (for p_mfgr)
    cand = cand.merge(parts_clean, on="p_partkey", how="inner").reset_index(drop=True)

    # Join with EU suppliers (which already has n_name)
    result = cand.merge(
        supp_eu_named, left_on="ps_suppkey", right_on="s_suppkey", how="inner"
    ).reset_index(drop=True)

    final = cudf.DataFrame({
        "s_acctbal": result["s_acctbal"].reset_index(drop=True),
        "s_name": result["s_name"].reset_index(drop=True),
        "n_name": result["n_name"].reset_index(drop=True),
        "p_partkey": result["p_partkey"].reset_index(drop=True),
        "p_mfgr": result["p_mfgr"].reset_index(drop=True),
        "s_address": result["s_address"].reset_index(drop=True),
        "s_phone": result["s_phone"].reset_index(drop=True),
        "s_comment": result["s_comment"].reset_index(drop=True),
    })

    final = final.sort_values(
        by=["s_acctbal", "n_name", "s_name", "p_partkey"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)

    if len(final) > 0:
        s_acctbal_t = torch.as_tensor(final["s_acctbal"].to_cupy(), dtype=torch.float64)
        p_partkey_t = torch.as_tensor(final["p_partkey"].to_cupy(), dtype=torch.int64)
        idx_t = _query_core(s_acctbal_t, p_partkey_t, limit)
        k = int(idx_t.shape[0])
    else:
        k = 0

    final = final.iloc[:k].reset_index(drop=True)
    return final
