import os
import tempfile
import torch
import cudf
import cupy as cp
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <climits>

#define BLOCK_SIZE 512

// Kernel: filter partsupp by EU suppkey bitmap, simultaneously compute min cost per partkey
// Two-pass: first pass filters and atomically tracks min cost per partkey slot
// Uses double-as-uint64 atomicMin: works for positive doubles (IEEE 754 ordered same as uint)
__global__ void filter_and_mincos_kernel(
    const int64_t* __restrict__ ps_partkey,
    const int64_t* __restrict__ ps_suppkey,
    const double* __restrict__ ps_supplycost,
    const uint8_t* __restrict__ suppkey_bitmap,
    int64_t n_ps,
    int64_t max_suppkey,
    int64_t* __restrict__ min_cost_bits,   // n_slots, init to 0x7FFFFFFFFFFFFFFF
    int64_t partkey_offset,
    int64_t n_slots,
    // output filtered arrays
    int64_t* __restrict__ out_pk,
    int64_t* __restrict__ out_sk,
    double* __restrict__ out_cost,
    unsigned long long* __restrict__ out_count
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_ps) return;

    int64_t sk = ps_suppkey[idx];
    if (sk < 0 || sk > max_suppkey) return;
    if (suppkey_bitmap[sk] == 0) return;

    int64_t pk = ps_partkey[idx];
    double cost = ps_supplycost[idx];

    // Update min cost for this partkey
    int64_t pk_slot = pk - partkey_offset;
    if (pk_slot >= 0 && pk_slot < n_slots) {
        uint64_t cost_bits;
        memcpy(&cost_bits, &cost, sizeof(double));
        atomicMin((unsigned long long*)&min_cost_bits[pk_slot], (unsigned long long)cost_bits);
    }

    // Emit to filtered output
    unsigned long long pos = atomicAdd(out_count, 1ULL);
    out_pk[pos] = pk;
    out_sk[pos] = sk;
    out_cost[pos] = cost;
}

// Kernel: mark candidates where cost == min_cost[partkey] AND parts_bitmap[partkey] == 1
__global__ void mark_candidates_kernel(
    const int64_t* __restrict__ filt_pk,
    const int64_t* __restrict__ filt_sk,
    const double* __restrict__ filt_cost,
    int64_t n_filtered,
    const int64_t* __restrict__ min_cost_bits,
    const uint8_t* __restrict__ parts_bitmap,
    int64_t partkey_offset,
    int64_t n_slots,
    int64_t* __restrict__ out_pk,
    int64_t* __restrict__ out_sk,
    unsigned long long* __restrict__ out_count
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_filtered) return;

    int64_t pk = filt_pk[idx];
    int64_t pk_slot = pk - partkey_offset;
    if (pk_slot < 0 || pk_slot >= n_slots) return;

    if (parts_bitmap[pk_slot] == 0) return;

    double cost = filt_cost[idx];
    uint64_t cost_bits;
    memcpy(&cost_bits, &cost, sizeof(double));

    uint64_t min_bits = (uint64_t)min_cost_bits[pk_slot];
    if (cost_bits != min_bits) return;

    unsigned long long pos = atomicAdd(out_count, 1ULL);
    out_pk[pos] = pk;
    out_sk[pos] = filt_sk[idx];
}

std::vector<torch::Tensor> q2_pipeline(
    torch::Tensor ps_partkey,
    torch::Tensor ps_suppkey,
    torch::Tensor ps_supplycost,
    torch::Tensor suppkey_bitmap,
    torch::Tensor parts_bitmap,
    int64_t max_suppkey,
    int64_t partkey_offset,
    int64_t n_slots
) {
    TORCH_CHECK(ps_supplycost.scalar_type() == torch::kFloat64);
    ps_partkey   = ps_partkey.contiguous();
    ps_suppkey   = ps_suppkey.contiguous();
    ps_supplycost= ps_supplycost.contiguous();
    suppkey_bitmap = suppkey_bitmap.contiguous();
    parts_bitmap   = parts_bitmap.contiguous();

    int64_t n_ps = ps_partkey.numel();

    // min cost bits array, init to INT64_MAX
    auto min_cost_bits = torch::full({n_slots},
        (int64_t)0x7FFFFFFFFFFFFFFFLL,
        torch::dtype(torch::kInt64).device(torch::kCUDA));

    // Filtered output arrays (upper bound = n_ps)
    auto out_pk    = torch::empty({n_ps}, torch::dtype(torch::kInt64).device(torch::kCUDA));
    auto out_sk    = torch::empty({n_ps}, torch::dtype(torch::kInt64).device(torch::kCUDA));
    auto out_cost  = torch::empty({n_ps}, torch::dtype(torch::kFloat64).device(torch::kCUDA));
    auto out_count = torch::zeros({1}, torch::dtype(torch::kInt64).device(torch::kCUDA));

    int blocks = (int)((n_ps + BLOCK_SIZE - 1) / BLOCK_SIZE);
    filter_and_mincos_kernel<<<blocks, BLOCK_SIZE>>>(
        ps_partkey.data_ptr<int64_t>(),
        ps_suppkey.data_ptr<int64_t>(),
        ps_supplycost.data_ptr<double>(),
        suppkey_bitmap.data_ptr<uint8_t>(),
        n_ps,
        max_suppkey,
        min_cost_bits.data_ptr<int64_t>(),
        partkey_offset,
        n_slots,
        out_pk.data_ptr<int64_t>(),
        out_sk.data_ptr<int64_t>(),
        out_cost.data_ptr<double>(),
        (unsigned long long*)out_count.data_ptr<int64_t>()
    );
    cudaDeviceSynchronize();

    int64_t n_filtered = out_count.item<int64_t>();
    if (n_filtered == 0) {
        auto e = torch::empty({0}, torch::dtype(torch::kInt64).device(torch::kCUDA));
        return {e, e};
    }

    auto filt_pk   = out_pk.slice(0, 0, n_filtered);
    auto filt_sk   = out_sk.slice(0, 0, n_filtered);
    auto filt_cost = out_cost.slice(0, 0, n_filtered);

    // Second pass: mark candidates
    auto cand_pk    = torch::empty({n_filtered}, torch::dtype(torch::kInt64).device(torch::kCUDA));
    auto cand_sk    = torch::empty({n_filtered}, torch::dtype(torch::kInt64).device(torch::kCUDA));
    auto cand_count = torch::zeros({1}, torch::dtype(torch::kInt64).device(torch::kCUDA));

    int blocks2 = (int)((n_filtered + BLOCK_SIZE - 1) / BLOCK_SIZE);
    mark_candidates_kernel<<<blocks2, BLOCK_SIZE>>>(
        filt_pk.data_ptr<int64_t>(),
        filt_sk.data_ptr<int64_t>(),
        filt_cost.data_ptr<double>(),
        n_filtered,
        min_cost_bits.data_ptr<int64_t>(),
        parts_bitmap.data_ptr<uint8_t>(),
        partkey_offset,
        n_slots,
        cand_pk.data_ptr<int64_t>(),
        cand_sk.data_ptr<int64_t>(),
        (unsigned long long*)cand_count.data_ptr<int64_t>()
    );
    cudaDeviceSynchronize();

    int64_t n_cand = cand_count.item<int64_t>();
    return {
        cand_pk.slice(0, 0, n_cand).clone(),
        cand_sk.slice(0, 0, n_cand).clone()
    };
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q2_pipeline", &q2_pipeline, "TPC-H Q2 fused filter+min+join (CUDA)");
}
'''

_EXT = None

def _load_cuda_ext():
    global _EXT
    if _EXT is not None:
        return _EXT
    tmpdir = tempfile.mkdtemp(prefix="q2_cuda_")
    cu_path = os.path.join(tmpdir, "_q2_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    _EXT = load(
        name="q2_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )
    return _EXT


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
          AND ps_supplycost = (SELECT min(ps_supplycost) FROM partsupp, supplier, nation, region
                               WHERE p_partkey = ps_partkey AND s_suppkey = ps_suppkey
                                 AND s_nationkey = n_nationkey AND n_regionkey = r_regionkey
                                 AND r_name = 'EUROPE')
        ORDER BY s_acctbal DESC, n_name, s_name, p_partkey
        LIMIT 100;

    Description:
        TPC-H Q2. Hot path uses a fused CUDA pipeline:
          1. filter_and_mincos_kernel: single pass over 8M partsupp rows — filters by EU
             supplier bitmap AND atomically computes per-partkey min supplycost.
          2. mark_candidates_kernel: second pass over ~1-4M filtered rows — emits only rows
             where cost == min AND partkey passes parts filter (size+type bitmap).
        Small-dim work (25 nations, 5 regions, 2M parts string filter, final joins on
        small candidate set) stays in cuDF. Bitmaps built with vectorized torch ops on GPU.

    Params:
        tables: dict of cuDF DataFrames for TPC-H tables.
        size_val (int): part size filter (default 15).
        type_suffix (str): suffix for p_type LIKE match (default "BRASS").
        region_name (str): region filter literal (default "EUROPE").
        limit (int): number of rows to return (default 100).
    """
    ext = _load_cuda_ext()

    df_part = tables["part"]
    df_supplier = tables["supplier"]
    df_partsupp = tables["partsupp"]
    df_nation = tables["nation"]
    df_region = tables["region"]

    # --- Small-dim cuDF work ---

    # EU region key(s)
    eu_rk = df_region.loc[df_region["r_name"] == region_name, "r_regionkey"].to_arrow().to_pylist()

    # EU nations
    nation_eu = df_nation[df_nation["n_regionkey"].isin(eu_rk)][
        ["n_nationkey", "n_name"]
    ].reset_index(drop=True)
    eu_nk = nation_eu["n_nationkey"].to_arrow().to_pylist()

    # EU suppliers
    supp_eu = df_supplier[df_supplier["s_nationkey"].isin(eu_nk)][
        ["s_suppkey", "s_name", "s_address", "s_phone", "s_acctbal", "s_comment", "s_nationkey"]
    ].reset_index(drop=True)

    if len(supp_eu) == 0:
        return cudf.DataFrame(
            columns=["s_acctbal", "s_name", "n_name", "p_partkey", "p_mfgr",
                     "s_address", "s_phone", "s_comment"]
        )

    # Build suppkey bitmap on GPU (vectorized)
    max_suppkey = int(df_supplier["s_suppkey"].max())
    eu_sk_t = torch.as_tensor(supp_eu["s_suppkey"].to_cupy(), dtype=torch.int64)
    suppkey_bitmap_t = torch.zeros(max_suppkey + 1, dtype=torch.uint8, device="cuda")
    valid = (eu_sk_t >= 0) & (eu_sk_t <= max_suppkey)
    suppkey_bitmap_t[eu_sk_t[valid]] = 1

    # Parts filter in cuDF (string + int)
    parts_f = df_part[
        (df_part["p_size"] == size_val) & (df_part["p_type"].str.endswith(type_suffix))
    ][["p_partkey", "p_mfgr"]].reset_index(drop=True)

    if len(parts_f) == 0:
        return cudf.DataFrame(
            columns=["s_acctbal", "s_name", "n_name", "p_partkey", "p_mfgr",
                     "s_address", "s_phone", "s_comment"]
        )

    # Build parts bitmap on GPU
    ps_pk_all = df_partsupp["ps_partkey"]
    partkey_offset = int(ps_pk_all.min())
    max_pk = int(ps_pk_all.max())
    n_slots = max_pk - partkey_offset + 1

    parts_bitmap_t = torch.zeros(n_slots, dtype=torch.uint8, device="cuda")
    qpk_t = torch.as_tensor(parts_f["p_partkey"].to_cupy(), dtype=torch.int64)
    slots = qpk_t - partkey_offset
    valid2 = (slots >= 0) & (slots < n_slots)
    if valid2.any():
        parts_bitmap_t[slots[valid2]] = 1

    # Load partsupp tensors (stay on GPU)
    ps_pk_t   = torch.as_tensor(df_partsupp["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_sk_t   = torch.as_tensor(df_partsupp["ps_suppkey"].to_cupy(), dtype=torch.int64)
    ps_cost_t = torch.as_tensor(df_partsupp["ps_supplycost"].to_cupy(), dtype=torch.float64)

    # CUDA fused pipeline
    result_tensors = ext.q2_pipeline(
        ps_pk_t, ps_sk_t, ps_cost_t,
        suppkey_bitmap_t, parts_bitmap_t,
        int(max_suppkey), int(partkey_offset), int(n_slots)
    )
    cand_pk_t, cand_sk_t = result_tensors[0], result_tensors[1]
    n_cand = int(cand_pk_t.shape[0])

    if n_cand == 0:
        return cudf.DataFrame(
            columns=["s_acctbal", "s_name", "n_name", "p_partkey", "p_mfgr",
                     "s_address", "s_phone", "s_comment"]
        )

    # Back to cuDF for final joins (small candidate set)
    cand_df = cudf.DataFrame({
        "p_partkey": cudf.Series(cp.asarray(cand_pk_t)),
        "ps_suppkey": cudf.Series(cp.asarray(cand_sk_t)),
    })

    # Join with parts to get p_mfgr
    cand_df = cand_df.merge(parts_f, on="p_partkey", how="inner").reset_index(drop=True)

    # Join with EU suppliers
    cand_df = cand_df.merge(
        supp_eu, left_on="ps_suppkey", right_on="s_suppkey", how="inner"
    ).reset_index(drop=True)

    # Join with nations for n_name
    cand_df = cand_df.merge(
        nation_eu, left_on="s_nationkey", right_on="n_nationkey", how="inner"
    ).reset_index(drop=True)

    # Final projection
    final = cudf.DataFrame({
        "s_acctbal": cand_df["s_acctbal"].reset_index(drop=True),
        "s_name":    cand_df["s_name"].reset_index(drop=True),
        "n_name":    cand_df["n_name"].reset_index(drop=True),
        "p_partkey": cand_df["p_partkey"].reset_index(drop=True),
        "p_mfgr":    cand_df["p_mfgr"].reset_index(drop=True),
        "s_address": cand_df["s_address"].reset_index(drop=True),
        "s_phone":   cand_df["s_phone"].reset_index(drop=True),
        "s_comment": cand_df["s_comment"].reset_index(drop=True),
    })

    final = final.sort_values(
        by=["s_acctbal", "n_name", "s_name", "p_partkey"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)

    return final.iloc[:limit].reset_index(drop=True)
