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

#define BLOCK_SIZE 1024

// Kernel 1: Filter partsupp rows by suppkey membership (bitmap) and compute min cost per partkey
// This is a multi-pass approach:
//   Pass A: filter ps rows by eu_suppkey bitmap, output filtered arrays
//   Pass B: compute per-partkey min supplycost using atomicMin on doubles (via int64 trick)

__global__ void filter_partsupp_kernel(
    const int64_t* __restrict__ ps_partkey,
    const int64_t* __restrict__ ps_suppkey,
    const double* __restrict__ ps_supplycost,
    const uint8_t* __restrict__ suppkey_bitmap,  // bitmap: 1 if EU supplier
    int64_t n_ps,
    int64_t* __restrict__ out_partkey,
    int64_t* __restrict__ out_suppkey,
    double* __restrict__ out_cost,
    int64_t* __restrict__ out_count,  // atomic counter
    int64_t max_suppkey
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_ps) return;
    
    int64_t sk = ps_suppkey[idx];
    bool keep = (sk >= 0 && sk <= max_suppkey && suppkey_bitmap[sk] == 1);
    if (keep) {
        int64_t pos = atomicAdd((unsigned long long*)out_count, 1ULL);
        out_partkey[pos] = ps_partkey[idx];
        out_suppkey[pos] = sk;
        out_cost[pos] = ps_supplycost[idx];
    }
}

// Compute min cost per partkey using double-as-int64 atomicMin trick
// We store double bits as int64; atomicMin on positive doubles works correctly
// since IEEE 754 positive doubles are ordered the same as their bit patterns (when positive)
__global__ void compute_min_cost_kernel(
    const int64_t* __restrict__ ps_partkey,
    const double* __restrict__ ps_cost,
    int64_t n_filtered,
    int64_t* __restrict__ min_cost_bits,  // per partkey slot, init to INT64_MAX
    int64_t partkey_offset,
    int64_t max_partkey
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_filtered) return;
    
    int64_t pk = ps_partkey[idx] - partkey_offset;
    if (pk < 0 || pk > max_partkey) return;
    
    double cost = ps_cost[idx];
    int64_t cost_bits;
    memcpy(&cost_bits, &cost, sizeof(double));
    
    // atomicMin for int64
    atomicMin((long long*)&min_cost_bits[pk], (long long)cost_bits);
}

// Final join kernel: for each filtered partsupp row, check if cost == min_cost for its partkey
// AND partkey is in the qualified parts set (bitmap)
// Emit candidate (ps_partkey, ps_suppkey) pairs
__global__ void join_min_cost_kernel(
    const int64_t* __restrict__ ps_partkey,
    const int64_t* __restrict__ ps_suppkey,
    const double* __restrict__ ps_cost,
    int64_t n_filtered,
    const int64_t* __restrict__ min_cost_bits,
    const uint8_t* __restrict__ parts_bitmap,  // 1 if part qualifies (size+type filter)
    int64_t partkey_offset,
    int64_t max_partkey_slot,
    int64_t* __restrict__ out_ps_partkey,
    int64_t* __restrict__ out_ps_suppkey,
    int64_t* __restrict__ out_count
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_filtered) return;
    
    int64_t pk = ps_partkey[idx];
    int64_t pk_slot = pk - partkey_offset;
    if (pk_slot < 0 || pk_slot > max_partkey_slot) return;
    
    if (parts_bitmap[pk_slot] == 0) return;
    
    double cost = ps_cost[idx];
    int64_t cost_bits;
    memcpy(&cost_bits, &cost, sizeof(double));
    
    int64_t min_bits = min_cost_bits[pk_slot];
    if (cost_bits != min_bits) return;
    
    // This row qualifies
    int64_t pos = atomicAdd((unsigned long long*)out_count, 1ULL);
    out_ps_partkey[pos] = pk;
    out_ps_suppkey[pos] = ps_suppkey[idx];
}

// Launcher for the full filter+min pipeline
torch::Tensor q2_filter_partsupp(
    torch::Tensor ps_partkey,
    torch::Tensor ps_suppkey,
    torch::Tensor ps_supplycost,
    torch::Tensor suppkey_bitmap,
    int64_t max_suppkey
) {
    ps_partkey = ps_partkey.contiguous().cuda();
    ps_suppkey = ps_suppkey.contiguous().cuda();
    ps_supplycost = ps_supplycost.contiguous().cuda();
    suppkey_bitmap = suppkey_bitmap.contiguous().cuda();
    
    int64_t n = ps_partkey.numel();
    
    // Allocate output (upper bound = n)
    auto out_pk = torch::empty({n}, torch::dtype(torch::kInt64).device(torch::kCUDA));
    auto out_sk = torch::empty({n}, torch::dtype(torch::kInt64).device(torch::kCUDA));
    auto out_cost = torch::empty({n}, torch::dtype(torch::kFloat64).device(torch::kCUDA));
    auto out_count = torch::zeros({1}, torch::dtype(torch::kInt64).device(torch::kCUDA));
    
    int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    filter_partsupp_kernel<<<blocks, BLOCK_SIZE>>>(
        ps_partkey.data_ptr<int64_t>(),
        ps_suppkey.data_ptr<int64_t>(),
        ps_supplycost.data_ptr<double>(),
        suppkey_bitmap.data_ptr<uint8_t>(),
        n,
        out_pk.data_ptr<int64_t>(),
        out_sk.data_ptr<int64_t>(),
        out_cost.data_ptr<double>(),
        out_count.data_ptr<int64_t>(),
        max_suppkey
    );
    cudaDeviceSynchronize();
    
    int64_t n_filtered = out_count.item<int64_t>();
    
    // Return [partkey, suppkey, cost, n_filtered] — caller slices
    auto result = torch::stack({
        out_pk.slice(0, 0, n_filtered),
        out_sk.slice(0, 0, n_filtered)
    }, 1);  // [n_filtered, 2]
    
    // Pack cost separately
    auto cost_out = out_cost.slice(0, 0, n_filtered);
    
    // We'll return them stacked; caller must know layout
    // Return: filtered pk (int64), sk (int64), cost (f64) as separate tensors
    // Use a list trick: pack into a vector
    std::vector<torch::Tensor> outs = {
        out_pk.slice(0, 0, n_filtered).clone(),
        out_sk.slice(0, 0, n_filtered).clone(),
        out_cost.slice(0, 0, n_filtered).clone()
    };
    return torch::stack({outs[0], outs[1]}, 0);  // just return pk/sk for now
}

// Full pipeline: filter partsupp -> compute min -> join with parts bitmap -> return candidates
std::vector<torch::Tensor> q2_pipeline(
    torch::Tensor ps_partkey,
    torch::Tensor ps_suppkey,
    torch::Tensor ps_supplycost,
    torch::Tensor suppkey_bitmap,
    torch::Tensor parts_bitmap,
    int64_t max_suppkey,
    int64_t partkey_offset,
    int64_t n_partkey_slots
) {
    TORCH_CHECK(ps_supplycost.scalar_type() == torch::kFloat64, "supplycost must be float64");
    
    ps_partkey = ps_partkey.contiguous().cuda();
    ps_suppkey = ps_suppkey.contiguous().cuda();
    ps_supplycost = ps_supplycost.contiguous().cuda();
    suppkey_bitmap = suppkey_bitmap.contiguous().cuda();
    parts_bitmap = parts_bitmap.contiguous().cuda();
    
    int64_t n_ps = ps_partkey.numel();
    
    // Step 1: Filter partsupp by EU suppkey bitmap
    auto out_pk = torch::empty({n_ps}, torch::dtype(torch::kInt64).device(torch::kCUDA));
    auto out_sk = torch::empty({n_ps}, torch::dtype(torch::kInt64).device(torch::kCUDA));
    auto out_cost_f = torch::empty({n_ps}, torch::dtype(torch::kFloat64).device(torch::kCUDA));
    auto out_count = torch::zeros({1}, torch::dtype(torch::kInt64).device(torch::kCUDA));
    
    {
        int blocks = (int)((n_ps + BLOCK_SIZE - 1) / BLOCK_SIZE);
        filter_partsupp_kernel<<<blocks, BLOCK_SIZE>>>(
            ps_partkey.data_ptr<int64_t>(),
            ps_suppkey.data_ptr<int64_t>(),
            ps_supplycost.data_ptr<double>(),
            suppkey_bitmap.data_ptr<uint8_t>(),
            n_ps,
            out_pk.data_ptr<int64_t>(),
            out_sk.data_ptr<int64_t>(),
            out_cost_f.data_ptr<double>(),
            out_count.data_ptr<int64_t>(),
            max_suppkey
        );
        cudaDeviceSynchronize();
    }
    
    int64_t n_filtered = out_count.item<int64_t>();
    
    if (n_filtered == 0) {
        auto empty_pk = torch::empty({0}, torch::dtype(torch::kInt64).device(torch::kCUDA));
        auto empty_sk = torch::empty({0}, torch::dtype(torch::kInt64).device(torch::kCUDA));
        return {empty_pk, empty_sk};
    }
    
    auto filt_pk = out_pk.slice(0, 0, n_filtered);
    auto filt_sk = out_sk.slice(0, 0, n_filtered);
    auto filt_cost = out_cost_f.slice(0, 0, n_filtered);
    
    // Step 2: Compute min cost per partkey slot
    // Initialize min_cost_bits to INT64_MAX (which is > any positive double bits)
    auto min_cost_bits = torch::full({n_partkey_slots},
        (int64_t)0x7FFFFFFFFFFFFFFFLL,
        torch::dtype(torch::kInt64).device(torch::kCUDA));
    
    {
        int blocks = (int)((n_filtered + BLOCK_SIZE - 1) / BLOCK_SIZE);
        compute_min_cost_kernel<<<blocks, BLOCK_SIZE>>>(
            filt_pk.data_ptr<int64_t>(),
            filt_cost.data_ptr<double>(),
            n_filtered,
            min_cost_bits.data_ptr<int64_t>(),
            partkey_offset,
            n_partkey_slots - 1
        );
        cudaDeviceSynchronize();
    }
    
    // Step 3: Join: emit rows where cost == min AND partkey in parts_bitmap
    auto cand_pk = torch::empty({n_filtered}, torch::dtype(torch::kInt64).device(torch::kCUDA));
    auto cand_sk = torch::empty({n_filtered}, torch::dtype(torch::kInt64).device(torch::kCUDA));
    auto cand_count = torch::zeros({1}, torch::dtype(torch::kInt64).device(torch::kCUDA));
    
    {
        int blocks = (int)((n_filtered + BLOCK_SIZE - 1) / BLOCK_SIZE);
        join_min_cost_kernel<<<blocks, BLOCK_SIZE>>>(
            filt_pk.data_ptr<int64_t>(),
            filt_sk.data_ptr<int64_t>(),
            filt_cost.data_ptr<double>(),
            n_filtered,
            min_cost_bits.data_ptr<int64_t>(),
            parts_bitmap.data_ptr<uint8_t>(),
            partkey_offset,
            n_partkey_slots - 1,
            cand_pk.data_ptr<int64_t>(),
            cand_sk.data_ptr<int64_t>(),
            cand_count.data_ptr<int64_t>()
        );
        cudaDeviceSynchronize();
    }
    
    int64_t n_cand = cand_count.item<int64_t>();
    
    return {
        cand_pk.slice(0, 0, n_cand).clone(),
        cand_sk.slice(0, 0, n_cand).clone()
    };
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q2_pipeline", &q2_pipeline,
          "TPC-H Q2: fused partsupp filter + min-cost + parts join (CUDA)");
}
'''


def _load_cuda_ext():
    """Compile and load the CUDA extension for Q2 hot path."""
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


_EXT = _load_cuda_ext()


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
        TPC-H Q2. Finds the supplier in EUROPE offering the lowest supply cost per qualifying
        part (size=15, type ending in BRASS).

        Hot path: A fused CUDA pipeline (q2_pipeline) replaces multiple cuDF passes:
          1. filter_partsupp_kernel: scan all 8M partsupp rows, keep only EU suppliers
             (via suppkey bitmap); compacts results into contiguous arrays — one HBM pass.
          2. compute_min_cost_kernel: compute per-partkey minimum supply cost using
             double-as-int64 atomicMin trick — one pass over ~1-4M filtered rows.
          3. join_min_cost_kernel: filter to rows where cost == min AND partkey qualifies
             (size+type bitmap) — final pass.
        Small-dim work (nations, regions, string filters, final joins) stays in cuDF.

    Params:
        tables: dict of cuDF DataFrames for TPC-H tables.
        size_val (int): part size filter (default 15).
        type_suffix (str): suffix for p_type LIKE match (default "BRASS").
        region_name (str): region filter literal (default "EUROPE").
        limit (int): number of rows to return (default 100).
    """
    df_part = tables["part"]
    df_supplier = tables["supplier"]
    df_partsupp = tables["partsupp"]
    df_nation = tables["nation"]
    df_region = tables["region"]

    # --- Small-dim work in cuDF ---

    # Step 1: EU region key(s)
    eu_region_keys = df_region.loc[df_region["r_name"] == region_name, "r_regionkey"]
    eu_region_keys_list = eu_region_keys.to_arrow().to_pylist()

    # Step 2: EU nation keys + names
    nation_eu = df_nation[df_nation["n_regionkey"].isin(eu_region_keys_list)][
        ["n_nationkey", "n_name"]
    ].reset_index(drop=True)
    eu_nation_keys_list = nation_eu["n_nationkey"].to_arrow().to_pylist()

    # Step 3: EU supplier info (needed for final output)
    supp_eu = df_supplier[df_supplier["s_nationkey"].isin(eu_nation_keys_list)][
        ["s_suppkey", "s_name", "s_address", "s_phone", "s_acctbal", "s_comment", "s_nationkey"]
    ].reset_index(drop=True)

    # Build suppkey bitmap on CPU/GPU for CUDA kernel
    eu_suppkeys = supp_eu["s_suppkey"].to_arrow().to_pylist()
    max_suppkey = int(df_supplier["s_suppkey"].max())

    suppkey_bitmap_np = torch.zeros(max_suppkey + 1, dtype=torch.uint8)
    for sk in eu_suppkeys:
        if 0 <= sk <= max_suppkey:
            suppkey_bitmap_np[sk] = 1
    suppkey_bitmap_t = suppkey_bitmap_np.cuda()

    # Step 4: Qualifying parts (size + type suffix filter) — string filter in cuDF
    parts_f = df_part[
        (df_part["p_size"] == size_val) & (df_part["p_type"].str.endswith(type_suffix))
    ][["p_partkey", "p_mfgr"]].reset_index(drop=True)

    if len(parts_f) == 0:
        # Return empty result
        return cudf.DataFrame(
            columns=["s_acctbal", "s_name", "n_name", "p_partkey", "p_mfgr",
                     "s_address", "s_phone", "s_comment"]
        )

    # Build parts bitmap on GPU
    qualifying_partkeys = parts_f["p_partkey"].to_arrow().to_pylist()
    min_pk = int(df_partsupp["ps_partkey"].min())
    max_pk = int(df_partsupp["ps_partkey"].max())
    # Use offset to keep bitmap size reasonable
    partkey_offset = min_pk
    n_slots = max_pk - min_pk + 1

    parts_bitmap_t = torch.zeros(n_slots, dtype=torch.uint8, device="cuda")
    # Vectorized set using tensor indexing
    qpk_t = torch.tensor(qualifying_partkeys, dtype=torch.int64, device="cuda")
    valid_mask = (qpk_t >= partkey_offset) & (qpk_t <= max_pk)
    qpk_valid = qpk_t[valid_mask] - partkey_offset
    if qpk_valid.numel() > 0:
        parts_bitmap_t[qpk_valid] = 1

    # Step 5: CUDA fused pipeline over partsupp (8M rows)
    ps_pk_t = torch.as_tensor(df_partsupp["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_sk_t = torch.as_tensor(df_partsupp["ps_suppkey"].to_cupy(), dtype=torch.int64)
    ps_cost_t = torch.as_tensor(df_partsupp["ps_supplycost"].to_cupy(), dtype=torch.float64)

    result_tensors = _EXT.q2_pipeline(
        ps_pk_t,
        ps_sk_t,
        ps_cost_t,
        suppkey_bitmap_t,
        parts_bitmap_t,
        int(max_suppkey),
        int(partkey_offset),
        int(n_slots),
    )

    cand_pk_t, cand_sk_t = result_tensors[0], result_tensors[1]
    n_cand = int(cand_pk_t.shape[0])

    if n_cand == 0:
        return cudf.DataFrame(
            columns=["s_acctbal", "s_name", "n_name", "p_partkey", "p_mfgr",
                     "s_address", "s_phone", "s_comment"]
        )

    # Step 6: Bring candidates back to cuDF for final joins (small result set)
    import cupy as cp
    cand_df = cudf.DataFrame({
        "p_partkey": cudf.Series(cp.asarray(cand_pk_t)),
        "ps_suppkey": cudf.Series(cp.asarray(cand_sk_t)),
    })

    # Join with parts_f to get p_mfgr
    cand_df = cand_df.merge(parts_f, on="p_partkey", how="inner").reset_index(drop=True)

    # Join with supp_eu (get supplier info)
    cand_df = cand_df.merge(
        supp_eu, left_on="ps_suppkey", right_on="s_suppkey", how="inner"
    ).reset_index(drop=True)

    # Join with nation_eu (get n_name)
    cand_df = cand_df.merge(
        nation_eu, left_on="s_nationkey", right_on="n_nationkey", how="inner"
    ).reset_index(drop=True)

    # Final projection
    final = cudf.DataFrame()
    final["s_acctbal"] = cand_df["s_acctbal"].reset_index(drop=True)
    final["s_name"] = cand_df["s_name"].reset_index(drop=True)
    final["n_name"] = cand_df["n_name"].reset_index(drop=True)
    final["p_partkey"] = cand_df["p_partkey"].reset_index(drop=True)
    final["p_mfgr"] = cand_df["p_mfgr"].reset_index(drop=True)
    final["s_address"] = cand_df["s_address"].reset_index(drop=True)
    final["s_phone"] = cand_df["s_phone"].reset_index(drop=True)
    final["s_comment"] = cand_df["s_comment"].reset_index(drop=True)

    # Sort: s_acctbal DESC, n_name ASC, s_name ASC, p_partkey ASC
    final = final.sort_values(
        by=["s_acctbal", "n_name", "s_name", "p_partkey"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)

    # Apply limit
    final = final.iloc[:limit].reset_index(drop=True)
    return final
