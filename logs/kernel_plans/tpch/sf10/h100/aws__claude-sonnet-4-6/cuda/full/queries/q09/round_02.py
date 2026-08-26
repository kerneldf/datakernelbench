import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 512

// Fused kernel: compute amount = extendedprice*(1-discount) - supplycost*quantity
// and accumulate into per-(nation_id, year_offset) buckets.
// Shared memory holds block-level accumulators for the small bucket space.
// Each thread adds to shared memory, then thread 0 flushes to global with atomicAdd.

__global__ void q9_fused_kernel(
    const double* __restrict__ extendedprice,
    const double* __restrict__ discount,
    const double* __restrict__ supplycost,
    const double* __restrict__ quantity,
    const int32_t* __restrict__ nation_id,
    const int32_t* __restrict__ year_offset,
    int32_t n_nations,
    int32_t n_years,
    double* __restrict__ out,
    int64_t n_elements
) {
    // shared memory: [n_nations * n_years] doubles for block accumulation
    extern __shared__ double smem[];
    int total_buckets = n_nations * n_years;

    // Initialize shared accumulators
    for (int i = threadIdx.x; i < total_buckets; i += blockDim.x) {
        smem[i] = 0.0;
    }
    __syncthreads();

    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elements) {
        int32_t nid = nation_id[idx];
        int32_t yr = year_offset[idx];
        if (nid >= 0 && nid < n_nations && yr >= 0 && yr < n_years) {
            double ep   = extendedprice[idx];
            double disc = discount[idx];
            double sc   = supplycost[idx];
            double qty  = quantity[idx];
            double amount = ep * (1.0 - disc) - sc * qty;
            int bucket = nid * n_years + yr;
            atomicAdd(&smem[bucket], amount);
        }
    }
    __syncthreads();

    // Flush non-zero block accumulators to global memory
    for (int i = threadIdx.x; i < total_buckets; i += blockDim.x) {
        double v = smem[i];
        if (v != 0.0) {
            atomicAdd(&out[i], v);
        }
    }
}

// Kernel to build presence bitmap: mark which (nation,year) buckets have at least one row
__global__ void q9_presence_kernel(
    const int32_t* __restrict__ nation_id,
    const int32_t* __restrict__ year_offset,
    int32_t n_nations,
    int32_t n_years,
    int32_t* __restrict__ presence,   // [n_nations * n_years], initialized to 0
    int64_t n_elements
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elements) {
        int32_t nid = nation_id[idx];
        int32_t yr  = year_offset[idx];
        if (nid >= 0 && nid < n_nations && yr >= 0 && yr < n_years) {
            int bucket = nid * n_years + yr;
            atomicOr(&presence[bucket], 1);
        }
    }
}

std::vector<torch::Tensor> q9_launcher(
    torch::Tensor extendedprice,
    torch::Tensor discount,
    torch::Tensor supplycost,
    torch::Tensor quantity,
    torch::Tensor nation_id,
    torch::Tensor year_offset,
    int64_t n_nations,
    int64_t n_years
) {
    TORCH_CHECK(extendedprice.scalar_type() == torch::kFloat64);
    TORCH_CHECK(nation_id.scalar_type() == torch::kInt32);
    TORCH_CHECK(year_offset.scalar_type() == torch::kInt32);

    extendedprice = extendedprice.contiguous();
    discount      = discount.contiguous();
    supplycost    = supplycost.contiguous();
    quantity      = quantity.contiguous();
    nation_id     = nation_id.contiguous();
    year_offset   = year_offset.contiguous();

    int64_t n = extendedprice.numel();
    int total_buckets = (int)(n_nations * n_years);

    auto opts_d = extendedprice.options();
    auto opts_i = nation_id.options();
    auto out      = torch::zeros({total_buckets}, opts_d);
    auto presence = torch::zeros({total_buckets}, opts_i);

    int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    size_t smem_bytes = (size_t)total_buckets * sizeof(double);

    q9_fused_kernel<<<blocks, BLOCK_SIZE, smem_bytes>>>(
        extendedprice.data_ptr<double>(),
        discount.data_ptr<double>(),
        supplycost.data_ptr<double>(),
        quantity.data_ptr<double>(),
        nation_id.data_ptr<int32_t>(),
        year_offset.data_ptr<int32_t>(),
        (int32_t)n_nations,
        (int32_t)n_years,
        out.data_ptr<double>(),
        n
    );

    q9_presence_kernel<<<blocks, BLOCK_SIZE>>>(
        nation_id.data_ptr<int32_t>(),
        year_offset.data_ptr<int32_t>(),
        (int32_t)n_nations,
        (int32_t)n_years,
        presence.data_ptr<int32_t>(),
        n
    );

    cudaDeviceSynchronize();
    return {out, presence};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q9_launcher", &q9_launcher, "TPC-H Q9 fused amount + presence kernel (CUDA, H100 sm_90)");
}
'''


def _load_cuda() -> object:
    tmpdir = tempfile.mkdtemp(prefix="q9_cuda_")
    cu_path = os.path.join(tmpdir, "_q9_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q9_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90", "--use_fast_math"],
        with_cuda=True,
        build_directory=build_dir,
    )


_EXT = _load_cuda()


def run_query(tables: dict[str, cudf.DataFrame], name_pattern: str = "green") -> cudf.DataFrame:
    """
    SQL:
        SELECT nation, o_year, sum(amount) AS sum_profit
        FROM (
            SELECT n_name AS nation,
                   extract(year FROM o_orderdate) AS o_year,
                   l_extendedprice * (1 - l_discount) - ps_supplycost * l_quantity AS amount
            FROM part, supplier, lineitem, partsupp, orders, nation
            WHERE s_suppkey = l_suppkey
              AND ps_suppkey = l_suppkey
              AND ps_partkey = l_partkey
              AND p_partkey = l_partkey
              AND o_orderkey = l_orderkey
              AND s_nationkey = n_nationkey
              AND p_name LIKE '%green%'
        ) AS profit
        GROUP BY nation, o_year
        ORDER BY nation, o_year DESC;

    Description:
        TPC-H Q9 - Product Type Profit Measure.

        Pipeline:
        1. cuDF: string filter on part names, multi-way join (part → lineitem → partsupp
           → supplier → orders → nation). Join/shuffle is handled by cuDF.
        2. cuDF: build integer nation_id mapping (0-based categorical codes) and compute
           year_offset = o_year - base_year as int32.
        3. CUDA (q9_fused_kernel + q9_presence_kernel, fused single-pass per kernel):
           - Shared-memory block accumulators (bucket space ≤ 25 nations × ~10 years = 250
             doubles = 2 KB, fits in smem).
           - Each thread computes amount and does atomicAdd to shared mem; on sync, thread
             loop flushes non-zero buckets to global with one atomicAdd per bucket per block.
           - Simultaneously tracks presence (which buckets have data) to correctly reproduce
             SQL GROUP BY semantics (only emit groups that exist).
        4. CPU/cuDF: reconstruct output from flat tensor, filter present groups, sort.

        Speed-up over reference:
        - Single fused HBM pass for project + accumulate (replaces cuDF groupby).
        - Shared-memory atomics for tiny bucket space avoid global atomic contention.
        - Eliminates materialisation of intermediate 'amount' column.

    Params:
        tables: dict mapping table names to cuDF DataFrames.
        name_pattern: substring to filter part names (default 'green', no % needed).
    """
    df_part     = tables["part"]
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_partsupp = tables["partsupp"]
    df_orders   = tables["orders"]
    df_nation   = tables["nation"]

    # ---- cuDF join pipeline ----
    pat = name_pattern.replace("%", "")
    parts_filtered = df_part[df_part["p_name"].str.contains(pat)][["p_partkey"]]

    li_parts = df_lineitem.merge(parts_filtered,
                                 left_on="l_partkey", right_on="p_partkey")

    li_ps = li_parts.merge(
        df_partsupp[["ps_partkey", "ps_suppkey", "ps_supplycost"]],
        left_on=["l_partkey", "l_suppkey"],
        right_on=["ps_partkey", "ps_suppkey"],
    )

    li_ps_s = li_ps.merge(
        df_supplier[["s_suppkey", "s_nationkey"]],
        left_on="l_suppkey",
        right_on="s_suppkey",
    )

    li_ps_s_o = li_ps_s.merge(
        df_orders[["o_orderkey", "o_orderdate"]],
        left_on="l_orderkey",
        right_on="o_orderkey",
    )

    joined = li_ps_s_o.merge(
        df_nation[["n_nationkey", "n_name"]],
        left_on="s_nationkey",
        right_on="n_nationkey",
    )

    # ---- Nation integer codes ----
    nation_cat = joined["n_name"].astype("category")
    nation_codes_series = nation_cat.cat.codes.astype("int32")
    nation_names_list: list = nation_cat.cat.categories.to_pandas().tolist()
    n_nations: int = len(nation_names_list)

    # ---- Year offset ----
    o_year_series = joined["o_orderdate"].dt.year.astype("int32")
    base_year: int = int(o_year_series.min())
    max_year: int  = int(o_year_series.max())
    n_years: int   = max_year - base_year + 1

    year_offset_series = (o_year_series - base_year).astype("int32")

    # ---- GPU tensors ----
    extendedprice = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64)
    discount      = torch.as_tensor(joined["l_discount"].to_cupy(),      dtype=torch.float64)
    supplycost    = torch.as_tensor(joined["ps_supplycost"].to_cupy(),   dtype=torch.float64)
    quantity      = torch.as_tensor(joined["l_quantity"].to_cupy(),      dtype=torch.float64)
    nation_id     = torch.as_tensor(nation_codes_series.to_cupy(),       dtype=torch.int32)
    year_off_t    = torch.as_tensor(year_offset_series.to_cupy(),        dtype=torch.int32)

    # ---- Fused CUDA kernel ----
    results = _EXT.q9_launcher(
        extendedprice, discount, supplycost, quantity,
        nation_id, year_off_t,
        n_nations, n_years,
    )
    out_flat      = results[0]  # [n_nations * n_years] float64
    presence_flat = results[1]  # [n_nations * n_years] int32

    # ---- Reconstruct result ----
    out_cpu      = out_flat.cpu().numpy()
    presence_cpu = presence_flat.cpu().numpy()

    rows_nation: list = []
    rows_year:   list = []
    rows_profit: list = []

    for ni in range(n_nations):
        nname = nation_names_list[ni]
        for yi in range(n_years):
            bucket = ni * n_years + yi
            if presence_cpu[bucket]:
                rows_nation.append(nname)
                rows_year.append(base_year + yi)
                rows_profit.append(float(out_cpu[bucket]))

    result_df = cudf.DataFrame({
        "nation":     cudf.Series(rows_nation, dtype="object"),
        "o_year":     cudf.Series(rows_year,   dtype="int32"),
        "sum_profit": cudf.Series(rows_profit, dtype="float64"),
    })

    result_df = result_df.sort_values(
        ["nation", "o_year"], ascending=[True, False]
    ).reset_index(drop=True)

    return cudf.DataFrame({
        "nation":     result_df["nation"],
        "o_year":     result_df["o_year"],
        "sum_profit": result_df["sum_profit"],
    })
