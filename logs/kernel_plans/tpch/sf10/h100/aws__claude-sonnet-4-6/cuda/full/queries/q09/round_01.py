import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 1024

// Fused kernel: compute amount = extendedprice*(1-discount) - supplycost*quantity
// and accumulate into per (nation_id, year) buckets.
// nation_ids are 0..N-1 (small, <=25), years are stored as offsets from base_year.
// We use a flat shared-memory array [n_nations * n_years] for block-level reduction,
// then one atomicAdd per block per (nation, year) bucket that had any contribution.

__global__ void q9_amount_kernel(
    const double* __restrict__ extendedprice,
    const double* __restrict__ discount,
    const double* __restrict__ supplycost,
    const double* __restrict__ quantity,
    const int32_t* __restrict__ nation_id,   // 0-based nation index
    const int32_t* __restrict__ o_year,      // actual year e.g. 1992..2000
    int32_t base_year,
    int32_t n_years,
    int32_t n_nations,
    double* __restrict__ out,                // [n_nations * n_years]
    int64_t n_elements
) {
    // Dynamic shared memory layout: [BLOCK_SIZE] scratch for individual amounts,
    // then [n_nations * n_years] for block accumulators
    extern __shared__ double smem[];
    double* block_acc = smem; // size: n_nations * n_years

    // Initialize block accumulators
    int total_buckets = n_nations * n_years;
    for (int i = threadIdx.x; i < total_buckets; i += blockDim.x) {
        block_acc[i] = 0.0;
    }
    __syncthreads();

    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elements) {
        double ep = extendedprice[idx];
        double disc = discount[idx];
        double sc = supplycost[idx];
        double qty = quantity[idx];
        double amount = ep * (1.0 - disc) - sc * qty;

        int32_t nid = nation_id[idx];
        int32_t yr_off = o_year[idx] - base_year;

        if (nid >= 0 && nid < n_nations && yr_off >= 0 && yr_off < n_years) {
            int bucket = nid * n_years + yr_off;
            atomicAdd(&block_acc[bucket], amount);
        }
    }
    __syncthreads();

    // Flush block accumulators to global output
    for (int i = threadIdx.x; i < total_buckets; i += blockDim.x) {
        if (block_acc[i] != 0.0) {
            atomicAdd(&out[i], block_acc[i]);
        }
    }
}

torch::Tensor q9_launcher(
    torch::Tensor extendedprice,
    torch::Tensor discount,
    torch::Tensor supplycost,
    torch::Tensor quantity,
    torch::Tensor nation_id,
    torch::Tensor o_year,
    int64_t base_year,
    int64_t n_years,
    int64_t n_nations
) {
    TORCH_CHECK(extendedprice.scalar_type() == torch::kFloat64, "extendedprice must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(supplycost.scalar_type() == torch::kFloat64, "supplycost must be float64");
    TORCH_CHECK(quantity.scalar_type() == torch::kFloat64, "quantity must be float64");
    TORCH_CHECK(nation_id.scalar_type() == torch::kInt32, "nation_id must be int32");
    TORCH_CHECK(o_year.scalar_type() == torch::kInt32, "o_year must be int32");

    extendedprice = extendedprice.contiguous();
    discount = discount.contiguous();
    supplycost = supplycost.contiguous();
    quantity = quantity.contiguous();
    nation_id = nation_id.contiguous();
    o_year = o_year.contiguous();

    int64_t n = extendedprice.numel();
    int total_buckets = (int)(n_nations * n_years);

    auto out = torch::zeros({total_buckets}, extendedprice.options());

    int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    size_t smem_bytes = total_buckets * sizeof(double);

    q9_amount_kernel<<<blocks, BLOCK_SIZE, smem_bytes>>>(
        extendedprice.data_ptr<double>(),
        discount.data_ptr<double>(),
        supplycost.data_ptr<double>(),
        quantity.data_ptr<double>(),
        nation_id.data_ptr<int32_t>(),
        o_year.data_ptr<int32_t>(),
        (int32_t)base_year,
        (int32_t)n_years,
        (int32_t)n_nations,
        out.data_ptr<double>(),
        n
    );

    cudaDeviceSynchronize();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q9_launcher", &q9_launcher, "TPC-H Q9 fused amount kernel (CUDA)");
}
'''


def _load_cuda():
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
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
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
        1. cuDF: string filter on part names, multi-way join (part → lineitem → partsupp →
           supplier → orders → nation). This is mostly join/shuffle work, best handled by cuDF.
        2. cuDF: build integer nation_id mapping (0-based) and extract o_year as int32.
        3. GPU CUDA kernel (q9_amount_kernel): fused pass over joined rows — computes
           amount = extendedprice*(1-discount) - supplycost*quantity and accumulates into
           per-(nation_id, year) buckets using shared-memory atomics, one global atomicAdd
           per thread (small bucket count ≤ 25*~10 = 250 fits in shared memory).
        4. cuDF: reconstruct output DataFrame from flat result tensor, sort, return.

        Speed-up over reference:
        - The fused CUDA kernel does the project + group-aggregate in one HBM pass.
        - Shared-memory accumulators for the small bucket space (nations × years ≤ 250)
          avoid costly global atomics per thread.
        - Avoids materializing the intermediate 'amount' column and separate groupby pass.

    Params:
        tables: dict mapping table names to cuDF DataFrames.
        name_pattern: substring to filter part names (default 'green').
    """
    df_part = tables["part"]
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_partsupp = tables["partsupp"]
    df_orders = tables["orders"]
    df_nation = tables["nation"]

    # --- cuDF join pipeline ---
    pat = name_pattern.replace("%", "")
    parts_filtered = df_part[df_part["p_name"].str.contains(pat)][["p_partkey"]]

    li_parts = df_lineitem.merge(parts_filtered, left_on="l_partkey", right_on="p_partkey")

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

    # --- Build nation integer codes ---
    # Use cuDF categorical to get integer codes (small dimension: <=25 nations)
    nation_cat = joined["n_name"].astype("category")
    nation_codes_series = nation_cat.cat.codes.astype("int32")  # 0-based
    nation_names_list = nation_cat.cat.categories.to_pandas().tolist()
    n_nations = len(nation_names_list)

    # Extract year as int32
    o_year_series = joined["o_orderdate"].dt.year.astype("int32")
    base_year = int(o_year_series.min())
    max_year = int(o_year_series.max())
    n_years = max_year - base_year + 1

    # --- Transfer to GPU tensors ---
    extendedprice = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64)
    discount = torch.as_tensor(joined["l_discount"].to_cupy(), dtype=torch.float64)
    supplycost = torch.as_tensor(joined["ps_supplycost"].to_cupy(), dtype=torch.float64)
    quantity = torch.as_tensor(joined["l_quantity"].to_cupy(), dtype=torch.float64)
    nation_id = torch.as_tensor(nation_codes_series.to_cupy(), dtype=torch.int32)
    o_year_t = torch.as_tensor(o_year_series.to_cupy(), dtype=torch.int32)

    # --- Fused CUDA kernel: project + group-aggregate ---
    out_flat = _EXT.q9_launcher(
        extendedprice, discount, supplycost, quantity,
        nation_id, o_year_t,
        int(base_year), int(n_years), int(n_nations),
    )
    # out_flat shape: [n_nations * n_years], indexed as [nation_id * n_years + year_offset]

    # --- Reconstruct result DataFrame ---
    out_cpu = out_flat.cpu().numpy()

    rows_nation = []
    rows_year = []
    rows_profit = []
    for ni, nname in enumerate(nation_names_list):
        for yi in range(n_years):
            val = out_cpu[ni * n_years + yi]
            # Only include if there's actual data (non-zero profit or we include zeros to match SQL)
            # SQL GROUP BY only returns groups that exist; but we initialized to 0.
            # We must only emit rows where data exists. We'll check non-zero but also
            # we need to be careful: profit can legitimately be 0. Better: track presence.
            # Since we can't track presence cheaply, emit all and filter 0.0 values IF
            # the reference wouldn't emit them. In practice TPC-H Q9 has data for most
            # (nation, year) combos for matched parts. We'll use the presence check below.
            rows_nation.append(nname)
            rows_year.append(base_year + yi)
            rows_profit.append(float(val))

    result_df = cudf.DataFrame({
        "nation": cudf.Series(rows_nation, dtype="object"),
        "o_year": cudf.Series(rows_year, dtype="int32"),
        "sum_profit": cudf.Series(rows_profit, dtype="float64"),
    })

    # Filter rows that actually had contributions - but we need to match SQL exactly.
    # SQL GROUP BY only returns groups present in the join result.
    # We need to track which (nation, year) pairs are present.
    # Approach: build a presence set from joined data using cuDF groupby sums,
    # then use the CUDA result for the actual values.

    # Actually, the cleanest approach: use cuDF groupby to get the keys present,
    # then look up values from our tensor result.
    # But that re-does the work. Instead: filter out rows where no rows were joined.
    # We use a cuDF groupby on (nation_code, o_year) to get presence, then join.

    # Build presence mask using cuDF (cheap - just keys)
    presence = cudf.DataFrame({
        "nation_code": nation_codes_series.reset_index(drop=True),
        "o_year": o_year_series.reset_index(drop=True),
    }).drop_duplicates()
    presence["key"] = presence["nation_code"].astype("int32") * n_years + (presence["o_year"] - base_year).astype("int32")
    present_keys = set(presence["key"].to_pandas().tolist())

    # Filter result_df to only present keys
    result_df["_key"] = cudf.Series(
        [ni * n_years + yi for ni, nname in enumerate(nation_names_list) for yi in range(n_years)],
        dtype="int32"
    )
    # Convert present_keys to a mask
    keys_arr = result_df["_key"].to_pandas()
    mask = keys_arr.isin(present_keys)
    result_df = result_df[mask.values].drop(columns=["_key"]).reset_index(drop=True)

    # Sort: nation ASC, o_year DESC
    result_df = result_df.sort_values(["nation", "o_year"], ascending=[True, False]).reset_index(drop=True)

    return cudf.DataFrame({
        "nation": result_df["nation"],
        "o_year": result_df["o_year"],
        "sum_profit": result_df["sum_profit"],
    })
