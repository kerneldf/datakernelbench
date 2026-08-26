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

__global__ void q9_amount_kernel(
    const double* __restrict__ extendedprice,
    const double* __restrict__ discount,
    const double* __restrict__ supplycost,
    const double* __restrict__ quantity,
    double* __restrict__ amount,
    int64_t n_elements
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    // Process 4 elements per thread for better memory throughput
    int64_t base = idx * 4;
    for (int i = 0; i < 4; i++) {
        int64_t j = base + i;
        if (j < n_elements) {
            double ep   = extendedprice[j];
            double disc = discount[j];
            double sc   = supplycost[j];
            double qty  = quantity[j];
            amount[j] = ep * (1.0 - disc) - sc * qty;
        }
    }
}

torch::Tensor q9_amount_launcher(
    torch::Tensor extendedprice,
    torch::Tensor discount,
    torch::Tensor supplycost,
    torch::Tensor quantity
) {
    extendedprice = extendedprice.contiguous();
    discount      = discount.contiguous();
    supplycost    = supplycost.contiguous();
    quantity      = quantity.contiguous();

    int64_t n = extendedprice.numel();
    auto amount = torch::empty({n}, extendedprice.options());

    int blocks = (int)((n + BLOCK_SIZE * 4 - 1) / (BLOCK_SIZE * 4));
    q9_amount_kernel<<<blocks, BLOCK_SIZE>>>(
        extendedprice.data_ptr<double>(),
        discount.data_ptr<double>(),
        supplycost.data_ptr<double>(),
        quantity.data_ptr<double>(),
        amount.data_ptr<double>(),
        n
    );
    return amount;
}

// Fused project + reduce into (nation_id, year_offset) buckets
// Small bucket count (<=250) fits in shared memory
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
    extern __shared__ double smem[];
    int total_buckets = n_nations * n_years;

    for (int i = threadIdx.x; i < total_buckets; i += blockDim.x)
        smem[i] = 0.0;
    __syncthreads();

    // Each thread processes 4 elements
    int64_t base = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    for (int i = 0; i < 4; i++) {
        int64_t idx = base + i;
        if (idx < n_elements) {
            int32_t nid = nation_id[idx];
            int32_t yr  = year_offset[idx];
            if ((unsigned)nid < (unsigned)n_nations && (unsigned)yr < (unsigned)n_years) {
                double ep   = extendedprice[idx];
                double disc = discount[idx];
                double sc   = supplycost[idx];
                double qty  = quantity[idx];
                double amt  = ep * (1.0 - disc) - sc * qty;
                atomicAdd(&smem[nid * n_years + yr], amt);
            }
        }
    }
    __syncthreads();

    for (int i = threadIdx.x; i < total_buckets; i += blockDim.x) {
        double v = smem[i];
        if (v != 0.0)
            atomicAdd(&out[i], v);
    }
}

torch::Tensor q9_fused_launcher(
    torch::Tensor extendedprice,
    torch::Tensor discount,
    torch::Tensor supplycost,
    torch::Tensor quantity,
    torch::Tensor nation_id,
    torch::Tensor year_offset,
    int64_t n_nations,
    int64_t n_years
) {
    extendedprice = extendedprice.contiguous();
    discount      = discount.contiguous();
    supplycost    = supplycost.contiguous();
    quantity      = quantity.contiguous();
    nation_id     = nation_id.contiguous();
    year_offset   = year_offset.contiguous();

    int64_t n = extendedprice.numel();
    int total_buckets = (int)(n_nations * n_years);
    auto out = torch::zeros({total_buckets}, extendedprice.options());

    int blocks = (int)((n + (int64_t)BLOCK_SIZE * 4 - 1) / ((int64_t)BLOCK_SIZE * 4));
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
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q9_amount_launcher", &q9_amount_launcher, "Q9 amount compute");
    m.def("q9_fused_launcher",  &q9_fused_launcher,  "Q9 fused project+agg");
}
'''

_EXT = None


def _get_ext():
    global _EXT
    if _EXT is None:
        tmpdir = tempfile.mkdtemp(prefix="q9_cuda_")
        cu_path = os.path.join(tmpdir, "_q9_kernels.cu")
        build_dir = os.path.join(tmpdir, "build")
        os.makedirs(build_dir, exist_ok=True)
        with open(cu_path, "w") as f:
            f.write(_CUDA_SOURCE)
        _EXT = load(
            name="q9_cuda_ext",
            sources=[cu_path],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3", "-arch=sm_90"],
            with_cuda=True,
            build_directory=build_dir,
        )
    return _EXT


_EXT = _get_ext()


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

        Optimizations vs reference:
        1. Early column projection: only keep columns needed for each join step,
           reducing shuffle data volume significantly.
        2. Pre-join supplier→nation mapping (tiny: 100k rows) to attach nation_id
           to lineitem before the large joins, enabling integer-keyed groupby.
        3. CUDA fused kernel: single HBM pass for project+aggregate into shared-memory
           nation×year buckets (≤250 buckets, ~2KB smem), avoiding materializing amount
           column and separate groupby pass.
        4. Use integer nation_id throughout to avoid string operations in hot path.

    Params:
        tables: dict of cuDF DataFrames.
        name_pattern: substring to match in p_name (default 'green').
    """
    df_part     = tables["part"]
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_partsupp = tables["partsupp"]
    df_orders   = tables["orders"]
    df_nation   = tables["nation"]

    # --- Part filter (2M rows -> small subset) ---
    pat = name_pattern.replace("%", "")
    parts_mask = df_part["p_name"].str.contains(pat)
    parts_keys = df_part.loc[parts_mask, ["p_partkey"]]

    # --- Supplier -> nation join (100k x 25 = tiny) ---
    # Attach integer nation code to supplier
    nation_small = df_nation[["n_nationkey", "n_name"]].copy()
    nation_small["nation_code"] = nation_small["n_nationkey"].astype("int32")
    sup_nat = df_supplier[["s_suppkey", "s_nationkey"]].merge(
        nation_small[["n_nationkey", "nation_code", "n_name"]],
        left_on="s_nationkey", right_on="n_nationkey",
        how="inner",
    )[["s_suppkey", "nation_code", "n_name"]]

    # Build nation names list from this (ordered by code)
    nat_map = sup_nat[["nation_code", "n_name"]].drop_duplicates().sort_values("nation_code")
    nat_map_pd = nat_map.to_pandas()
    nation_names_list = nat_map_pd.set_index("nation_code")["n_name"].to_dict()
    n_nations = int(nat_map_pd["nation_code"].max()) + 1

    # --- Lineitem: only needed columns, filter by part ---
    li_cols = df_lineitem[["l_orderkey", "l_partkey", "l_suppkey",
                            "l_extendedprice", "l_discount", "l_quantity"]]
    li_parts = li_cols.merge(parts_keys, left_on="l_partkey", right_on="p_partkey", how="inner")

    # --- Join partsupp (8M rows) ---
    li_ps = li_parts.merge(
        df_partsupp[["ps_partkey", "ps_suppkey", "ps_supplycost"]],
        left_on=["l_partkey", "l_suppkey"],
        right_on=["ps_partkey", "ps_suppkey"],
        how="inner",
    )[["l_orderkey", "l_suppkey", "l_extendedprice", "l_discount", "l_quantity", "ps_supplycost"]]

    # --- Attach nation code via supplier (100k) ---
    li_ps_s = li_ps.merge(
        sup_nat,
        left_on="l_suppkey", right_on="s_suppkey",
        how="inner",
    )[["l_orderkey", "l_extendedprice", "l_discount", "l_quantity", "ps_supplycost", "nation_code"]]

    # --- Join orders for year (15M rows, only 2 cols) ---
    li_final = li_ps_s.merge(
        df_orders[["o_orderkey", "o_orderdate"]],
        left_on="l_orderkey", right_on="o_orderkey",
        how="inner",
    )

    # --- Compute year offset ---
    o_year_series = li_final["o_orderdate"].dt.year.astype("int32")
    base_year = int(o_year_series.min())
    max_year  = int(o_year_series.max())
    n_years   = max_year - base_year + 1
    year_offset_series = (o_year_series - base_year).astype("int32")

    # --- GPU tensors ---
    ep  = torch.as_tensor(li_final["l_extendedprice"].to_cupy(), dtype=torch.float64)
    dis = torch.as_tensor(li_final["l_discount"].to_cupy(),      dtype=torch.float64)
    sc  = torch.as_tensor(li_final["ps_supplycost"].to_cupy(),   dtype=torch.float64)
    qty = torch.as_tensor(li_final["l_quantity"].to_cupy(),      dtype=torch.float64)
    nid = torch.as_tensor(li_final["nation_code"].to_cupy(),     dtype=torch.int32)
    yr  = torch.as_tensor(year_offset_series.to_cupy(),          dtype=torch.int32)

    # --- Fused CUDA kernel: project + aggregate ---
    out_flat = _EXT.q9_fused_launcher(ep, dis, sc, qty, nid, yr, n_nations, n_years)
    torch.cuda.synchronize()

    out_cpu = out_flat.cpu().numpy()

    # --- Build result from unique (nation_code, year) keys ---
    # Use cuDF drop_duplicates for present keys
    keys_df = cudf.DataFrame({
        "nation_code": li_final["nation_code"].reset_index(drop=True),
        "o_year":      o_year_series.reset_index(drop=True),
    })
    unique_keys = keys_df.drop_duplicates().to_pandas()

    rows_nation = []
    rows_year   = []
    rows_profit = []

    for _, row in unique_keys.iterrows():
        ni = int(row["nation_code"])
        yr_val = int(row["o_year"])
        yi = yr_val - base_year
        bucket = ni * n_years + yi
        nname = nation_names_list.get(ni, "")
        rows_nation.append(nname)
        rows_year.append(yr_val)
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
