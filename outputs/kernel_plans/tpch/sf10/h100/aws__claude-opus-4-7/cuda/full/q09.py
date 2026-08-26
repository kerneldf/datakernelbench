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

// Fused kernel: compute amount per row and atomically add to per-(nation,year) bin.
// Group key = nation_id * n_years + (year - year_base).
// n_groups is small (e.g. 25 nations * ~7 years = 175); we use global atomicAdd on doubles.
__global__ void q9_amount_groupby_kernel(
    const double*  __restrict__ price_ptr,
    const double*  __restrict__ disc_ptr,
    const double*  __restrict__ supplycost_ptr,
    const double*  __restrict__ qty_ptr,
    const int32_t* __restrict__ nation_ptr,
    const int32_t* __restrict__ year_ptr,
    int32_t year_base,
    int32_t n_years,
    double* __restrict__ out_ptr,   // length n_groups
    int64_t n_elements
) {
    int64_t idx = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (idx >= n_elements) return;

    double amount = price_ptr[idx] * (1.0 - disc_ptr[idx])
                  - supplycost_ptr[idx] * qty_ptr[idx];

    int32_t nat = nation_ptr[idx];
    int32_t yr  = year_ptr[idx];
    int32_t group = nat * n_years + (yr - year_base);
    atomicAdd(out_ptr + group, amount);
}

torch::Tensor q9_amount_groupby_launcher(
    torch::Tensor price,
    torch::Tensor disc,
    torch::Tensor supplycost,
    torch::Tensor qty,
    torch::Tensor nation_id,
    torch::Tensor year,
    int64_t year_base,
    int64_t n_years,
    int64_t n_nations
) {
    TORCH_CHECK(price.scalar_type() == torch::kFloat64);
    TORCH_CHECK(disc.scalar_type() == torch::kFloat64);
    TORCH_CHECK(supplycost.scalar_type() == torch::kFloat64);
    TORCH_CHECK(qty.scalar_type() == torch::kFloat64);
    TORCH_CHECK(nation_id.scalar_type() == torch::kInt32);
    TORCH_CHECK(year.scalar_type() == torch::kInt32);

    price = price.contiguous();
    disc = disc.contiguous();
    supplycost = supplycost.contiguous();
    qty = qty.contiguous();
    nation_id = nation_id.contiguous();
    year = year.contiguous();

    int64_t n = price.numel();
    int64_t n_groups = n_nations * n_years;
    auto out = torch::zeros({n_groups}, price.options());

    if (n == 0) return out;

    int64_t blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    q9_amount_groupby_kernel<<<blocks, BLOCK_SIZE>>>(
        price.data_ptr<double>(),
        disc.data_ptr<double>(),
        supplycost.data_ptr<double>(),
        qty.data_ptr<double>(),
        nation_id.data_ptr<int32_t>(),
        year.data_ptr<int32_t>(),
        (int32_t)year_base,
        (int32_t)n_years,
        out.data_ptr<double>(),
        n
    );
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q9_amount_groupby", &q9_amount_groupby_launcher,
          "TPC-H Q9 fused amount + group-by sum (CUDA)");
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
        extra_cuda_cflags=["-O3", "-arch=sm_90", "--use_fast_math"],
        with_cuda=True,
        build_directory=build_dir,
    )


_EXT = _load_cuda()


def run_query(tables: dict[str, cudf.DataFrame], name_pattern: str = "green") -> cudf.DataFrame:
    """
    SQL: SELECT nation, o_year, sum(amount) AS sum_profit FROM (
           SELECT n_name AS nation,
                  extract(year FROM o_orderdate) AS o_year,
                  l_extendedprice * (1 - l_discount) - ps_supplycost * l_quantity AS amount
           FROM part, supplier, lineitem, partsupp, orders, nation
           WHERE s_suppkey = l_suppkey AND ps_suppkey = l_suppkey
             AND ps_partkey = l_partkey AND p_partkey = l_partkey
             AND o_orderkey = l_orderkey AND s_nationkey = n_nationkey
             AND p_name LIKE '%green%') AS profit
         GROUP BY nation, o_year
         ORDER BY nation, o_year DESC;

    Description: TPC-H Q9. cuDF performs the multi-way joins and string filter.
    The hot path (per-row amount = price*(1-discount) - supplycost*quantity AND
    group-by on (nation, year)) is fused into a single CUDA kernel that writes
    directly into a small dense (n_nations * n_years) accumulator with global
    fp64 atomics. This eliminates the separate amount projection, materialized
    "amount" Series, and cuDF group-by reduction over millions of rows.

    Params: name_pattern (str): substring to filter part names.
    """
    df_part = tables["part"]
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_partsupp = tables["partsupp"]
    df_orders = tables["orders"]
    df_nation = tables["nation"]

    pat = name_pattern.replace("%", "")

    # Filter part by name pattern.
    parts_filtered = df_part[df_part["p_name"].str.contains(pat)][["p_partkey"]]

    # Join lineitem with filtered parts.
    li_parts = df_lineitem.merge(
        parts_filtered, left_on="l_partkey", right_on="p_partkey"
    )

    # Join with partsupp on (partkey, suppkey).
    li_ps = li_parts.merge(
        df_partsupp[["ps_partkey", "ps_suppkey", "ps_supplycost"]],
        left_on=["l_partkey", "l_suppkey"],
        right_on=["ps_partkey", "ps_suppkey"],
    )

    # Join with supplier to obtain s_nationkey.
    li_ps_s = li_ps.merge(
        df_supplier[["s_suppkey", "s_nationkey"]],
        left_on="l_suppkey",
        right_on="s_suppkey",
    )

    # Join with orders to obtain o_orderdate.
    li_ps_s_o = li_ps_s.merge(
        df_orders[["o_orderkey", "o_orderdate"]],
        left_on="l_orderkey",
        right_on="o_orderkey",
    )

    # Build a dense nation_id mapping (0..n_nations-1) to drive the kernel's bins.
    # We sort nations by name so n_name list aligns with nation_id.
    nation_small = df_nation[["n_nationkey", "n_name"]].sort_values("n_name").reset_index(drop=True)
    nation_small["nation_id"] = cudf.Series(
        range(len(nation_small)), dtype="int32"
    )
    n_nations = len(nation_small)

    joined = li_ps_s_o.merge(
        nation_small[["n_nationkey", "nation_id"]],
        left_on="s_nationkey",
        right_on="n_nationkey",
    )

    n_rows = len(joined)
    if n_rows == 0:
        return cudf.DataFrame({
            "nation": cudf.Series([], dtype=df_nation["n_name"].dtype),
            "o_year": cudf.Series([], dtype="int32"),
            "sum_profit": cudf.Series([], dtype="float64"),
        })

    # Year column.
    years = joined["o_orderdate"].dt.year.astype("int32")
    year_min = int(years.min())
    year_max = int(years.max())
    n_years = year_max - year_min + 1

    # Tensorize columns.
    price_t = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64)
    disc_t = torch.as_tensor(joined["l_discount"].to_cupy(), dtype=torch.float64)
    supplycost_t = torch.as_tensor(joined["ps_supplycost"].to_cupy(), dtype=torch.float64)
    qty_t = torch.as_tensor(joined["l_quantity"].to_cupy(), dtype=torch.float64)
    nation_id_t = torch.as_tensor(joined["nation_id"].to_cupy(), dtype=torch.int32)
    year_t = torch.as_tensor(years.to_cupy(), dtype=torch.int32)

    # Fused CUDA kernel: compute amount and group-by sum in one pass.
    out = _EXT.q9_amount_groupby(
        price_t, disc_t, supplycost_t, qty_t,
        nation_id_t, year_t,
        int(year_min), int(n_years), int(n_nations),
    )  # shape: [n_nations * n_years], fp64

    # Reshape to (n_nations, n_years) and pull back to cuDF.
    out_2d = out.view(n_nations, n_years)  # row=nation_id, col=year-year_min

    # Build result frame: iterate over the dense grid, then drop zero-only groups
    # to match reference output (groups present in joined data only).
    # We rebuild presence by checking which (nation_id, year) bins were touched.
    # Reference includes only groups that appeared post-join, but sum could
    # legitimately be 0.0; safer to mark presence with a parallel count.
    # Simpler: include every bin whose absolute sum != 0 OR that appears in data.
    # To avoid false drops on legit zero sums, derive presence via a small cuDF
    # pass on (nation_id, year).
    presence = (
        cudf.DataFrame({
            "nation_id": joined["nation_id"],
            "o_year": years,
        })
        .drop_duplicates()
        .reset_index(drop=True)
    )

    nat_ids = torch.as_tensor(presence["nation_id"].to_cupy(), dtype=torch.int64)
    yrs = torch.as_tensor(presence["o_year"].to_cupy(), dtype=torch.int64)
    flat_idx = nat_ids * n_years + (yrs - int(year_min))
    sums = out.index_select(0, flat_idx)

    # Map nation_id back to n_name.
    presence_pdf = cudf.DataFrame({
        "nation_id": presence["nation_id"],
        "o_year": presence["o_year"].astype("int32"),
        "sum_profit": cudf.Series(sums),
    })

    result = presence_pdf.merge(
        nation_small[["nation_id", "n_name"]], on="nation_id"
    )
    result = result.rename(columns={"n_name": "nation"})
    result = result[["nation", "o_year", "sum_profit"]]
    result = result.sort_values(
        ["nation", "o_year"], ascending=[True, False]
    ).reset_index(drop=True)

    return result
