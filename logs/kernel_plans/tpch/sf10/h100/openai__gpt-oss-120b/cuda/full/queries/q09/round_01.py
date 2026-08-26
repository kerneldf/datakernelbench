import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

# ==============================================================
# CUDA source: fused kernel for amount computation + group‑by sum
# ==============================================================

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 1024

// ------------------------------------------------------------------
// Kernel: for each row compute profit amount and atomically add to
// the per‑group accumulator indexed by (nation_key * year_range +
// (year - year_min)).
// ------------------------------------------------------------------
__global__ void q9_kernel(
    const double* __restrict__ price,
    const double* __restrict__ discount,
    const double* __restrict__ supplycost,
    const double* __restrict__ quantity,
    const int32_t* __restrict__ nation_key,
    const int32_t* __restrict__ year,
    const int32_t year_min,
    const int32_t year_range,
    double* __restrict__ out,
    const int64_t n)
{
    const int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // profit = l_extendedprice * (1 - l_discount) - ps_supplycost * l_quantity
    const double amt = price[idx] * (1.0 - discount[idx]) - supplycost[idx] * quantity[idx];

    const int32_t nk = nation_key[idx];
    const int32_t yr = year[idx];
    const int32_t out_idx = nk * year_range + (yr - year_min);
    atomicAdd(&out[out_idx], amt);
}

// ------------------------------------------------------------------
// Launcher: checks tensors, allocates output buffer, launches kernel,
// and returns the 1‑D result tensor (size = (max_nation+1)*year_range).
// ------------------------------------------------------------------
torch::Tensor q9_launcher(
    torch::Tensor price,
    torch::Tensor discount,
    torch::Tensor supplycost,
    torch::Tensor quantity,
    torch::Tensor nation_key,
    torch::Tensor year,
    const int32_t max_nation_key,
    const int32_t year_min,
    const int32_t year_max)
{
    TORCH_CHECK(price.is_cuda() && discount.is_cuda() && supplycost.is_cuda()
                && quantity.is_cuda() && nation_key.is_cuda() && year.is_cuda(),
                "All input tensors must be CUDA tensors");

    // ensure proper dtypes
    TORCH_CHECK(price.scalar_type() == torch::kFloat64, "price must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(supplycost.scalar_type() == torch::kFloat64, "supplycost must be float64");
    TORCH_CHECK(quantity.scalar_type() == torch::kFloat64, "quantity must be float64");
    TORCH_CHECK(nation_key.scalar_type() == torch::kInt32, "nation_key must be int32");
    TORCH_CHECK(year.scalar_type() == torch::kInt32, "year must be int32");

    price = price.contiguous();
    discount = discount.contiguous();
    supplycost = supplycost.contiguous();
    quantity = quantity.contiguous();
    nation_key = nation_key.contiguous();
    year = year.contiguous();

    const int64_t n = price.numel();
    const int32_t year_range = year_max - year_min + 1;
    const int64_t out_size = static_cast<int64_t>(max_nation_key + 1) * year_range;

    auto opts = price.options();
    torch::Tensor out = torch::zeros({out_size}, opts);

    const int blocks = static_cast<int>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    q9_kernel<<<blocks, BLOCK_SIZE>>>(
        price.data_ptr<double>(),
        discount.data_ptr<double>(),
        supplycost.data_ptr<double>(),
        quantity.data_ptr<double>(),
        nation_key.data_ptr<int32_t>(),
        year.data_ptr<int32_t>(),
        year_min,
        year_range,
        out.data_ptr<double>(),
        n);

    cudaDeviceSynchronize();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q9_launcher", &q9_launcher, "TPC‑H Q9 fused profit aggregation (CUDA)");
}
'''

def _load_cuda():
    """Write the CUDA source to a temporary file and compile it with torch.utils.cpp_extension."""
    tmpdir = tempfile.mkdtemp(prefix="tpch_q9_cuda_")
    cu_path = os.path.join(tmpdir, "q9_kernel.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="tpch_q9_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )

# Compile once on import
_EXT = _load_cuda()

# ==============================================================
# Helper that invokes the compiled kernel
# ==============================================================

def _launch_q9(
    price: torch.Tensor,
    discount: torch.Tensor,
    supplycost: torch.Tensor,
    quantity: torch.Tensor,
    nation_key: torch.Tensor,
    year: torch.Tensor,
    max_nation_key: int,
    year_min: int,
    year_max: int,
) -> torch.Tensor:
    """Execute the fused CUDA kernel and obtain a flat result tensor."""
    out = _EXT.q9_launcher(
        price,
        discount,
        supplycost,
        quantity,
        nation_key,
        year,
        max_nation_key,
        year_min,
        year_max,
    )
    return out

# ==============================================================
# Public query API
# ==============================================================

def run_query(
    tables: dict[str, cudf.DataFrame],
    name_pattern: str = "green",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT nation, o_year, sum(amount) AS sum_profit
        FROM (
            SELECT n_name AS nation,
                   EXTRACT(YEAR FROM o_orderdate) AS o_year,
                   l_extendedprice * (1 - l_discount) - ps_supplycost * l_quantity AS amount
            FROM part, supplier, lineitem, partsupp, orders, nation
            WHERE s_suppkey = l_suppkey
              AND ps_suppkey = l_suppkey
              AND ps_partkey = l_partkey
              AND p_partkey = l_partkey
              AND o_orderkey = l_orderkey
              AND s_nationkey = n_nationkey
              AND p_name LIKE '%green%')
        AS profit
        GROUP BY nation, o_year
        ORDER BY nation ASC, o_year DESC;
    Description:
        All join work is performed with cuDF (high‑performance GPU dataframe).
        After the final join we fuse the profit computation and the
        GROUP‑BY aggregation into a single CUDA kernel.  The kernel
        computes the per‑row amount and atomically accumulates it into a
        small (nation × year) buffer, avoiding an intermediate `amount`
        column and a costly cuDF `groupby`.  This reduces memory traffic
        and the number of kernel launches, yielding a faster end‑to‑end
        execution on H100.
    Params:
        tables (dict[str, cudf.DataFrame]): mapping of table name to DataFrame.
        name_pattern (str): substring (without wildcards) to match part names.
    Returns:
        cudf.DataFrame with columns ['nation', 'o_year', 'sum_profit'].
    """
    # ------------------------------------------------------------------
    # 1) Pull out the individual tables
    # ------------------------------------------------------------------
    df_part = tables["part"]
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_partsupp = tables["partsupp"]
    df_orders = tables["orders"]
    df_nation = tables["nation"]

    # ------------------------------------------------------------------
    # 2) Filter parts by name pattern (case‑sensitive like reference)
    # ------------------------------------------------------------------
    pat = name_pattern.replace("%", "")
    parts_filtered = df_part[df_part["p_name"].str.contains(pat)][["p_partkey"]]

    # ------------------------------------------------------------------
    # 3) Perform the join chain – keep only columns required for the
    #    final profit calculation.
    # ------------------------------------------------------------------
    li_parts = df_lineitem.merge(
        parts_filtered, left_on="l_partkey", right_on="p_partkey"
    )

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

    # ------------------------------------------------------------------
    # 4) Materialise GPU tensors for the columns used in the kernel
    # ------------------------------------------------------------------
    price_t = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64)
    discount_t = torch.as_tensor(joined["l_discount"].to_cupy(), dtype=torch.float64)
    supplycost_t = torch.as_tensor(joined["ps_supplycost"].to_cupy(), dtype=torch.float64)
    quantity_t = torch.as_tensor(joined["l_quantity"].to_cupy(), dtype=torch.float64)

    # nation key (int32) – use the supplier side key which matches nation primary key
    nation_key_t = torch.as_tensor(joined["s_nationkey"].to_cupy(), dtype=torch.int32)

    # year extracted from orderdate
    year_series = joined["o_orderdate"].dt.year.astype("int32")
    year_t = torch.as_tensor(year_series.to_cupy(), dtype=torch.int32)

    # ------------------------------------------------------------------
    # 5) Determine the aggregation buffer dimensions
    # ------------------------------------------------------------------
    year_min = int(year_series.min())
    year_max = int(year_series.max())
    max_nation_key = int(joined["s_nationkey"].max())

    # ------------------------------------------------------------------
    # 6) Launch fused CUDA kernel
    # ------------------------------------------------------------------
    flat_out = _launch_q9(
        price_t,
        discount_t,
        supplycost_t,
        quantity_t,
        nation_key_t,
        year_t,
        max_nation_key,
        year_min,
        year_max,
    )

    year_range = year_max - year_min + 1
    # reshape to (nation_key+1, year_range)
    out_tensor = flat_out.view(max_nation_key + 1, year_range)

    # ------------------------------------------------------------------
    # 7) Extract non‑zero groups and build the result DataFrame
    # ------------------------------------------------------------------
    nz_nk, nz_yr = torch.nonzero(out_tensor != 0, as_tuple=True)
    sums = out_tensor[nz_nk, nz_yr]

    # Convert to host numpy / pandas for final assembly (tiny result set)
    nation_keys = nz_nk.cpu().numpy()
    years = (nz_yr.cpu().numpy() + year_min).astype("int32")
    profits = sums.cpu().numpy()

    # Map nation key → nation name using the original nation table
    nation_map = (
        df_nation[["n_nationkey", "n_name"]]
        .to_pandas()
        .set_index("n_nationkey")["n_name"]
        .to_dict()
    )
    nations = [nation_map.get(k, "UNKNOWN") for k in nation_keys]

    df_result = pd.DataFrame(
        {"nation": nations, "o_year": years, "sum_profit": profits}
    )
    df_result = df_result.sort_values(["nation", "o_year"], ascending=[True, False])
    df_result = df_result.reset_index(drop=True)

    return cudf.DataFrame.from_pandas(df_result)
