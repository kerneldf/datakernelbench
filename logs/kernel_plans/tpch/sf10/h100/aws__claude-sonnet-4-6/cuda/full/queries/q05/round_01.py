import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

# ---------------------------------------------------------------------------
# CUDA device code: fused scatter-add kernel for per-nation revenue
# ---------------------------------------------------------------------------
_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define BLOCK_SIZE 1024

// Fused kernel: for each row in the joined table, compute revenue and atomicAdd
// into the per-nation output bucket. Uses double precision throughout.
// One atomicAdd per block (shared-memory reduce first) for each nation bucket.
// Since nations are few (<=25 for TPC-H), per-nation reduce in shared memory
// and one global atomicAdd per block per nation that has a contribution.
//
// Strategy: each thread handles one row, accumulates into shared memory
// per-nation accumulators, then thread 0 atomics the results to global output.
// This avoids per-thread global atomics for a small number of nations.

__global__ void q5_revenue_kernel(
    const double* __restrict__ price_ptr,
    const double* __restrict__ discount_ptr,
    const int32_t* __restrict__ nation_id_ptr,
    double* __restrict__ out_ptr,          // shape [num_nations]
    int32_t num_nations,
    int64_t n_elements
) {
    // Dynamic shared memory layout: num_nations doubles
    extern __shared__ double smem[];
    // Initialize shared accumulators
    for (int i = threadIdx.x; i < num_nations; i += blockDim.x) {
        smem[i] = 0.0;
    }
    __syncthreads();

    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elements) {
        double price = price_ptr[idx];
        double disc  = discount_ptr[idx];
        double rev   = price * (1.0 - disc);
        int32_t nid  = nation_id_ptr[idx];
        atomicAdd(&smem[nid], rev);
    }
    __syncthreads();

    // Thread 0 of each block flushes shared accumulators to global output
    if (threadIdx.x == 0) {
        for (int i = 0; i < num_nations; i++) {
            if (smem[i] != 0.0) {
                atomicAdd(&out_ptr[i], smem[i]);
            }
        }
    }
}

// When num_nations is small (<=32), use per-nation warp reduce then atomicAdd
// For TPC-H the region typically has 5 nations (ASIA etc.), so this is ideal.
torch::Tensor q5_launcher(
    torch::Tensor price,
    torch::Tensor discount,
    torch::Tensor nation_id,
    int32_t num_nations
) {
    TORCH_CHECK(price.scalar_type() == torch::kFloat64, "price must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(nation_id.scalar_type() == torch::kInt32, "nation_id must be int32");
    TORCH_CHECK(price.is_cuda(), "price must be on CUDA");
    TORCH_CHECK(discount.is_cuda(), "discount must be on CUDA");
    TORCH_CHECK(nation_id.is_cuda(), "nation_id must be on CUDA");

    price      = price.contiguous();
    discount   = discount.contiguous();
    nation_id  = nation_id.contiguous();

    int64_t n = price.numel();
    TORCH_CHECK(n == discount.numel() && n == nation_id.numel(),
                "tensor size mismatch");

    // Output: per-nation revenue
    auto out = torch::zeros({(int64_t)num_nations},
                            torch::dtype(torch::kFloat64).device(price.device()));

    int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    // shared memory: num_nations doubles per block
    size_t smem_bytes = (size_t)num_nations * sizeof(double);

    q5_revenue_kernel<<<blocks, BLOCK_SIZE, smem_bytes>>>(
        price.data_ptr<double>(),
        discount.data_ptr<double>(),
        nation_id.data_ptr<int32_t>(),
        out.data_ptr<double>(),
        num_nations,
        n
    );

    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q5_launcher", &q5_launcher,
          "TPC-H Q5 per-nation revenue aggregation (fused CUDA kernel)");
}
'''

def _load_cuda_ext():
    """Compile the CUDA extension once at import time."""
    tmpdir = tempfile.mkdtemp(prefix="q5_cuda_")
    cu_path = os.path.join(tmpdir, "_q5_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q5_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda_ext()


def _query_core(
    nation_id: torch.Tensor,        # int32, per-row nation index
    l_extendedprice: torch.Tensor,  # float64
    l_discount: torch.Tensor,       # float64
    num_nations: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Fused CUDA kernel:
      - Runs on GPU (CUDA)
      - One pass over (price, discount, nation_id)
      - Shared-memory per-nation accumulation in each block
      - One atomicAdd per block per nation to global output
      - Returns (sorted nation_ids, sorted revenues) both descending by revenue
    """
    # Ensure nation_id is int32
    if nation_id.dtype != torch.int32:
        nation_id = nation_id.to(torch.int32)

    # Launch fused kernel -> per-nation revenue tensor
    revenue_per_nation: torch.Tensor = _EXT.q5_launcher(
        l_extendedprice, l_discount, nation_id, num_nations
    )

    # Sort descending by revenue (small num_nations, cheap sort)
    order = torch.argsort(revenue_per_nation, descending=True)
    nation_ids_sorted = torch.arange(
        num_nations, dtype=torch.int64, device=revenue_per_nation.device
    )[order]
    revenue_sorted = revenue_per_nation[order]
    return nation_ids_sorted, revenue_sorted


def run_query(
    tables: dict[str, cudf.DataFrame],
    region_name: str = "ASIA",
    orderdate_lo: str = "1994-01-01",
    orderdate_hi: str = "1995-01-01",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT n_name, sum(l_extendedprice * (1 - l_discount)) AS revenue
        FROM customer, orders, lineitem, supplier, nation, region
        WHERE c_custkey = o_custkey AND l_orderkey = o_orderkey
          AND l_suppkey = s_suppkey AND c_nationkey = s_nationkey
          AND s_nationkey = n_nationkey AND n_regionkey = r_regionkey
          AND r_name = 'ASIA'
          AND o_orderdate >= DATE '1994-01-01'
          AND o_orderdate <  DATE '1995-01-01'
        GROUP BY n_name ORDER BY revenue DESC;

    Description:
        TPC-H Q5 — Local supplier volume query.

        Pipeline:
        - cuDF: string filter on region, join nation→region, date filter on
          orders (int32 epoch-day comparison), join chain
          customer→orders→lineitem→supplier→nation (all on GPU via cuDF).
          The nation-key equality filter c_nationkey == s_nationkey is applied
          after the supplier join to enforce the same-nation constraint.
        - CUDA hot path (_query_core): one fused kernel launch over the joined
          (price, discount, nation_id) columns. Each thread computes
          price * (1 - discount), accumulates into shared-memory per-nation
          accumulators (TPC-H has ≤5 nations per region), then one atomicAdd
          per block per active nation to the global output tensor.
          This is memory-bound; fusion avoids 3 separate HBM passes and
          eliminates temporary intermediate tensors.

    Params:
        tables:        dict of cudf.DataFrames keyed by TPC-H table name.
        region_name:   region filter string (default "ASIA").
        orderdate_lo:  inclusive lower bound on o_orderdate (default "1994-01-01").
        orderdate_hi:  exclusive upper bound on o_orderdate (default "1995-01-01").
    """
    df_customer = tables["customer"]
    df_orders   = tables["orders"]
    df_lineitem = tables["lineitem"]
    df_supplier = tables["supplier"]
    df_nation   = tables["nation"]
    df_region   = tables["region"]

    # --- Date bounds (int32 epoch days) ---
    lo_days = int(pd.to_datetime(orderdate_lo).timestamp() // 86400)
    hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)

    # --- 1. Filter region → get matching regionkey ---
    region_f = df_region[df_region["r_name"] == region_name][["r_regionkey"]]

    # --- 2. Filter nation to the target region ---
    nation_f = df_nation.merge(region_f, left_on="n_regionkey", right_on="r_regionkey")[
        ["n_nationkey", "n_name"]
    ]

    # Build compact nation_id mapping (n_nationkey → 0..K-1)
    nations_unique = (
        nation_f.drop_duplicates()
        .sort_values("n_nationkey")
        .reset_index(drop=True)
    )
    nations_unique["nation_id"] = cudf.Series(
        range(len(nations_unique)), dtype="int32"
    )
    num_nations = int(len(nations_unique))

    # Set of valid nation keys (for supplier/customer filter)
    valid_nationkeys = nations_unique["n_nationkey"]  # cudf.Series

    # --- 3. Filter orders by date (int32 epoch days, one column) ---
    odate_days = (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")
    date_mask = (odate_days >= lo_days) & (odate_days < hi_days)
    orders_f = df_orders.loc[date_mask, ["o_orderkey", "o_custkey"]]

    # --- 4. Filter customer to valid nation keys (reduces join size) ---
    customer_f = df_customer[
        df_customer["c_nationkey"].isin(valid_nationkeys)
    ][["c_custkey", "c_nationkey"]]

    # --- 5. customer × orders → co ---
    co = customer_f.merge(orders_f, left_on="c_custkey", right_on="o_custkey")[
        ["c_nationkey", "o_orderkey"]
    ]

    # --- 6. co × lineitem → col ---
    col = co.merge(
        df_lineitem[["l_orderkey", "l_suppkey", "l_extendedprice", "l_discount"]],
        left_on="o_orderkey",
        right_on="l_orderkey",
    )[["c_nationkey", "l_suppkey", "l_extendedprice", "l_discount"]]

    # --- 7. col × supplier (filtered to valid nations) → apply nationkey equality ---
    supplier_f = df_supplier[
        df_supplier["s_nationkey"].isin(valid_nationkeys)
    ][["s_suppkey", "s_nationkey"]]

    cols = col.merge(supplier_f, left_on="l_suppkey", right_on="s_suppkey")[
        ["c_nationkey", "s_nationkey", "l_extendedprice", "l_discount"]
    ]
    # Enforce same-nation constraint
    cols = cols[cols["c_nationkey"] == cols["s_nationkey"]]

    # --- 8. Join with nation_id mapping ---
    final_df = cols.merge(
        nations_unique[["n_nationkey", "nation_id"]],
        left_on="s_nationkey",
        right_on="n_nationkey",
    )[["nation_id", "l_extendedprice", "l_discount"]]

    # --- 9. Tensorize and launch fused CUDA kernel ---
    nation_id_t = torch.as_tensor(
        final_df["nation_id"].to_cupy(), dtype=torch.int32
    )
    price_t = torch.as_tensor(
        final_df["l_extendedprice"].to_cupy(), dtype=torch.float64
    )
    discount_t = torch.as_tensor(
        final_df["l_discount"].to_cupy(), dtype=torch.float64
    )

    nation_ids_sorted, revenue_sorted = _query_core(
        nation_id_t, price_t, discount_t, num_nations
    )

    # --- 10. Map back to n_name and build output DataFrame ---
    result_nid = cudf.Series(nation_ids_sorted.to(torch.int32), dtype="int32")
    result_rev = cudf.Series(revenue_sorted, dtype="float64")

    result = cudf.DataFrame({"nation_id": result_nid, "revenue": result_rev})
    result = result.merge(
        nations_unique[["nation_id", "n_name"]], on="nation_id"
    )
    result = result.sort_values("revenue", ascending=False).reset_index(drop=True)

    return cudf.DataFrame({
        "n_name": result["n_name"],
        "revenue": result["revenue"],
    })
