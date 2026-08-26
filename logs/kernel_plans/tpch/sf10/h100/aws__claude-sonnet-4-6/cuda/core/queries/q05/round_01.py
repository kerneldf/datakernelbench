import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <vector>

#define BLOCK_SIZE 1024

// Fused kernel: compute revenue per nation group using shared-memory block reduction
// then single atomicAdd per block per nation bucket.
// nation_id is a compact int64 index [0, num_nations).
__global__ void q5_revenue_kernel(
    const double* __restrict__ price_ptr,
    const double* __restrict__ discount_ptr,
    const int64_t* __restrict__ nation_id_ptr,
    double* __restrict__ out_ptr,
    int64_t n_elements,
    int64_t num_nations
) {
    // Each block handles a contiguous chunk; per-thread accumulate into local partial
    // then block-level tree reduce per nation.
    // For small num_nations (<=32 typically for TPC-H), use a small shared array per nation.
    // We support up to 64 nations in shared memory.
    extern __shared__ double smem[]; // size: num_nations * BLOCK_SIZE doubles -- too large for many nations
    // Better approach: each thread accumulates its own partial revenue, then we do
    // a per-nation warp/block reduce. Since num_nations is small (<=25 for TPC-H),
    // use a shared array of size num_nations per block, accumulate with atomics in shared.
    // This avoids the large smem issue.
    
    // smem layout: double[num_nations]
    // Zero-initialize shared memory
    for (int i = threadIdx.x; i < num_nations; i += blockDim.x) {
        smem[i] = 0.0;
    }
    __syncthreads();

    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elements) {
        double price = price_ptr[idx];
        double disc = discount_ptr[idx];
        int64_t nid = nation_id_ptr[idx];
        double rev = price * (1.0 - disc);
        // Atomic add into shared memory (double atomicAdd in shared is supported on sm_60+)
        atomicAdd(&smem[nid], rev);
    }
    __syncthreads();

    // Thread 0 flushes per-nation shared sums to global
    if (threadIdx.x == 0) {
        for (int i = 0; i < num_nations; i++) {
            if (smem[i] != 0.0)
                atomicAdd(&out_ptr[i], smem[i]);
        }
    }
}

// Launcher: returns per-nation revenue tensor
torch::Tensor q5_launcher(
    torch::Tensor price,
    torch::Tensor discount,
    torch::Tensor nation_id,
    int64_t num_nations
) {
    TORCH_CHECK(price.scalar_type() == torch::kFloat64, "price must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(nation_id.scalar_type() == torch::kInt64, "nation_id must be int64");
    TORCH_CHECK(price.is_cuda(), "price must be CUDA tensor");
    TORCH_CHECK(discount.is_cuda(), "discount must be CUDA tensor");
    TORCH_CHECK(nation_id.is_cuda(), "nation_id must be CUDA tensor");

    price = price.contiguous();
    discount = discount.contiguous();
    nation_id = nation_id.contiguous();

    int64_t n = price.numel();
    TORCH_CHECK(n > 0, "empty input");

    auto out = torch::zeros({num_nations}, price.options());

    int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    // Shared memory: one double per nation
    size_t smem_bytes = (size_t)num_nations * sizeof(double);

    q5_revenue_kernel<<<blocks, BLOCK_SIZE, smem_bytes>>>(
        price.data_ptr<double>(),
        discount.data_ptr<double>(),
        nation_id.data_ptr<int64_t>(),
        out.data_ptr<double>(),
        n,
        num_nations
    );

    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q5_launcher", &q5_launcher, "TPC-H Q5 per-nation revenue (CUDA fused kernel)");
}
'''

def _load_cuda():
    """Load and compile the CUDA extension once at import time."""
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
        verbose=False,
    )

_EXT = _load_cuda()


def _query_core(
    nation_id: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    num_nations: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Optimized compute hot path for TPC-H Q5.

    Runs entirely on GPU via a fused CUDA kernel that:
      1. Loads price, discount, and nation_id with coalesced access.
      2. Computes revenue = price * (1 - discount) in registers.
      3. Accumulates into per-nation shared-memory buckets (atomicAdd in shared memory),
         one double per nation — cheap since num_nations is small (<=25 for TPC-H).
      4. Thread 0 of each block flushes block-local nation sums to global via atomicAdd,
         reducing global atomic pressure by BLOCK_SIZE (1024x fewer global atomics).
      5. Returns nation indices and revenues sorted by revenue descending.

    This is memory-bound (few FLOPs per byte). The fused single-pass kernel avoids
    multiple HBM reads compared to eager PyTorch scatter_add with intermediate temporaries.

    Where: pure GPU CUDA kernel via torch.utils.cpp_extension.
    Why faster: one fused pass, shared-memory per-nation accumulation, 1024x fewer global atomics.
    """
    # Ensure tensors are contiguous CUDA float64/int64
    nation_id = nation_id.contiguous()
    l_extendedprice = l_extendedprice.contiguous()
    l_discount = l_discount.contiguous()

    # Launch fused CUDA kernel: returns tensor of shape [num_nations]
    out = _EXT.q5_launcher(
        l_extendedprice,
        l_discount,
        nation_id,
        int(num_nations),
    )

    # Sort by revenue descending
    nation_ids = torch.arange(num_nations, dtype=torch.int64, device=out.device)
    order = torch.argsort(out, descending=True)
    return nation_ids[order], out[order]


def run_query(
    tables: dict[str, cudf.DataFrame],
    region_name: str = "ASIA",
    orderdate_lo: str = "1994-01-01",
    orderdate_hi: str = "1995-01-01",
) -> cudf.DataFrame:
    """
    SQL: SELECT n_name, sum(l_extendedprice * (1 - l_discount)) AS revenue
         FROM customer, orders, lineitem, supplier, nation, region
         WHERE c_custkey = o_custkey AND l_orderkey = o_orderkey
           AND l_suppkey = s_suppkey AND c_nationkey = s_nationkey
           AND s_nationkey = n_nationkey AND n_regionkey = r_regionkey
           AND r_name = 'ASIA'
           AND o_orderdate >= DATE '1994-01-01'
           AND o_orderdate <  DATE '1995-01-01'
         GROUP BY n_name ORDER BY revenue DESC;
    Description: TPC-H Q5 — Local supplier volume for a region over one year.
    Params:
      region_name (str): region to filter on.
      orderdate_lo (str): inclusive lower bound on order date.
      orderdate_hi (str): exclusive upper bound on order date.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]
    df_region = tables["region"]

    lo_days = int(pd.to_datetime(orderdate_lo).timestamp() // 86400)
    hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)

    # Filter region
    region_f = df_region[df_region["r_name"] == region_name]
    # Nation within region
    nation_f = df_nation.merge(region_f[["r_regionkey"]], left_on="n_regionkey", right_on="r_regionkey")

    # Orders filtered by date
    orders_f = df_orders.copy()
    orders_f["o_orderdate_days"] = (orders_f["o_orderdate"].astype("int64") // 86400).astype("int32")
    orders_f = orders_f[
        (orders_f["o_orderdate_days"] >= lo_days)
        & (orders_f["o_orderdate_days"] < hi_days)
    ]

    # Join customer with orders on custkey
    co = df_customer[["c_custkey", "c_nationkey"]].merge(
        orders_f[["o_orderkey", "o_custkey"]], left_on="c_custkey", right_on="o_custkey"
    )

    # Join with lineitem on orderkey
    col = co.merge(
        df_lineitem[["l_orderkey", "l_suppkey", "l_extendedprice", "l_discount"]],
        left_on="o_orderkey", right_on="l_orderkey",
    )

    # Join with supplier on suppkey AND c_nationkey = s_nationkey
    cols = col.merge(
        df_supplier[["s_suppkey", "s_nationkey"]],
        left_on="l_suppkey", right_on="s_suppkey",
    )
    cols = cols[cols["c_nationkey"] == cols["s_nationkey"]]

    # Join with filtered nation on s_nationkey = n_nationkey
    final_df = cols.merge(
        nation_f[["n_nationkey", "n_name"]],
        left_on="s_nationkey", right_on="n_nationkey",
    )

    # Build nation_id mapping from distinct nations in filter
    nations_unique = nation_f[["n_nationkey", "n_name"]].drop_duplicates().sort_values("n_nationkey").reset_index(drop=True)
    nations_unique["nation_id"] = cudf.Series(range(len(nations_unique)), dtype="int64")

    final_df = final_df.merge(nations_unique[["n_nationkey", "nation_id"]], on="n_nationkey")

    num_nations = int(len(nations_unique))

    nation_ids_t, revenue_t = _query_core(
        torch.as_tensor(final_df["nation_id"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(final_df["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(final_df["l_discount"].to_cupy(), dtype=torch.float64),
        num_nations,
    )

    # Map back nation_id to n_name
    result_ids = cudf.Series(nation_ids_t, dtype="int64")
    result_rev = cudf.Series(revenue_t, dtype="float64")
    result = cudf.DataFrame({"nation_id": result_ids, "revenue": result_rev})
    result = result.merge(nations_unique[["nation_id", "n_name"]], on="nation_id")
    result = result.sort_values("revenue", ascending=False).reset_index(drop=True)

    return cudf.DataFrame({
        "n_name": result["n_name"],
        "revenue": result["revenue"],
    })
