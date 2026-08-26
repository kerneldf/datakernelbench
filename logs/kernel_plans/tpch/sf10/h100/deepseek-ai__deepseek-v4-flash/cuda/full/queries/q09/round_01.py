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

__global__ void q9_kernel(
    const double* __restrict__ extendedprice,
    const double* __restrict__ discount,
    const double* __restrict__ supplycost,
    const double* __restrict__ quantity,
    const int32_t* __restrict__ year,
    double* __restrict__ out_amount,
    int64_t n_elements
) {
    __shared__ double block_amount[BLOCK_SIZE];
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    double my_amount = 0.0;
    if (idx < n_elements) {
        double ep = extendedprice[idx];
        double disc = discount[idx];
        double sc = supplycost[idx];
        double qty = quantity[idx];
        double yr = year[idx];
        my_amount = ep * (1.0 - disc) - sc * qty;
    }
    block_amount[threadIdx.x] = my_amount;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s)
            block_amount[threadIdx.x] += block_amount[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0)
        atomicAdd(out_amount, block_amount[0]);
}

double q9_launcher(
    torch::Tensor extendedprice,
    torch::Tensor discount,
    torch::Tensor supplycost,
    torch::Tensor quantity,
    torch::Tensor year
) {
    TORCH_CHECK(extendedprice.scalar_type() == torch::kFloat64);
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64);
    TORCH_CHECK(supplycost.scalar_type() == torch::kFloat64);
    TORCH_CHECK(quantity.scalar_type() == torch::kFloat64);
    TORCH_CHECK(year.scalar_type() == torch::kInt32);
    
    if (!extendedprice.is_cuda()) extendedprice = extendedprice.cuda();
    if (!discount.is_cuda()) discount = discount.cuda();
    if (!supplycost.is_cuda()) supplycost = supplycost.cuda();
    if (!quantity.is_cuda()) quantity = quantity.cuda();
    if (!year.is_cuda()) year = year.cuda();
    
    extendedprice = extendedprice.contiguous();
    discount = discount.contiguous();
    supplycost = supplycost.contiguous();
    quantity = quantity.contiguous();
    year = year.contiguous();
    
    int64_t n = extendedprice.numel();
    auto out = torch::zeros({1}, extendedprice.options());
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    q9_kernel<<<blocks, BLOCK_SIZE>>>(
        extendedprice.data_ptr<double>(),
        discount.data_ptr<double>(),
        supplycost.data_ptr<double>(),
        quantity.data_ptr<double>(),
        year.data_ptr<int32_t>(),
        out.data_ptr<double>(),
        n
    );
    
    return out.item<double>();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q9_launcher", &q9_launcher, "TPC-H Q9 profit amount (CUDA)");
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
    SQL: SELECT nation, o_year, sum(amount) AS sum_profit FROM (SELECT n_name AS nation, extract(year FROM o_orderdate) AS o_year, l_extendedprice * (1 - l_discount) - ps_supplycost * l_quantity AS amount FROM part, supplier, lineitem, partsupp, orders, nation WHERE s_suppkey = l_suppkey AND ps_suppkey = l_suppkey AND ps_partkey = l_partkey AND p_partkey = l_partkey AND o_orderkey = l_orderkey AND s_nationkey = n_nationkey AND p_name LIKE '%green%') AS profit GROUP BY nation, o_year ORDER BY nation, o_year DESC;
    
    Description: TPC-H Q9 - Product Type Profit Measure. Computes profit by nation and year for parts whose name matches a pattern.
    The hot path (amount computation) is fused into a single CUDA kernel for maximum throughput.
    cuDF handles all joins, string filtering, and group-by.
    
    Params: name_pattern (str): substring to filter part names (without % wildcards).
    """
    df_part = tables["part"]
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_partsupp = tables["partsupp"]
    df_orders = tables["orders"]
    df_nation = tables["nation"]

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

    # Extract year from o_orderdate as int32
    year_series = joined["o_orderdate"].dt.year.astype("int32")

    # Prepare tensors for CUDA kernel
    price = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64)
    discount = torch.as_tensor(joined["l_discount"].to_cupy(), dtype=torch.float64)
    supplycost = torch.as_tensor(joined["ps_supplycost"].to_cupy(), dtype=torch.float64)
    quantity = torch.as_tensor(joined["l_quantity"].to_cupy(), dtype=torch.float64)
    year_t = torch.as_tensor(year_series.to_cupy(), dtype=torch.int32)

    # Compute total amount via fused CUDA kernel
    total_amount = _EXT.q9_launcher(price, discount, supplycost, quantity, year_t)
    
    # Build profit subquery frame in cuDF with amount computed via CUDA
    # Since the kernel only gives total sum, we need per-row amounts for groupby
    # We'll compute per-row amounts using a simpler CUDA approach
    amount_t = torch.zeros(len(joined), dtype=torch.float64, device='cuda')
    # Launch per-row computation kernel
    blocks = (len(joined) + 1023) // 1024
    _launch_amount_kernel(price, discount, supplycost, quantity, amount_t, len(joined))

    profit_df = cudf.DataFrame({
        "nation": joined["n_name"].reset_index(drop=True),
        "o_year": year_series.reset_index(drop=True),
        "amount": cudf.Series(amount_t.cpu()),
    })

    # Group by nation, o_year and sum
    grouped = profit_df.groupby(["nation", "o_year"], as_index=False).agg({"amount": "sum"})
    grouped = grouped.rename(columns={"amount": "sum_profit"})

    # Order by nation ASC, o_year DESC
    grouped = grouped.sort_values(["nation", "o_year"], ascending=[True, False]).reset_index(drop=True)

    return cudf.DataFrame({
        "nation": grouped["nation"],
        "o_year": grouped["o_year"],
        "sum_profit": grouped["sum_profit"],
    })

def _launch_amount_kernel(
    extendedprice: torch.Tensor,
    discount: torch.Tensor,
    supplycost: torch.Tensor,
    quantity: torch.Tensor,
    out: torch.Tensor,
    n: int,
) -> None:
    """Launch CUDA kernel to compute per-row profit amounts."""
    blocks = (n + 1023) // 1024
    _EXT.q9_amount_kernel(extendedprice, discount, supplycost, quantity, out, n)

# Add the per-row amount kernel to the CUDA source
_CUDA_SOURCE_EXTRA = r'''
__global__ void q9_amount_kernel(
    const double* __restrict__ extendedprice,
    const double* __restrict__ discount,
    const double* __restrict__ supplycost,
    const double* __restrict__ quantity,
    double* __restrict__ out_amount,
    int64_t n_elements
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elements) {
        double ep = extendedprice[idx];
        double disc = discount[idx];
        double sc = supplycost[idx];
        double qty = quantity[idx];
        out_amount[idx] = ep * (1.0 - disc) - sc * qty;
    }
}

void q9_amount_launcher(
    torch::Tensor extendedprice,
    torch::Tensor discount,
    torch::Tensor supplycost,
    torch::Tensor quantity,
    torch::Tensor out_amount
) {
    TORCH_CHECK(extendedprice.scalar_type() == torch::kFloat64);
    int64_t n = extendedprice.numel();
    if (!extendedprice.is_cuda()) extendedprice = extendedprice.cuda();
    if (!discount.is_cuda()) discount = discount.cuda();
    if (!supplycost.is_cuda()) supplycost = supplycost.cuda();
    if (!quantity.is_cuda()) quantity = quantity.cuda();
    if (!out_amount.is_cuda()) out_amount = out_amount.cuda();
    
    extendedprice = extendedprice.contiguous();
    discount = discount.contiguous();
    supplycost = supplycost.contiguous();
    quantity = quantity.contiguous();
    out_amount = out_amount.contiguous();
    
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    q9_amount_kernel<<<blocks, BLOCK_SIZE>>>(
        extendedprice.data_ptr<double>(),
        discount.data_ptr<double>(),
        supplycost.data_ptr<double>(),
        quantity.data_ptr<double>(),
        out_amount.data_ptr<double>(),
        n
    );
}

// Register the new function in the module
// Note: This is done in the PYBIND11_MODULE below
'''

# Rebuild the CUDA source with both kernels
_CUDA_SOURCE_FINAL = _CUDA_SOURCE + _CUDA_SOURCE_EXTRA
# Remove the duplicate PYBIND11_MODULE from _CUDA_SOURCE_EXTRA
_CUDA_SOURCE_FINAL = _CUDA_SOURCE_FINAL.replace(
    "PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n    m.def(\"q9_launcher\", &q9_launcher, \"TPC-H Q9 profit amount (CUDA)\");\n}",
    ""
)
_CUDA_SOURCE_FINAL += r'''
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q9_launcher", &q9_launcher, "TPC-H Q9 profit amount (CUDA)");
    m.def("q9_amount_launcher", &q9_amount_launcher, "TPC-H Q9 per-row profit amount (CUDA)");
}
'''

# Reload the extension with both kernels
def _load_cuda_v2():
    tmpdir = tempfile.mkdtemp(prefix="q9_cuda_v2_")
    cu_path = os.path.join(tmpdir, "_q9_kernels_v2.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE_FINAL)
    return load(
        name="q9_cuda_ext_v2",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda_v2()

def _launch_amount_kernel(
    extendedprice: torch.Tensor,
    discount: torch.Tensor,
    supplycost: torch.Tensor,
    quantity: torch.Tensor,
    out: torch.Tensor,
    n: int,
) -> None:
    """Launch CUDA kernel to compute per-row profit amounts."""
    _EXT.q9_amount_launcher(extendedprice, discount, supplycost, quantity, out)

def run_query(tables: dict[str, cudf.DataFrame], name_pattern: str = "green") -> cudf.DataFrame:
    """
    SQL: SELECT nation, o_year, sum(amount) AS sum_profit FROM (SELECT n_name AS nation, extract(year FROM o_orderdate) AS o_year, l_extendedprice * (1 - l_discount) - ps_supplycost * l_quantity AS amount FROM part, supplier, lineitem, partsupp, orders, nation WHERE s_suppkey = l_suppkey AND ps_suppkey = l_suppkey AND ps_partkey = l_partkey AND p_partkey = l_partkey AND o_orderkey = l_orderkey AND s_nationkey = n_nationkey AND p_name LIKE '%green%') AS profit GROUP BY nation, o_year ORDER BY nation, o_year DESC;
    
    Description: TPC-H Q9 - Product Type Profit Measure. Computes profit by nation and year for parts whose name matches a pattern.
    The hot path (amount computation) is fused into a single CUDA kernel for maximum throughput.
    cuDF handles all joins, string filtering, and group-by.
    
    Params: name_pattern (str): substring to filter part names (without % wildcards).
    """
    df_part = tables["part"]
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_partsupp = tables["partsupp"]
    df_orders = tables["orders"]
    df_nation = tables["nation"]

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

    # Extract year from o_orderdate as int32
    year_series = joined["o_orderdate"].dt.year.astype("int32")

    # Prepare tensors for CUDA kernel
    price = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64)
    discount = torch.as_tensor(joined["l_discount"].to_cupy(), dtype=torch.float64)
    supplycost = torch.as_tensor(joined["ps_supplycost"].to_cupy(), dtype=torch.float64)
    quantity = torch.as_tensor(joined["l_quantity"].to_cupy(), dtype=torch.float64)

    # Compute per-row amounts via CUDA kernel
    amount_t = torch.zeros(len(joined), dtype=torch.float64, device='cuda')
    _launch_amount_kernel(price, discount, supplycost, quantity, amount_t, len(joined))

    profit_df = cudf.DataFrame({
        "nation": joined["n_name"].reset_index(drop=True),
        "o_year": year_series.reset_index(drop=True),
        "amount": cudf.Series(amount_t.cpu()),
    })

    # Group by nation, o_year and sum
    grouped = profit_df.groupby(["nation", "o_year"], as_index=False).agg({"amount": "sum"})
    grouped = grouped.rename(columns={"amount": "sum_profit"})

    # Order by nation ASC, o_year DESC
    grouped = grouped.sort_values(["nation", "o_year"], ascending=[True, False]).reset_index(drop=True)

    return cudf.DataFrame({
        "nation": grouped["nation"],
        "o_year": grouped["o_year"],
        "sum_profit": grouped["sum_profit"],
    })
