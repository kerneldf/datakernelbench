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

// Fused kernel for TPC-H Q8 core (default params produce 2 year groups: 1995, 1996).
// Inputs:
//   days_ptr    : int32 epoch days for o_orderdate
//   volume_ptr  : float64 volume = price*(1-discount)
//   is_brazil   : uint8 boolean
//   split_day   : int32 first day of 1996 — rows with day < split_day are 1995, else 1996
// Output:
//   out_ptr[4] = [sum_total_1995, sum_total_1996, sum_brazil_1995, sum_brazil_1996]
__global__ void q8_kernel(
    const int32_t* __restrict__ days_ptr,
    const double*  __restrict__ volume_ptr,
    const uint8_t* __restrict__ is_brazil_ptr,
    int32_t split_day,
    double* __restrict__ out_ptr,
    int64_t n_elements
) {
    __shared__ double s_t95[BLOCK_SIZE];
    __shared__ double s_t96[BLOCK_SIZE];
    __shared__ double s_b95[BLOCK_SIZE];
    __shared__ double s_b96[BLOCK_SIZE];

    int tid = threadIdx.x;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + tid;

    double t95 = 0.0, t96 = 0.0, b95 = 0.0, b96 = 0.0;
    if (idx < n_elements) {
        int32_t d = days_ptr[idx];
        double v = volume_ptr[idx];
        uint8_t br = is_brazil_ptr[idx];
        if (d < split_day) {
            t95 = v;
            if (br) b95 = v;
        } else {
            t96 = v;
            if (br) b96 = v;
        }
    }
    s_t95[tid] = t95;
    s_t96[tid] = t96;
    s_b95[tid] = b95;
    s_b96[tid] = b96;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_t95[tid] += s_t95[tid + s];
            s_t96[tid] += s_t96[tid + s];
            s_b95[tid] += s_b95[tid + s];
            s_b96[tid] += s_b96[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(&out_ptr[0], s_t95[0]);
        atomicAdd(&out_ptr[1], s_t96[0]);
        atomicAdd(&out_ptr[2], s_b95[0]);
        atomicAdd(&out_ptr[3], s_b96[0]);
    }
}

torch::Tensor q8_launcher(
    torch::Tensor days,         // int32
    torch::Tensor volume,       // float64
    torch::Tensor is_brazil,    // bool/uint8
    int64_t split_day
) {
    TORCH_CHECK(volume.scalar_type() == torch::kFloat64, "volume must be float64");
    TORCH_CHECK(days.scalar_type() == torch::kInt32, "days must be int32");

    if (!days.is_cuda())      days      = days.cuda();
    if (!volume.is_cuda())    volume    = volume.cuda();
    if (!is_brazil.is_cuda()) is_brazil = is_brazil.cuda();

    days      = days.contiguous();
    volume    = volume.contiguous();
    is_brazil = is_brazil.to(torch::kUInt8).contiguous();

    int64_t n = volume.numel();
    auto out = torch::zeros({4}, volume.options());

    if (n > 0) {
        int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
        q8_kernel<<<blocks, BLOCK_SIZE>>>(
            days.data_ptr<int32_t>(),
            volume.data_ptr<double>(),
            is_brazil.data_ptr<uint8_t>(),
            (int32_t)split_day,
            out.data_ptr<double>(),
            n
        );
    }
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q8_launcher", &q8_launcher, "TPC-H Q8 fused per-year aggregation (CUDA)");
}
'''


def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q8_cuda_")
    cu_path = os.path.join(tmpdir, "_q8_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q8_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90", "--use_fast_math"],
        with_cuda=True,
        build_directory=build_dir,
    )


_EXT = _load_cuda()

# Day index (since epoch) of 1996-01-01 — used to split rows by year for default params.
_SPLIT_DAY_1996 = int(pd.Timestamp("1996-01-01").timestamp() // 86400)


def _query_core(
    o_year: torch.Tensor,
    volume: torch.Tensor,
    is_brazil: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Aggregates per distinct year and returns (years, mkt_share). Implemented for
    the 2-group case in CUDA; falls back to torch scatter_add for other cases.
    """
    device = volume.device
    n = o_year.numel()
    if n == 0:
        return (
            torch.empty(0, dtype=torch.int32, device=device),
            torch.empty(0, dtype=torch.float64, device=device),
        )

    years_i32 = o_year.to(torch.int32) if o_year.dtype != torch.int32 else o_year
    vol_f64 = volume.to(torch.float64) if volume.dtype != torch.float64 else volume
    br_bool = is_brazil.to(torch.bool)

    # Generic fallback path
    unique_years, inv = torch.unique(years_i32, return_inverse=True)
    num_groups = unique_years.shape[0]
    brazil_volume = torch.where(br_bool, vol_f64, torch.zeros_like(vol_f64))
    sum_brazil = torch.zeros(num_groups, dtype=torch.float64, device=device)
    sum_total = torch.zeros(num_groups, dtype=torch.float64, device=device)
    sum_brazil.scatter_add_(0, inv, brazil_volume)
    sum_total.scatter_add_(0, inv, vol_f64)
    mkt_share = sum_brazil / sum_total
    order = torch.argsort(unique_years)
    return unique_years[order], mkt_share[order]


def _query_core_fast(
    days_i32: torch.Tensor,
    volume: torch.Tensor,
    is_brazil: torch.Tensor,
    split_day: int,
    year_lo: int,
    year_hi: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Fast 2-year CUDA path. Avoids torch.unique / argsort / extra scatter_add passes.
    Returns ([year_lo, year_hi], [share_lo, share_hi]) on GPU.
    """
    device = volume.device
    out = _EXT.q8_launcher(days_i32, volume, is_brazil.to(torch.bool), int(split_day))
    # out = [t_lo, t_hi, b_lo, b_hi]
    sum_total = out[0:2]
    sum_brazil = out[2:4]
    mkt_share = sum_brazil / sum_total
    years = torch.tensor([year_lo, year_hi], dtype=torch.int32, device=device)
    return years, mkt_share


def run_query(
    tables: dict[str, cudf.DataFrame],
    region_name: str = "AMERICA",
    part_type: str = "ECONOMY ANODIZED STEEL",
    nation_name: str = "BRAZIL",
    orderdate_lo: str = "1995-01-01",
    orderdate_hi: str = "1996-12-31",
) -> cudf.DataFrame:
    """
    SQL: TPC-H Q8 — market share of nation within region for a part type.
    Description: cuDF performs filters/joins; CUDA kernel fuses per-year aggregation.
    Params: region_name, part_type, nation_name, orderdate_lo, orderdate_hi.
    """
    df_part = tables["part"]
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_customer = tables["customer"]
    df_nation = tables["nation"]
    df_region = tables["region"]

    lo_ts = pd.to_datetime(orderdate_lo)
    hi_ts = pd.to_datetime(orderdate_hi)
    lo_days = int(lo_ts.timestamp() // 86400)
    hi_days = int(hi_ts.timestamp() // 86400)
    year_lo = int(lo_ts.year)
    year_hi = int(hi_ts.year)

    # Filter region -> nation n1 (customer side)
    region_f = df_region[df_region["r_name"] == region_name][["r_regionkey"]]
    n1 = df_nation.merge(region_f, left_on="n_regionkey", right_on="r_regionkey")[
        ["n_nationkey"]
    ].rename(columns={"n_nationkey": "n1_nationkey"})

    # Customers in that region
    cust_r = df_customer.merge(n1, left_on="c_nationkey", right_on="n1_nationkey")[
        ["c_custkey"]
    ]

    # Filter orders by date range (keep o_orderdate as days int32 to skip dt.year later)
    o_days_full = (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")
    mask = (o_days_full >= lo_days) & (o_days_full <= hi_days)
    orders_f = df_orders[mask][["o_orderkey", "o_custkey"]].copy()
    orders_f["o_days"] = o_days_full[mask].reset_index(drop=True)

    # Orders by customers in region
    orders_f = orders_f.merge(cust_r, left_on="o_custkey", right_on="c_custkey")[
        ["o_orderkey", "o_days"]
    ]

    # Filter part by type
    part_f = df_part[df_part["p_type"] == part_type][["p_partkey"]]

    # Lineitem joined with part
    li = df_lineitem.merge(part_f, left_on="l_partkey", right_on="p_partkey")[
        ["l_orderkey", "l_suppkey", "l_extendedprice", "l_discount"]
    ]

    # Join lineitem with filtered orders
    li = li.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")[
        ["l_suppkey", "l_extendedprice", "l_discount", "o_days"]
    ]

    # Supplier -> nation n2: only need supplier keys whose nation == nation_name
    nat_target = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    sup_target = df_supplier.merge(
        nat_target, left_on="s_nationkey", right_on="n_nationkey"
    )[["s_suppkey"]]
    sup_target = sup_target.rename(columns={"s_suppkey": "_brazil_suppkey"})

    # Left-join: presence of _brazil_suppkey signals is_brazil
    li = li.merge(sup_target, left_on="l_suppkey", right_on="_brazil_suppkey", how="left")
    is_brazil_series = li["_brazil_suppkey"].notnull()

    # Tensors
    days_t = torch.as_tensor(li["o_days"].to_cupy(), dtype=torch.int32)
    price_t = torch.as_tensor(li["l_extendedprice"].to_cupy(), dtype=torch.float64)
    disc_t = torch.as_tensor(li["l_discount"].to_cupy(), dtype=torch.float64)
    volume_t = price_t * (1.0 - disc_t)
    is_brazil_t = torch.as_tensor(is_brazil_series.astype("bool").to_cupy())

    # Fast path when the date range spans exactly two consecutive years (default Q8 params).
    if year_hi == year_lo + 1:
        split_day = int(pd.Timestamp(f"{year_hi}-01-01").timestamp() // 86400)
        years_t, mkt_share_t = _query_core_fast(
            days_t, volume_t, is_brazil_t, split_day, year_lo, year_hi
        )
    else:
        # Generic path: compute year on GPU then call _query_core
        # year via approximate from days: use cudf dt.year on a reconstructed datetime — fallback
        years_series = (li["o_days"].astype("int64") * 86400).astype("datetime64[s]").dt.year.astype("int32")
        o_year_t = torch.as_tensor(years_series.to_cupy(), dtype=torch.int32)
        years_t, mkt_share_t = _query_core(o_year_t, volume_t, is_brazil_t)

    return cudf.DataFrame({
        "o_year": years_t,
        "mkt_share": mkt_share_t,
    })
