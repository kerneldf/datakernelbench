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

// Fused kernel for TPC-H Q7:
// - Takes pre-filtered/joined arrays (supp_nation_code, cust_nation_code, shipdate_days, price, discount)
// - Filters by shipdate range
// - Computes volume = price * (1 - discount)
// - Extracts year using civil_from_days algorithm
// - Aggregates into 8 group buckets (supp*4 + cust*2 + (year-1995))
// Uses shared memory block reduction + single atomicAdd per block per group

__device__ inline int32_t days_to_year(int32_t shipday) {
    // Howard Hinnant civil_from_days
    int64_t z = (int64_t)shipday + 719468LL;
    int64_t era;
    if (z >= 0) {
        era = z / 146097LL;
    } else {
        era = (z - 146096LL) / 146097LL;
    }
    int64_t doe = z - era * 146097LL;
    int64_t yoe = (doe - doe/1460LL + doe/36524LL - doe/146096LL) / 365LL;
    int64_t y = yoe + era * 400LL;
    int64_t doy = doe - (365LL*yoe + yoe/4LL - yoe/100LL);
    int64_t mp = (5LL*doy + 2LL) / 153LL;
    int64_t m = (mp < 10) ? (mp + 3LL) : (mp - 9LL);
    int32_t year = (int32_t)(y + (m <= 2 ? 1 : 0));
    return year;
}

__global__ void q7_kernel(
    const int32_t* __restrict__ supp_code,
    const int32_t* __restrict__ cust_code,
    const int32_t* __restrict__ shipdate_days,
    const double*  __restrict__ price,
    const double*  __restrict__ discount,
    int32_t date_lo,
    int32_t date_hi,
    double* __restrict__ out_rev,   // 8 buckets
    int64_t n_elements
) {
    // Shared memory: 8 groups * BLOCK_SIZE slots would be expensive
    // Instead use 8 shared accumulators and atomic-add within block
    __shared__ double block_rev[8];

    // Initialize shared memory - first 8 threads
    if (threadIdx.x < 8) {
        block_rev[threadIdx.x] = 0.0;
    }
    __syncthreads();

    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n_elements) {
        int32_t sd = shipdate_days[idx];
        if (sd >= date_lo && sd <= date_hi) {
            int32_t sc = supp_code[idx];
            int32_t cc = cust_code[idx];
            // Only valid pairs: (sc=0,cc=1) or (sc=1,cc=0)
            if ((sc == 0 && cc == 1) || (sc == 1 && cc == 0)) {
                int32_t yr = days_to_year(sd);
                int32_t yr_off = yr - 1995;
                if (yr_off >= 0 && yr_off <= 1) {
                    int32_t key = sc * 4 + cc * 2 + yr_off;
                    double vol = price[idx] * (1.0 - discount[idx]);
                    atomicAdd(&block_rev[key], vol);
                }
            }
        }
    }
    __syncthreads();

    // Thread 0 flushes block accumulators to global
    if (threadIdx.x < 8) {
        double val = block_rev[threadIdx.x];
        if (val != 0.0) {
            atomicAdd(&out_rev[threadIdx.x], val);
        }
    }
}

// Launcher returns vector of 8 revenue values
std::vector<double> q7_launcher(
    torch::Tensor supp_code,
    torch::Tensor cust_code,
    torch::Tensor shipdate_days,
    torch::Tensor price,
    torch::Tensor discount,
    int32_t date_lo,
    int32_t date_hi
) {
    TORCH_CHECK(price.scalar_type() == torch::kFloat64, "price must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(supp_code.scalar_type() == torch::kInt32, "supp_code must be int32");
    TORCH_CHECK(cust_code.scalar_type() == torch::kInt32, "cust_code must be int32");
    TORCH_CHECK(shipdate_days.scalar_type() == torch::kInt32, "shipdate_days must be int32");

    // Ensure CUDA and contiguous
    supp_code = supp_code.contiguous().cuda();
    cust_code = cust_code.contiguous().cuda();
    shipdate_days = shipdate_days.contiguous().cuda();
    price = price.contiguous().cuda();
    discount = discount.contiguous().cuda();

    int64_t n = price.numel();
    auto out_rev = torch::zeros({8}, torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCUDA));

    int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);

    q7_kernel<<<blocks, BLOCK_SIZE>>>(
        supp_code.data_ptr<int32_t>(),
        cust_code.data_ptr<int32_t>(),
        shipdate_days.data_ptr<int32_t>(),
        price.data_ptr<double>(),
        discount.data_ptr<double>(),
        date_lo,
        date_hi,
        out_rev.data_ptr<double>(),
        n
    );
    cudaDeviceSynchronize();

    // Copy to CPU and return
    auto out_cpu = out_rev.cpu();
    std::vector<double> result(8);
    for (int i = 0; i < 8; i++) {
        result[i] = out_cpu[i].item<double>();
    }
    return result;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q7_launcher", &q7_launcher, "TPC-H Q7 revenue aggregation (CUDA)");
}
'''


def _load_cuda_ext():
    """Compile and load the CUDA extension once at import time."""
    tmpdir = tempfile.mkdtemp(prefix="q7_cuda_")
    cu_path = os.path.join(tmpdir, "_q7_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q7_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


_EXT = _load_cuda_ext()


def run_query(
    tables: dict[str, cudf.DataFrame],
    nation_a: str = "FRANCE",
    nation_b: str = "GERMANY",
    shipdate_lo: str = "1995-01-01",
    shipdate_hi: str = "1996-12-31",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT supp_nation, cust_nation, l_year, sum(volume) AS revenue
        FROM (
            SELECT n1.n_name AS supp_nation, n2.n_name AS cust_nation,
                   extract(year FROM l_shipdate) AS l_year,
                   l_extendedprice * (1 - l_discount) AS volume
            FROM supplier, lineitem, orders, customer, nation n1, nation n2
            WHERE s_suppkey = l_suppkey AND o_orderkey = l_orderkey
                  AND c_custkey = o_custkey AND s_nationkey = n1.n_nationkey
                  AND c_nationkey = n2.n_nationkey
                  AND ((n1.n_name='FRANCE' AND n2.n_name='GERMANY')
                    OR (n1.n_name='GERMANY' AND n2.n_name='FRANCE'))
                  AND l_shipdate BETWEEN DATE '1995-01-01' AND DATE '1996-12-31'
        ) GROUP BY supp_nation, cust_nation, l_year
          ORDER BY supp_nation, cust_nation, l_year;

    Description:
        TPC-H Q7 - Shipping revenue between two nation pairs by year.

        Pipeline:
          1. cuDF: filter nation table to 2 rows; join supplier->nation and
             customer->nation to get suppkey->nation_code and custkey->nation_code
             mappings (small tables, fast).
          2. cuDF: join lineitem->supplier_nation, orders->customer_nation
             (medium join, leverages cuDF GPU hash join).
          3. GPU CUDA kernel (hot path, memory-bound):
             - Fused filter (shipdate range) + year extraction (civil_from_days)
             + volume = price*(1-discount) + scatter-add into 8 group buckets.
             - Uses shared-memory atomics within each block (8 double accumulators),
               then one atomicAdd per group per block to global output → avoids
               per-thread global atomics on large arrays.
          4. Host: decode 8-bucket result back to named columns, sort, return cuDF.

        Why faster than reference:
          - One fused CUDA pass over ~60M lineitem rows vs multiple eager PyTorch ops.
          - Conditional loads: only read price/discount for rows passing date+pair filters.
          - Block-level shared-memory reduce → far fewer global atomicAdd calls.
          - Year extraction in CUDA device code avoids extra GPU tensor allocations.

    Params:
        tables (dict): TPC-H tables as cudf.DataFrames.
        nation_a (str): First nation name (default 'FRANCE').
        nation_b (str): Second nation name (default 'GERMANY').
        shipdate_lo (str): Inclusive lower bound for l_shipdate (default '1995-01-01').
        shipdate_hi (str): Inclusive upper bound for l_shipdate (default '1996-12-31').

    Returns:
        cudf.DataFrame with columns [supp_nation, cust_nation, l_year, revenue],
        ordered by (supp_nation, cust_nation, l_year).
    """
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_customer = tables["customer"]
    df_nation = tables["nation"]

    # ------------------------------------------------------------------
    # cuDF prep: small-table joins to build nation codes for supp/cust
    # ------------------------------------------------------------------
    # Filter nation to just the two relevant nations
    nations2 = df_nation[df_nation["n_name"].isin([nation_a, nation_b])][
        ["n_nationkey", "n_name"]
    ].copy()
    # Encode: nation_a -> 0, nation_b -> 1
    nations2["nation_code"] = (nations2["n_name"] == nation_b).astype("int32")

    # Supplier -> nation_code (suppkey -> supp_code)
    sup_nation = df_supplier[["s_suppkey", "s_nationkey"]].merge(
        nations2[["n_nationkey", "nation_code"]].rename(
            columns={"n_nationkey": "s_nationkey", "nation_code": "supp_code"}
        ),
        on="s_nationkey",
        how="inner",
    )[["s_suppkey", "supp_code"]]

    # Customer -> nation_code (custkey -> cust_code)
    cust_nation = df_customer[["c_custkey", "c_nationkey"]].merge(
        nations2[["n_nationkey", "nation_code"]].rename(
            columns={"n_nationkey": "c_nationkey", "nation_code": "cust_code"}
        ),
        on="c_nationkey",
        how="inner",
    )[["c_custkey", "cust_code"]]

    # ------------------------------------------------------------------
    # cuDF: join lineitem with supplier nation codes
    # ------------------------------------------------------------------
    li = df_lineitem[
        ["l_orderkey", "l_suppkey", "l_shipdate", "l_extendedprice", "l_discount"]
    ].merge(
        sup_nation,
        left_on="l_suppkey",
        right_on="s_suppkey",
        how="inner",
    )

    # cuDF: join orders with customer nation codes
    oc = df_orders[["o_orderkey", "o_custkey"]].merge(
        cust_nation,
        left_on="o_custkey",
        right_on="c_custkey",
        how="inner",
    )[["o_orderkey", "cust_code"]]

    # cuDF: join lineitem+supp with orders+cust
    joined = li.merge(
        oc,
        left_on="l_orderkey",
        right_on="o_orderkey",
        how="inner",
    )

    # ------------------------------------------------------------------
    # Tensorize for CUDA kernel
    # ------------------------------------------------------------------
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # shipdate as int32 epoch days
    l_shipdate_days = (joined["l_shipdate"].astype("int64") // 86400).astype("int32")

    supp_t = torch.as_tensor(joined["supp_code"].to_cupy(), dtype=torch.int32)
    cust_t = torch.as_tensor(joined["cust_code"].to_cupy(), dtype=torch.int32)
    ship_t = torch.as_tensor(l_shipdate_days.to_cupy(), dtype=torch.int32)
    price_t = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64)
    disc_t = torch.as_tensor(joined["l_discount"].to_cupy(), dtype=torch.float64)

    # ------------------------------------------------------------------
    # Fused CUDA kernel: filter + year-extract + volume + group-agg
    # ------------------------------------------------------------------
    rev_list = _EXT.q7_launcher(
        supp_t, cust_t, ship_t, price_t, disc_t,
        shipdate_lo_days, shipdate_hi_days,
    )
    # rev_list is a list of 8 doubles indexed by key = supp*4 + cust*2 + year_off

    # ------------------------------------------------------------------
    # Decode results: extract valid groups
    # ------------------------------------------------------------------
    rows = []
    for key in range(8):
        rev = rev_list[key]
        if rev == 0.0:
            continue
        s = key >> 2          # supp code (0 or 1)
        c = (key >> 1) & 1    # cust code (0 or 1)
        yr_off = key & 1      # year offset (0 or 1)
        # Valid pairs only
        if not ((s == 0 and c == 1) or (s == 1 and c == 0)):
            continue
        supp_name = nation_b if s == 1 else nation_a
        cust_name = nation_b if c == 1 else nation_a
        year = 1995 + yr_off
        rows.append((supp_name, cust_name, year, rev))

    if rows:
        supp_names, cust_names, years, revs = zip(*rows)
        result = cudf.DataFrame({
            "supp_nation": cudf.Series(list(supp_names)),
            "cust_nation": cudf.Series(list(cust_names)),
            "l_year": cudf.Series(list(years), dtype="int32"),
            "revenue": cudf.Series(list(revs), dtype="float64"),
        })
    else:
        result = cudf.DataFrame({
            "supp_nation": cudf.Series([], dtype="object"),
            "cust_nation": cudf.Series([], dtype="object"),
            "l_year": cudf.Series([], dtype="int32"),
            "revenue": cudf.Series([], dtype="float64"),
        })

    result = result.sort_values(["supp_nation", "cust_nation", "l_year"]).reset_index(drop=True)
    return result
