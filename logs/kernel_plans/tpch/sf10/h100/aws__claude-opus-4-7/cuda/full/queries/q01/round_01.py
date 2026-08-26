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
#define NUM_GROUPS 16  // 4 returnflag codes * 4 linestatus codes max (encoded as rf*4+ls)

// Fused TPC-H Q1: filter by shipdate + groupwise sums.
// Group key = rf_code * 4 + ls_code (both small categorical, max 3 distinct each).
// We accumulate 5 sums (qty, price, disc_price, charge, disc) + count per group.
// Each block keeps shared accumulators, then thread 0 atomically adds to globals.
__global__ void q1_kernel(
    const int32_t* __restrict__ rf_code,
    const int32_t* __restrict__ ls_code,
    const double*  __restrict__ qty,
    const double*  __restrict__ price,
    const double*  __restrict__ disc,
    const double*  __restrict__ tax,
    const int32_t* __restrict__ shipdate_days,
    int32_t shipdate_hi_days,
    double*  __restrict__ g_sum_qty,
    double*  __restrict__ g_sum_price,
    double*  __restrict__ g_sum_disc_price,
    double*  __restrict__ g_sum_charge,
    double*  __restrict__ g_sum_disc,
    long long* __restrict__ g_count,
    int64_t n
) {
    __shared__ double s_sum_qty[NUM_GROUPS];
    __shared__ double s_sum_price[NUM_GROUPS];
    __shared__ double s_sum_disc_price[NUM_GROUPS];
    __shared__ double s_sum_charge[NUM_GROUPS];
    __shared__ double s_sum_disc[NUM_GROUPS];
    __shared__ long long s_count[NUM_GROUPS];

    int tid = threadIdx.x;
    if (tid < NUM_GROUPS) {
        s_sum_qty[tid] = 0.0;
        s_sum_price[tid] = 0.0;
        s_sum_disc_price[tid] = 0.0;
        s_sum_charge[tid] = 0.0;
        s_sum_disc[tid] = 0.0;
        s_count[tid] = 0;
    }
    __syncthreads();

    int64_t stride = (int64_t)blockDim.x * gridDim.x;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;

    for (int64_t i = idx; i < n; i += stride) {
        int32_t sd = shipdate_days[i];
        if (sd <= shipdate_hi_days) {
            int32_t rf = rf_code[i];
            int32_t ls = ls_code[i];
            int g = rf * 4 + ls;
            double q = qty[i];
            double p = price[i];
            double d = disc[i];
            double t = tax[i];
            double dp = p * (1.0 - d);
            double ch = dp * (1.0 + t);
            atomicAdd(&s_sum_qty[g], q);
            atomicAdd(&s_sum_price[g], p);
            atomicAdd(&s_sum_disc_price[g], dp);
            atomicAdd(&s_sum_charge[g], ch);
            atomicAdd(&s_sum_disc[g], d);
            atomicAdd((unsigned long long*)&s_count[g], (unsigned long long)1ULL);
        }
    }
    __syncthreads();

    if (tid < NUM_GROUPS) {
        if (s_count[tid] != 0) {
            atomicAdd(&g_sum_qty[tid], s_sum_qty[tid]);
            atomicAdd(&g_sum_price[tid], s_sum_price[tid]);
            atomicAdd(&g_sum_disc_price[tid], s_sum_disc_price[tid]);
            atomicAdd(&g_sum_charge[tid], s_sum_charge[tid]);
            atomicAdd(&g_sum_disc[tid], s_sum_disc[tid]);
            atomicAdd((unsigned long long*)&g_count[tid], (unsigned long long)s_count[tid]);
        }
    }
}

std::vector<torch::Tensor> q1_launcher(
    torch::Tensor rf_code,
    torch::Tensor ls_code,
    torch::Tensor qty,
    torch::Tensor price,
    torch::Tensor disc,
    torch::Tensor tax,
    torch::Tensor shipdate_days,
    int64_t shipdate_hi_days
) {
    TORCH_CHECK(qty.scalar_type() == torch::kFloat64, "qty must be float64");
    TORCH_CHECK(price.scalar_type() == torch::kFloat64, "price must be float64");
    TORCH_CHECK(disc.scalar_type() == torch::kFloat64, "disc must be float64");
    TORCH_CHECK(tax.scalar_type() == torch::kFloat64, "tax must be float64");
    TORCH_CHECK(rf_code.scalar_type() == torch::kInt32, "rf must be int32");
    TORCH_CHECK(ls_code.scalar_type() == torch::kInt32, "ls must be int32");
    TORCH_CHECK(shipdate_days.scalar_type() == torch::kInt32, "shipdate must be int32");

    rf_code = rf_code.contiguous();
    ls_code = ls_code.contiguous();
    qty = qty.contiguous();
    price = price.contiguous();
    disc = disc.contiguous();
    tax = tax.contiguous();
    shipdate_days = shipdate_days.contiguous();

    int64_t n = qty.numel();
    auto opts_d = qty.options();
    auto opts_l = torch::TensorOptions().dtype(torch::kInt64).device(qty.device());

    auto sum_qty = torch::zeros({NUM_GROUPS}, opts_d);
    auto sum_price = torch::zeros({NUM_GROUPS}, opts_d);
    auto sum_disc_price = torch::zeros({NUM_GROUPS}, opts_d);
    auto sum_charge = torch::zeros({NUM_GROUPS}, opts_d);
    auto sum_disc = torch::zeros({NUM_GROUPS}, opts_d);
    auto count = torch::zeros({NUM_GROUPS}, opts_l);

    int device_id = qty.device().index();
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, device_id);
    int sms = prop.multiProcessorCount;
    // Aim for ~8 blocks/SM; cap to avoid excess work
    int blocks = sms * 16;
    int max_blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    if (blocks > max_blocks) blocks = max_blocks;
    if (blocks < 1) blocks = 1;

    q1_kernel<<<blocks, BLOCK_SIZE>>>(
        rf_code.data_ptr<int32_t>(),
        ls_code.data_ptr<int32_t>(),
        qty.data_ptr<double>(),
        price.data_ptr<double>(),
        disc.data_ptr<double>(),
        tax.data_ptr<double>(),
        shipdate_days.data_ptr<int32_t>(),
        (int32_t)shipdate_hi_days,
        sum_qty.data_ptr<double>(),
        sum_price.data_ptr<double>(),
        sum_disc_price.data_ptr<double>(),
        sum_charge.data_ptr<double>(),
        sum_disc.data_ptr<double>(),
        (long long*)count.data_ptr<int64_t>(),
        n
    );

    return {sum_qty, sum_price, sum_disc_price, sum_charge, sum_disc, count};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q1_launcher", &q1_launcher, "TPC-H Q1 fused filter+groupby (CUDA)");
}
'''


def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q1_cuda_")
    cu_path = os.path.join(tmpdir, "_q1_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q1_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90", "--use_fast_math"],
        with_cuda=True,
        build_directory=build_dir,
    )


_EXT = _load_cuda()


def run_query(tables: dict[str, cudf.DataFrame], shipdate_hi: str = "1998-09-02") -> cudf.DataFrame:
    """
    SQL: SELECT l_returnflag, l_linestatus, sum(l_quantity), sum(l_extendedprice),
         sum(l_extendedprice*(1-l_discount)), sum(l_extendedprice*(1-l_discount)*(1+l_tax)),
         avg(l_quantity), avg(l_extendedprice), avg(l_discount), count(*)
         FROM lineitem WHERE l_shipdate <= '1998-09-02'
         GROUP BY l_returnflag, l_linestatus ORDER BY l_returnflag, l_linestatus.

    Description:
      - cuDF: encode tiny categorical columns (l_returnflag, l_linestatus, ~3 values each)
        and convert numeric columns to float64 GPU tensors.
      - CUDA hot path: a single fused kernel scans lineitem once, applies the shipdate
        predicate, computes disc_price/charge in registers, and reduces into 16
        shared-memory group accumulators (rf*4+ls). Each block atomically merges into
        global slots — only NUM_GROUPS atomics per block. This collapses the reference's
        ~7 separate scatter_add/unique passes into ONE memory-bound pass over lineitem.
      - Final tiny reduction (16 groups) and string decoding are done on host/cuDF.

    Params:
      shipdate_hi (str): upper-bound ship date (inclusive).
    """
    df_lineitem = tables["lineitem"]

    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # Encode tiny categorical columns
    rf_codes = df_lineitem["l_returnflag"].astype("category")
    ls_codes = df_lineitem["l_linestatus"].astype("category")
    rf_categories = rf_codes.cat.categories.to_pandas().tolist()
    ls_categories = ls_codes.cat.categories.to_pandas().tolist()

    rf_t = torch.as_tensor(rf_codes.cat.codes.astype("int32").to_cupy())
    ls_t = torch.as_tensor(ls_codes.cat.codes.astype("int32").to_cupy())

    qty_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    price_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)
    disc_t = torch.as_tensor(df_lineitem["l_discount"].to_cupy(), dtype=torch.float64)
    tax_t = torch.as_tensor(df_lineitem["l_tax"].to_cupy(), dtype=torch.float64)
    shipdate_t = torch.as_tensor(
        ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )

    out = _EXT.q1_launcher(
        rf_t, ls_t, qty_t, price_t, disc_t, tax_t, shipdate_t, int(shipdate_hi_days)
    )
    sum_qty_g, sum_price_g, sum_disc_price_g, sum_charge_g, sum_disc_g, count_g = out

    # Move 16-element vectors to host for tiny postprocessing
    sum_qty_h = sum_qty_g.cpu().tolist()
    sum_price_h = sum_price_g.cpu().tolist()
    sum_disc_price_h = sum_disc_price_g.cpu().tolist()
    sum_charge_h = sum_charge_g.cpu().tolist()
    sum_disc_h = sum_disc_g.cpu().tolist()
    count_h = count_g.cpu().tolist()

    n_rf = len(rf_categories)
    n_ls = len(ls_categories)

    rf_strs = []
    ls_strs = []
    sum_qty_out = []
    sum_price_out = []
    sum_disc_price_out = []
    sum_charge_out = []
    avg_qty_out = []
    avg_price_out = []
    avg_disc_out = []
    count_out = []

    # Iterate in (rf, ls) order to match ORDER BY l_returnflag, l_linestatus.
    # Categorical codes from cuDF are in sorted lexicographic order of categories.
    for r in range(n_rf):
        for l in range(n_ls):
            g = r * 4 + l
            c = count_h[g]
            if c == 0:
                continue
            cf = float(c)
            rf_strs.append(rf_categories[r])
            ls_strs.append(ls_categories[l])
            sq = sum_qty_h[g]
            sp = sum_price_h[g]
            sdp = sum_disc_price_h[g]
            sch = sum_charge_h[g]
            sd = sum_disc_h[g]
            sum_qty_out.append(sq)
            sum_price_out.append(sp)
            sum_disc_price_out.append(sdp)
            sum_charge_out.append(sch)
            avg_qty_out.append(sq / cf)
            avg_price_out.append(sp / cf)
            avg_disc_out.append(sd / cf)
            count_out.append(c)

    return cudf.DataFrame({
        "l_returnflag": cudf.Series(rf_strs),
        "l_linestatus": cudf.Series(ls_strs),
        "sum_qty": cudf.Series(sum_qty_out, dtype="float64"),
        "sum_base_price": cudf.Series(sum_price_out, dtype="float64"),
        "sum_disc_price": cudf.Series(sum_disc_price_out, dtype="float64"),
        "sum_charge": cudf.Series(sum_charge_out, dtype="float64"),
        "avg_qty": cudf.Series(avg_qty_out, dtype="float64"),
        "avg_price": cudf.Series(avg_price_out, dtype="float64"),
        "avg_disc": cudf.Series(avg_disc_out, dtype="float64"),
        "count_order": cudf.Series(count_out, dtype="int64"),
    })
