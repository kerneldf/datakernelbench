import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <stdint.h>

// TPC-H Q1: fused filter + project + aggregate by (l_returnflag, l_linestatus)
// Groups encoded as rf_code * 4 + ls_code (small categorical, max ~16 groups)
// Strategy: each block accumulates partial sums in shared memory per group,
// then one atomicAdd per block per group (block-level reduce → global atomics).
// Memory-bound scan: coalesced loads, predicated column reads, double precision.

#define BLOCK_SIZE 1024
// Max distinct (returnflag, linestatus) combinations in TPC-H is small (<=9 practical)
// We support up to 16 groups (4 rf codes x 4 ls codes)
#define MAX_GROUPS 16

__global__ void q1_kernel(
    const double* __restrict__ quantity_ptr,
    const double* __restrict__ price_ptr,
    const double* __restrict__ discount_ptr,
    const double* __restrict__ tax_ptr,
    const int32_t* __restrict__ shipdate_ptr,
    const int32_t* __restrict__ rf_code_ptr,
    const int32_t* __restrict__ ls_code_ptr,
    int32_t date_hi,
    int32_t n_ls_codes,  // number of distinct linestatus codes (stride for group index)
    double* __restrict__ out_sum_qty,       // [MAX_GROUPS]
    double* __restrict__ out_sum_price,     // [MAX_GROUPS]
    double* __restrict__ out_sum_disc_price,// [MAX_GROUPS]
    double* __restrict__ out_sum_charge,    // [MAX_GROUPS]
    double* __restrict__ out_sum_disc,      // [MAX_GROUPS]
    int64_t* __restrict__ out_count,        // [MAX_GROUPS]
    int64_t n_elements
) {
    // Shared memory: 6 accumulators * MAX_GROUPS per block
    __shared__ double s_sum_qty[MAX_GROUPS];
    __shared__ double s_sum_price[MAX_GROUPS];
    __shared__ double s_sum_disc_price[MAX_GROUPS];
    __shared__ double s_sum_charge[MAX_GROUPS];
    __shared__ double s_sum_disc[MAX_GROUPS];
    __shared__ int64_t s_count[MAX_GROUPS];

    // Initialize shared memory
    if (threadIdx.x < MAX_GROUPS) {
        s_sum_qty[threadIdx.x] = 0.0;
        s_sum_price[threadIdx.x] = 0.0;
        s_sum_disc_price[threadIdx.x] = 0.0;
        s_sum_charge[threadIdx.x] = 0.0;
        s_sum_disc[threadIdx.x] = 0.0;
        s_count[threadIdx.x] = 0LL;
    }
    __syncthreads();

    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n_elements) {
        int32_t sd = shipdate_ptr[idx];
        if (sd <= date_hi) {
            double qty   = quantity_ptr[idx];
            double price = price_ptr[idx];
            double disc  = discount_ptr[idx];
            double tax   = tax_ptr[idx];
            int32_t rf   = rf_code_ptr[idx];
            int32_t ls   = ls_code_ptr[idx];

            double disc_price = price * (1.0 - disc);
            double charge     = disc_price * (1.0 + tax);

            int32_t g = rf * n_ls_codes + ls;
            // g is small (< MAX_GROUPS), use atomics on shared memory
            atomicAdd(&s_sum_qty[g],        qty);
            atomicAdd(&s_sum_price[g],      price);
            atomicAdd(&s_sum_disc_price[g], disc_price);
            atomicAdd(&s_sum_charge[g],     charge);
            atomicAdd(&s_sum_disc[g],       disc);
            atomicAdd((unsigned long long*)&s_count[g], 1ULL);
        }
    }
    __syncthreads();

    // One thread per group flushes shared → global atomics
    if (threadIdx.x < MAX_GROUPS) {
        int g = threadIdx.x;
        if (s_count[g] > 0) {
            atomicAdd(&out_sum_qty[g],        s_sum_qty[g]);
            atomicAdd(&out_sum_price[g],      s_sum_price[g]);
            atomicAdd(&out_sum_disc_price[g], s_sum_disc_price[g]);
            atomicAdd(&out_sum_charge[g],     s_sum_charge[g]);
            atomicAdd(&out_sum_disc[g],       s_sum_disc[g]);
            atomicAdd((unsigned long long*)&out_count[g], (unsigned long long)s_count[g]);
        }
    }
}

// Launcher returns a tuple of 6 tensors: [sum_qty, sum_price, sum_disc_price, sum_charge, sum_disc, count]
// each of shape [MAX_GROUPS], indexed by rf_code * n_ls_codes + ls_code
std::vector<torch::Tensor> q1_launcher(
    torch::Tensor quantity,
    torch::Tensor price,
    torch::Tensor discount,
    torch::Tensor tax,
    torch::Tensor shipdate_days,
    torch::Tensor rf_codes,
    torch::Tensor ls_codes,
    int32_t date_hi,
    int32_t n_ls_codes
) {
    TORCH_CHECK(quantity.scalar_type()  == torch::kFloat64, "quantity must be float64");
    TORCH_CHECK(price.scalar_type()     == torch::kFloat64, "price must be float64");
    TORCH_CHECK(discount.scalar_type()  == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(tax.scalar_type()       == torch::kFloat64, "tax must be float64");
    TORCH_CHECK(shipdate_days.scalar_type() == torch::kInt32, "shipdate_days must be int32");
    TORCH_CHECK(rf_codes.scalar_type()  == torch::kInt32, "rf_codes must be int32");
    TORCH_CHECK(ls_codes.scalar_type()  == torch::kInt32, "ls_codes must be int32");

    quantity     = quantity.contiguous();
    price        = price.contiguous();
    discount     = discount.contiguous();
    tax          = tax.contiguous();
    shipdate_days = shipdate_days.contiguous();
    rf_codes     = rf_codes.contiguous();
    ls_codes     = ls_codes.contiguous();

    int64_t n = quantity.numel();

    auto opts_f64 = torch::TensorOptions().dtype(torch::kFloat64).device(quantity.device());
    auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(quantity.device());

    auto out_sum_qty        = torch::zeros({MAX_GROUPS}, opts_f64);
    auto out_sum_price      = torch::zeros({MAX_GROUPS}, opts_f64);
    auto out_sum_disc_price = torch::zeros({MAX_GROUPS}, opts_f64);
    auto out_sum_charge     = torch::zeros({MAX_GROUPS}, opts_f64);
    auto out_sum_disc       = torch::zeros({MAX_GROUPS}, opts_f64);
    auto out_count          = torch::zeros({MAX_GROUPS}, opts_i64);

    int64_t blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;

    q1_kernel<<<(int)blocks, BLOCK_SIZE>>>(
        quantity.data_ptr<double>(),
        price.data_ptr<double>(),
        discount.data_ptr<double>(),
        tax.data_ptr<double>(),
        shipdate_days.data_ptr<int32_t>(),
        rf_codes.data_ptr<int32_t>(),
        ls_codes.data_ptr<int32_t>(),
        date_hi,
        n_ls_codes,
        out_sum_qty.data_ptr<double>(),
        out_sum_price.data_ptr<double>(),
        out_sum_disc_price.data_ptr<double>(),
        out_sum_charge.data_ptr<double>(),
        out_sum_disc.data_ptr<double>(),
        out_count.data_ptr<int64_t>(),
        n
    );
    cudaDeviceSynchronize();

    return {out_sum_qty, out_sum_price, out_sum_disc_price, out_sum_charge, out_sum_disc, out_count};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q1_launcher", &q1_launcher, "TPC-H Q1 fused filter+agg (CUDA)");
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
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()


def run_query(
    tables: dict[str, cudf.DataFrame],
    shipdate_hi: str = "1998-09-02",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT l_returnflag, l_linestatus,
               sum(l_quantity) AS sum_qty,
               sum(l_extendedprice) AS sum_base_price,
               sum(l_extendedprice * (1 - l_discount)) AS sum_disc_price,
               sum(l_extendedprice * (1 - l_discount) * (1 + l_tax)) AS sum_charge,
               avg(l_quantity) AS avg_qty,
               avg(l_extendedprice) AS avg_price,
               avg(l_discount) AS avg_disc,
               count(*) AS count_order
        FROM lineitem
        WHERE l_shipdate <= CAST('1998-09-02' AS date)
        GROUP BY l_returnflag, l_linestatus
        ORDER BY l_returnflag, l_linestatus;

    Description:
        TPC-H Q1 pricing summary report aggregated by return flag and line status.
        Hot path: one fused CUDA kernel does a coalesced scan over ~60M lineitem rows,
        applying the date filter in-register, computing disc_price and charge, and
        accumulating partial sums into shared-memory group accumulators (MAX_GROUPS=16).
        One atomicAdd per block per group flushes to global output buffers.
        This is memory-bound on H100 HBM3; fusion avoids multiple passes and temporary
        allocations that the reference eager-PyTorch plan requires.
        cuDF is used only for categorical encoding of the two string columns and for
        constructing the output DataFrame.

    Params:
        tables     : dict with key "lineitem" -> cudf.DataFrame
        shipdate_hi: upper-bound ship date filter (inclusive), default "1998-09-02"
    """
    df_lineitem = tables["lineitem"]

    # --- date bound (int32 epoch days) ---
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # --- encode string categoricals on GPU via cuDF ---
    rf_cat = df_lineitem["l_returnflag"].astype("category")
    ls_cat = df_lineitem["l_linestatus"].astype("category")
    rf_categories: list = rf_cat.cat.categories.to_pandas().tolist()
    ls_categories: list = ls_cat.cat.categories.to_pandas().tolist()
    n_rf = len(rf_categories)
    n_ls = len(ls_categories)

    rf_codes_t = torch.as_tensor(rf_cat.cat.codes.astype("int32").to_cupy())
    ls_codes_t = torch.as_tensor(ls_cat.cat.codes.astype("int32").to_cupy())

    # --- numeric columns as float64 tensors (zero-copy from cuDF via CuPy) ---
    qty_t    = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(),       dtype=torch.float64)
    price_t  = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(),  dtype=torch.float64)
    disc_t   = torch.as_tensor(df_lineitem["l_discount"].to_cupy(),       dtype=torch.float64)
    tax_t    = torch.as_tensor(df_lineitem["l_tax"].to_cupy(),            dtype=torch.float64)
    sdate_t  = torch.as_tensor(
        (df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32").to_cupy()
    )

    # --- fused CUDA kernel: one pass, filter+project+group-aggregate ---
    results = _EXT.q1_launcher(
        qty_t, price_t, disc_t, tax_t, sdate_t,
        rf_codes_t, ls_codes_t,
        shipdate_hi_days,
        n_ls,  # stride: group_idx = rf_code * n_ls + ls_code
    )
    # results: list of 6 tensors each [MAX_GROUPS=16]
    out_sum_qty, out_sum_price, out_sum_disc_price, \
        out_sum_charge, out_sum_disc, out_count = results

    # --- decode groups: iterate over all (rf, ls) combos, keep those with count > 0 ---
    # Sort order: rf categories alphabetically, then ls categories (cuDF cat already sorted)
    rows_rf: list = []
    rows_ls: list = []
    rows_sum_qty: list = []
    rows_sum_base_price: list = []
    rows_sum_disc_price: list = []
    rows_sum_charge: list = []
    rows_avg_qty: list = []
    rows_avg_price: list = []
    rows_avg_disc: list = []
    rows_count: list = []

    count_cpu   = out_count.cpu()
    sq_cpu      = out_sum_qty.cpu()
    sp_cpu      = out_sum_price.cpu()
    sdp_cpu     = out_sum_disc_price.cpu()
    sc_cpu      = out_sum_charge.cpu()
    sd_cpu      = out_sum_disc.cpu()

    # Enumerate in sorted order (rf ascending, ls ascending) — categories are already sorted
    for rf_i in range(n_rf):
        for ls_j in range(n_ls):
            g = rf_i * n_ls + ls_j
            cnt = int(count_cpu[g].item())
            if cnt == 0:
                continue
            cnt_f = float(cnt)
            rows_rf.append(rf_categories[rf_i])
            rows_ls.append(ls_categories[ls_j])
            rows_sum_qty.append(float(sq_cpu[g].item()))
            rows_sum_base_price.append(float(sp_cpu[g].item()))
            rows_sum_disc_price.append(float(sdp_cpu[g].item()))
            rows_sum_charge.append(float(sc_cpu[g].item()))
            rows_avg_qty.append(float(sq_cpu[g].item()) / cnt_f)
            rows_avg_price.append(float(sp_cpu[g].item()) / cnt_f)
            rows_avg_disc.append(float(sd_cpu[g].item()) / cnt_f)
            rows_count.append(cnt)

    return cudf.DataFrame({
        "l_returnflag":   cudf.Series(rows_rf),
        "l_linestatus":   cudf.Series(rows_ls),
        "sum_qty":        cudf.Series(rows_sum_qty,        dtype="float64"),
        "sum_base_price": cudf.Series(rows_sum_base_price, dtype="float64"),
        "sum_disc_price": cudf.Series(rows_sum_disc_price, dtype="float64"),
        "sum_charge":     cudf.Series(rows_sum_charge,     dtype="float64"),
        "avg_qty":        cudf.Series(rows_avg_qty,        dtype="float64"),
        "avg_price":      cudf.Series(rows_avg_price,      dtype="float64"),
        "avg_disc":       cudf.Series(rows_avg_disc,       dtype="float64"),
        "count_order":    cudf.Series(rows_count,          dtype="int64"),
    })
