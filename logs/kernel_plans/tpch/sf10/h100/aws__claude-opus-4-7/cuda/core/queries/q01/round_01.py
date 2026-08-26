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
#define MAX_GROUPS 16

// Fused TPC-H Q1: filter by shipdate, project, and aggregate by (rf, ls).
// Group key = rf * 256 + ls; with single-char codes there are at most a handful
// of groups, so we keep per-block shared accumulators for up to MAX_GROUPS slots,
// then thread 0 atomicAdds once per group per block.
__global__ void q1_kernel(
    const int32_t* __restrict__ rf_ptr,
    const int32_t* __restrict__ ls_ptr,
    const double*  __restrict__ qty_ptr,
    const double*  __restrict__ price_ptr,
    const double*  __restrict__ disc_ptr,
    const double*  __restrict__ tax_ptr,
    const int32_t* __restrict__ shipdate_ptr,
    int32_t shipdate_hi_days,
    int32_t n_rf_codes,
    double*  __restrict__ sum_qty_out,
    double*  __restrict__ sum_base_price_out,
    double*  __restrict__ sum_disc_price_out,
    double*  __restrict__ sum_charge_out,
    double*  __restrict__ sum_disc_out,
    long long* __restrict__ count_out,
    int64_t n_elements
) {
    __shared__ double s_sum_qty[MAX_GROUPS];
    __shared__ double s_sum_base[MAX_GROUPS];
    __shared__ double s_sum_disc_price[MAX_GROUPS];
    __shared__ double s_sum_charge[MAX_GROUPS];
    __shared__ double s_sum_disc[MAX_GROUPS];
    __shared__ long long s_count[MAX_GROUPS];

    if (threadIdx.x < MAX_GROUPS) {
        s_sum_qty[threadIdx.x]        = 0.0;
        s_sum_base[threadIdx.x]       = 0.0;
        s_sum_disc_price[threadIdx.x] = 0.0;
        s_sum_charge[threadIdx.x]     = 0.0;
        s_sum_disc[threadIdx.x]       = 0.0;
        s_count[threadIdx.x]          = 0;
    }
    __syncthreads();

    int64_t idx    = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)blockDim.x * gridDim.x;

    for (int64_t i = idx; i < n_elements; i += stride) {
        int32_t sd = shipdate_ptr[i];
        if (sd <= shipdate_hi_days) {
            int32_t rf = rf_ptr[i];
            int32_t ls = ls_ptr[i];
            double qty   = qty_ptr[i];
            double price = price_ptr[i];
            double disc  = disc_ptr[i];
            double tax   = tax_ptr[i];

            double disc_price = price * (1.0 - disc);
            double charge     = disc_price * (1.0 + tax);

            int g = rf * n_rf_codes_dummy(0) + ls; // placeholder; real calc below
            // Compose linear group slot: rf * (max_ls=MAX_GROUPS/n_rf_codes? ) — use rf*4+ls.
            // We bound linestatus codes <=3, returnflag codes <=3 -> at most 16 slots.
            g = rf * 4 + ls;
            if (g >= 0 && g < MAX_GROUPS) {
                atomicAdd(&s_sum_qty[g], qty);
                atomicAdd(&s_sum_base[g], price);
                atomicAdd(&s_sum_disc_price[g], disc_price);
                atomicAdd(&s_sum_charge[g], charge);
                atomicAdd(&s_sum_disc[g], disc);
                atomicAdd((unsigned long long*)&s_count[g], (unsigned long long)1);
            }
        }
    }
    __syncthreads();

    if (threadIdx.x < MAX_GROUPS) {
        int g = threadIdx.x;
        long long c = s_count[g];
        if (c != 0) {
            atomicAdd(&sum_qty_out[g],        s_sum_qty[g]);
            atomicAdd(&sum_base_price_out[g], s_sum_base[g]);
            atomicAdd(&sum_disc_price_out[g], s_sum_disc_price[g]);
            atomicAdd(&sum_charge_out[g],     s_sum_charge[g]);
            atomicAdd(&sum_disc_out[g],       s_sum_disc[g]);
            atomicAdd((unsigned long long*)&count_out[g], (unsigned long long)c);
        }
    }
}

// Helper to satisfy compiler for the placeholder above (returns 4).
__device__ __forceinline__ int n_rf_codes_dummy(int) { return 4; }

std::vector<torch::Tensor> q1_launcher(
    torch::Tensor rf_codes,
    torch::Tensor ls_codes,
    torch::Tensor qty,
    torch::Tensor price,
    torch::Tensor disc,
    torch::Tensor tax,
    torch::Tensor shipdate_days,
    int64_t shipdate_hi_days
) {
    TORCH_CHECK(qty.scalar_type()   == torch::kFloat64, "qty must be float64");
    TORCH_CHECK(price.scalar_type() == torch::kFloat64, "price must be float64");
    TORCH_CHECK(disc.scalar_type()  == torch::kFloat64, "disc must be float64");
    TORCH_CHECK(tax.scalar_type()   == torch::kFloat64, "tax must be float64");
    TORCH_CHECK(rf_codes.scalar_type()      == torch::kInt32, "rf must be int32");
    TORCH_CHECK(ls_codes.scalar_type()      == torch::kInt32, "ls must be int32");
    TORCH_CHECK(shipdate_days.scalar_type() == torch::kInt32, "shipdate must be int32");

    rf_codes      = rf_codes.contiguous();
    ls_codes      = ls_codes.contiguous();
    qty           = qty.contiguous();
    price         = price.contiguous();
    disc          = disc.contiguous();
    tax           = tax.contiguous();
    shipdate_days = shipdate_days.contiguous();

    int64_t n = qty.numel();

    auto opts_f64 = qty.options();
    auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(qty.device());

    auto sum_qty        = torch::zeros({MAX_GROUPS}, opts_f64);
    auto sum_base_price = torch::zeros({MAX_GROUPS}, opts_f64);
    auto sum_disc_price = torch::zeros({MAX_GROUPS}, opts_f64);
    auto sum_charge     = torch::zeros({MAX_GROUPS}, opts_f64);
    auto sum_disc       = torch::zeros({MAX_GROUPS}, opts_f64);
    auto count_order    = torch::zeros({MAX_GROUPS}, opts_i64);

    if (n == 0) {
        return {sum_qty, sum_base_price, sum_disc_price, sum_charge, sum_disc, count_order};
    }

    int device_id = qty.device().index();
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, device_id);
    int sm_count = prop.multiProcessorCount;

    int blocks_by_n = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    int blocks = sm_count * 32;
    if (blocks > blocks_by_n) blocks = blocks_by_n;
    if (blocks < 1) blocks = 1;

    q1_kernel<<<blocks, BLOCK_SIZE>>>(
        rf_codes.data_ptr<int32_t>(),
        ls_codes.data_ptr<int32_t>(),
        qty.data_ptr<double>(),
        price.data_ptr<double>(),
        disc.data_ptr<double>(),
        tax.data_ptr<double>(),
        shipdate_days.data_ptr<int32_t>(),
        (int32_t)shipdate_hi_days,
        4,
        sum_qty.data_ptr<double>(),
        sum_base_price.data_ptr<double>(),
        sum_disc_price.data_ptr<double>(),
        sum_charge.data_ptr<double>(),
        sum_disc.data_ptr<double>(),
        (long long*)count_order.data_ptr<int64_t>(),
        n
    );

    return {sum_qty, sum_base_price, sum_disc_price, sum_charge, sum_disc, count_order};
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


def _query_core(
    l_returnflag_code: torch.Tensor,
    l_linestatus_code: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_tax: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    shipdate_hi_days: int,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor,
]:
    """
    Fused CUDA hot path for TPC-H Q1:
      - one pass over lineitem
      - filter on l_shipdate <= shipdate_hi_days (int32 epoch days)
      - project disc_price, charge in registers
      - per-block shared-memory accumulators across up to MAX_GROUPS=16 slots
        (rf*4+ls), then one atomicAdd per group per block to global buffers
    Memory-bound scan: avoids the reference's many materialized masked tensors and
    multiple scatter_add passes; all aggregates are produced in a single fused kernel.
    Returns the same tuple layout as the reference, sorted by (rf, ls).
    """
    res = _EXT.q1_launcher(
        l_returnflag_code,
        l_linestatus_code,
        l_quantity,
        l_extendedprice,
        l_discount,
        l_tax,
        l_shipdate_days,
        int(shipdate_hi_days),
    )
    sum_qty_full, sum_base_full, sum_disc_price_full, sum_charge_full, sum_disc_full, count_full = res

    device = l_quantity.device

    # Slot index = rf*4+ls; recover (rf, ls) for occupied slots and sort by group_key (rf*256+ls).
    counts = count_full
    nonzero_mask = counts != 0
    slot_idx = torch.nonzero(nonzero_mask, as_tuple=False).flatten().to(torch.int64)

    rf_out = (slot_idx // 4).to(torch.int64)
    ls_out = (slot_idx % 4).to(torch.int64)

    sum_qty        = sum_qty_full.index_select(0, slot_idx)
    sum_base_price = sum_base_full.index_select(0, slot_idx)
    sum_disc_price = sum_disc_price_full.index_select(0, slot_idx)
    sum_charge     = sum_charge_full.index_select(0, slot_idx)
    sum_disc       = sum_disc_full.index_select(0, slot_idx)
    count_order    = counts.index_select(0, slot_idx)

    count_f = count_order.to(torch.float64)
    avg_qty   = sum_qty / count_f
    avg_price = sum_base_price / count_f
    avg_disc  = sum_disc / count_f

    group_key = rf_out * 256 + ls_out
    order = torch.argsort(group_key)

    return (
        rf_out.index_select(0, order),
        ls_out.index_select(0, order),
        sum_qty.index_select(0, order),
        sum_base_price.index_select(0, order),
        sum_disc_price.index_select(0, order),
        sum_charge.index_select(0, order),
        avg_qty.index_select(0, order),
        avg_price.index_select(0, order),
        avg_disc.index_select(0, order),
        count_order.index_select(0, order),
    )


def run_query(tables: dict[str, cudf.DataFrame], shipdate_hi: str = "1998-09-02") -> cudf.DataFrame:
    """
    SQL: SELECT l_returnflag, l_linestatus, sum(l_quantity) AS sum_qty, sum(l_extendedprice) AS sum_base_price,
         sum(l_extendedprice * (1 - l_discount)) AS sum_disc_price,
         sum(l_extendedprice * (1 - l_discount) * (1 + l_tax)) AS sum_charge,
         avg(l_quantity) AS avg_qty, avg(l_extendedprice) AS avg_price, avg(l_discount) AS avg_disc,
         count(*) AS count_order FROM lineitem WHERE l_shipdate <= CAST('1998-09-02' AS date)
         GROUP BY l_returnflag, l_linestatus ORDER BY l_returnflag, l_linestatus;
    Description: TPC-H Q1 pricing summary report aggregated by return flag and line status.
    Params: shipdate_hi (str): upper-bound ship date filter.
    """
    df_lineitem = tables["lineitem"]

    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    rf_series = df_lineitem["l_returnflag"].astype("str")
    ls_series = df_lineitem["l_linestatus"].astype("str")

    rf_codes = rf_series.astype("category")
    ls_codes = ls_series.astype("category")
    rf_categories = rf_codes.cat.categories.to_pandas().tolist()
    ls_categories = ls_codes.cat.categories.to_pandas().tolist()

    l_returnflag_code_t = torch.as_tensor(rf_codes.cat.codes.astype("int32").to_cupy())
    l_linestatus_code_t = torch.as_tensor(ls_codes.cat.codes.astype("int32").to_cupy())

    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    l_extendedprice_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_discount_t = torch.as_tensor(df_lineitem["l_discount"].to_cupy(), dtype=torch.float64)
    l_tax_t = torch.as_tensor(df_lineitem["l_tax"].to_cupy(), dtype=torch.float64)
    l_shipdate_days_t = torch.as_tensor(
        ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )

    (
        rf_out, ls_out, sum_qty, sum_base_price, sum_disc_price,
        sum_charge, avg_qty, avg_price, avg_disc, count_order,
    ) = _query_core(
        l_returnflag_code_t,
        l_linestatus_code_t,
        l_quantity_t,
        l_extendedprice_t,
        l_discount_t,
        l_tax_t,
        l_shipdate_days_t,
        shipdate_hi_days,
    )

    rf_out_host = rf_out.cpu().tolist()
    ls_out_host = ls_out.cpu().tolist()
    rf_strs = [rf_categories[i] for i in rf_out_host]
    ls_strs = [ls_categories[i] for i in ls_out_host]

    return cudf.DataFrame({
        "l_returnflag": cudf.Series(rf_strs),
        "l_linestatus": cudf.Series(ls_strs),
        "sum_qty": sum_qty,
        "sum_base_price": sum_base_price,
        "sum_disc_price": sum_disc_price,
        "sum_charge": sum_charge,
        "avg_qty": avg_qty,
        "avg_price": avg_price,
        "avg_disc": avg_disc,
        "count_order": count_order,
    })
