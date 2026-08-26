import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>

#define BLOCK_SIZE 1024

__device__ int64_t atomicAdd_i64(int64_t* address, int64_t val) {
    unsigned long long* addr_ull = (unsigned long long*)address;
    unsigned long long old = *addr_ull;
    unsigned long long expected;
    do {
        expected = old;
        unsigned long long new_val = expected + (unsigned long long)val;
        old = atomicCAS(addr_ull, expected, new_val);
    } while (old != expected);
    return (int64_t)old;
}

__global__ void q1_fused_kernel(
    const int32_t* __restrict__ rf_ptr,
    const int32_t* __restrict__ ls_ptr,
    const double* __restrict__ qty_ptr,
    const double* __restrict__ price_ptr,
    const double* __restrict__ disc_ptr,
    const double* __restrict__ tax_ptr,
    const int32_t* __restrict__ shipdate_ptr,
    int32_t shipdate_hi,
    int64_t n_elements,
    double* __restrict__ out_sum_qty,
    double* __restrict__ out_sum_price,
    double* __restrict__ out_sum_disc_price,
    double* __restrict__ out_sum_charge,
    double* __restrict__ out_sum_disc,
    int64_t* __restrict__ out_count,
    int32_t* __restrict__ group_key_buffer
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n_elements) {
        int32_t sd = shipdate_ptr[idx];
        if (sd <= shipdate_hi) {
            int32_t rf = rf_ptr[idx];
            int32_t ls = ls_ptr[idx];
            int32_t gkey = rf * 256 + ls;
            
            double qty = qty_ptr[idx];
            double price = price_ptr[idx];
            double disc = disc_ptr[idx];
            double tax = tax_ptr[idx];
            
            double disc_price = price * (1.0 - disc);
            double charge = disc_price * (1.0 + tax);
            
            atomicAdd(&out_sum_qty[gkey], qty);
            atomicAdd(&out_sum_price[gkey], price);
            atomicAdd(&out_sum_disc_price[gkey], disc_price);
            atomicAdd(&out_sum_charge[gkey], charge);
            atomicAdd(&out_sum_disc[gkey], disc);
            atomicAdd_i64(&out_count[gkey], 1LL);
            
            group_key_buffer[gkey] = gkey;
        }
    }
}

struct Q1Result {
    std::vector<int32_t> rf_out;
    std::vector<int32_t> ls_out;
    std::vector<double> sum_qty;
    std::vector<double> sum_price;
    std::vector<double> sum_disc_price;
    std::vector<double> sum_charge;
    std::vector<double> sum_disc;
    std::vector<int64_t> count;
};

Q1Result q1_launcher(
    torch::Tensor l_returnflag_code,
    torch::Tensor l_linestatus_code,
    torch::Tensor l_quantity,
    torch::Tensor l_extendedprice,
    torch::Tensor l_discount,
    torch::Tensor l_tax,
    torch::Tensor l_shipdate_days,
    int32_t shipdate_hi
) {
    TORCH_CHECK(l_returnflag_code.is_cuda());
    TORCH_CHECK(l_quantity.scalar_type() == torch::kFloat64);
    TORCH_CHECK(l_extendedprice.scalar_type() == torch::kFloat64);
    
    l_returnflag_code = l_returnflag_code.contiguous();
    l_linestatus_code = l_linestatus_code.contiguous();
    l_quantity = l_quantity.contiguous();
    l_extendedprice = l_extendedprice.contiguous();
    l_discount = l_discount.contiguous();
    l_tax = l_tax.contiguous();
    l_shipdate_days = l_shipdate_days.contiguous();
    
    int64_t n = l_quantity.numel();
    
    auto opts = torch::device(torch::kCUDA).dtype(torch::kFloat64);
    auto opts_i64 = torch::device(torch::kCUDA).dtype(torch::kInt64);
    auto opts_i32 = torch::device(torch::kCUDA).dtype(torch::kInt32);
    
    auto out_sum_qty = torch::zeros({65536}, opts);
    auto out_sum_price = torch::zeros({65536}, opts);
    auto out_sum_disc_price = torch::zeros({65536}, opts);
    auto out_sum_charge = torch::zeros({65536}, opts);
    auto out_sum_disc = torch::zeros({65536}, opts);
    auto out_count = torch::zeros({65536}, opts_i64);
    auto group_key_buffer = torch::full({65536}, (int32_t)-1, opts_i32);
    
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    q1_fused_kernel<<<blocks, BLOCK_SIZE>>>(
        l_returnflag_code.data_ptr<int32_t>(),
        l_linestatus_code.data_ptr<int32_t>(),
        l_quantity.data_ptr<double>(),
        l_extendedprice.data_ptr<double>(),
        l_discount.data_ptr<double>(),
        l_tax.data_ptr<double>(),
        l_shipdate_days.data_ptr<int32_t>(),
        shipdate_hi,
        n,
        out_sum_qty.data_ptr<double>(),
        out_sum_price.data_ptr<double>(),
        out_sum_disc_price.data_ptr<double>(),
        out_sum_charge.data_ptr<double>(),
        out_sum_disc.data_ptr<double>(),
        out_count.data_ptr<int64_t>(),
        group_key_buffer.data_ptr<int32_t>()
    );
    
    auto group_key_host = group_key_buffer.to(torch::kCPU);
    auto sum_qty_host = out_sum_qty.to(torch::kCPU);
    auto sum_price_host = out_sum_price.to(torch::kCPU);
    auto sum_disc_price_host = out_sum_disc_price.to(torch::kCPU);
    auto sum_charge_host = out_sum_charge.to(torch::kCPU);
    auto sum_disc_host = out_sum_disc.to(torch::kCPU);
    auto count_host = out_count.to(torch::kCPU);
    
    Q1Result result;
    for (int i = 0; i < 65536; i++) {
        int32_t gkey = group_key_host.data_ptr<int32_t>()[i];
        if (gkey != -1) {
            int32_t rf = gkey / 256;
            int32_t ls = gkey % 256;
            result.rf_out.push_back(rf);
            result.ls_out.push_back(ls);
            result.sum_qty.push_back(sum_qty_host.data_ptr<double>()[i]);
            result.sum_price.push_back(sum_price_host.data_ptr<double>()[i]);
            result.sum_disc_price.push_back(sum_disc_price_host.data_ptr<double>()[i]);
            result.sum_charge.push_back(sum_charge_host.data_ptr<double>()[i]);
            result.sum_disc.push_back(sum_disc_host.data_ptr<double>()[i]);
            result.count.push_back(count_host.data_ptr<int64_t>()[i]);
        }
    }
    
    return result;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    py::class_<Q1Result>(m, "Q1Result")
        .def_readwrite("rf_out", &Q1Result::rf_out)
        .def_readwrite("ls_out", &Q1Result::ls_out)
        .def_readwrite("sum_qty", &Q1Result::sum_qty)
        .def_readwrite("sum_price", &Q1Result::sum_price)
        .def_readwrite("sum_disc_price", &Q1Result::sum_disc_price)
        .def_readwrite("sum_charge", &Q1Result::sum_charge)
        .def_readwrite("sum_disc", &Q1Result::sum_disc)
        .def_readwrite("count", &Q1Result::count);
    
    m.def("q1_launcher", &q1_launcher, "TPC-H Q1 aggregation (CUDA)");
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
    shipdate_hi: str = "1998-09-02"
) -> cudf.DataFrame:
    """
    SQL: SELECT l_returnflag, l_linestatus, sum(l_quantity) AS sum_qty, sum(l_extendedprice) AS sum_base_price,
         sum(l_extendedprice * (1 - l_discount)) AS sum_disc_price,
         sum(l_extendedprice * (1 - l_discount) * (1 + l_tax)) AS sum_charge,
         avg(l_quantity) AS avg_qty, avg(l_extendedprice) AS avg_price, avg(l_discount) AS avg_disc,
         count(*) AS count_order FROM lineitem WHERE l_shipdate <= CAST('1998-09-02' AS date)
         GROUP BY l_returnflag, l_linestatus ORDER BY l_returnflag, l_linestatus;
    
    Description: TPC-H Q1 pricing summary report aggregated by return flag and line status.
    Fused CUDA kernel performs filter → project → aggregate in a single GPU pass with global atomics.
    Direct indexing by group key (rf * 256 + ls) avoids expensive group lookup, reduces shared memory
    to zero, and enables massive parallelism across the 60M lineitem rows.
    
    Params: shipdate_hi (str): upper-bound ship date filter (default "1998-09-02").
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

    result = _EXT.q1_launcher(
        l_returnflag_code_t,
        l_linestatus_code_t,
        l_quantity_t,
        l_extendedprice_t,
        l_discount_t,
        l_tax_t,
        l_shipdate_days_t,
        shipdate_hi_days,
    )

    n_rows = len(result.rf_out)
    rf_out_strs = [rf_categories[result.rf_out[i]] for i in range(n_rows)]
    ls_out_strs = [ls_categories[result.ls_out[i]] for i in range(n_rows)]
    
    count_f = [float(c) for c in result.count]
    avg_qty = [result.sum_qty[i] / count_f[i] if count_f[i] > 0 else 0.0 for i in range(n_rows)]
    avg_price = [result.sum_price[i] / count_f[i] if count_f[i] > 0 else 0.0 for i in range(n_rows)]
    avg_disc = [result.sum_disc[i] / count_f[i] if count_f[i] > 0 else 0.0 for i in range(n_rows)]

    pairs = list(zip(result.rf_out, result.ls_out, range(n_rows)))
    pairs.sort(key=lambda x: (x[0], x[1]))
    order_indices = [p[2] for p in pairs]

    return cudf.DataFrame({
        "l_returnflag": cudf.Series([rf_out_strs[i] for i in order_indices]),
        "l_linestatus": cudf.Series([ls_out_strs[i] for i in order_indices]),
        "sum_qty": cudf.Series([result.sum_qty[i] for i in order_indices], dtype="float64"),
        "sum_base_price": cudf.Series([result.sum_price[i] for i in order_indices], dtype="float64"),
        "sum_disc_price": cudf.Series([result.sum_disc_price[i] for i in order_indices], dtype="float64"),
        "sum_charge": cudf.Series([result.sum_charge[i] for i in order_indices], dtype="float64"),
        "avg_qty": cudf.Series([avg_qty[i] for i in order_indices], dtype="float64"),
        "avg_price": cudf.Series([avg_price[i] for i in order_indices], dtype="float64"),
        "avg_disc": cudf.Series([avg_disc[i] for i in order_indices], dtype="float64"),
        "count_order": cudf.Series([result.count[i] for i in order_indices], dtype="int64"),
    })
