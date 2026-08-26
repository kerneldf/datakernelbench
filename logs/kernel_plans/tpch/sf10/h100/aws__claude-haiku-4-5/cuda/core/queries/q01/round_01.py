import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cstring>

#define BLOCK_SIZE 1024

__global__ void q1_kernel(
    const int32_t* __restrict__ rf_ptr,
    const int32_t* __restrict__ ls_ptr,
    const double* __restrict__ qty_ptr,
    const double* __restrict__ price_ptr,
    const double* __restrict__ disc_ptr,
    const double* __restrict__ tax_ptr,
    const int32_t* __restrict__ shipdate_ptr,
    int32_t date_hi,
    int64_t n_elements,
    
    int64_t* __restrict__ group_keys_out,
    int64_t* __restrict__ group_counts_out,
    double* __restrict__ group_sum_qty,
    double* __restrict__ group_sum_price,
    double* __restrict__ group_sum_disc_price,
    double* __restrict__ group_sum_charge,
    double* __restrict__ group_sum_disc,
    
    int32_t* __restrict__ num_groups_out
) {
    __shared__ int32_t block_groups[BLOCK_SIZE * 2];
    __shared__ int64_t block_counts[BLOCK_SIZE];
    __shared__ double block_qty[BLOCK_SIZE];
    __shared__ double block_price[BLOCK_SIZE];
    __shared__ double block_disc_price[BLOCK_SIZE];
    __shared__ double block_charge[BLOCK_SIZE];
    __shared__ double block_disc[BLOCK_SIZE];
    
    int tid = threadIdx.x;
    int64_t idx = blockIdx.x * blockDim.x + tid;
    
    int32_t my_rf = -1, my_ls = -1;
    int64_t my_count = 0;
    double my_qty = 0.0, my_price = 0.0, my_disc_price = 0.0, my_charge = 0.0, my_disc = 0.0;
    
    if (idx < n_elements) {
        int32_t sd = shipdate_ptr[idx];
        if (sd <= date_hi) {
            my_rf = rf_ptr[idx];
            my_ls = ls_ptr[idx];
            double qty = qty_ptr[idx];
            double price = price_ptr[idx];
            double disc = disc_ptr[idx];
            double tax = tax_ptr[idx];
            
            my_qty = qty;
            my_price = price;
            my_disc_price = price * (1.0 - disc);
            my_charge = my_disc_price * (1.0 + tax);
            my_disc = disc;
            my_count = 1;
        }
    }
    
    block_groups[tid * 2] = my_rf;
    block_groups[tid * 2 + 1] = my_ls;
    block_counts[tid] = my_count;
    block_qty[tid] = my_qty;
    block_price[tid] = my_price;
    block_disc_price[tid] = my_disc_price;
    block_charge[tid] = my_charge;
    block_disc[tid] = my_disc;
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            int32_t other_rf = block_groups[(tid + s) * 2];
            int32_t other_ls = block_groups[(tid + s) * 2 + 1];
            
            if (block_counts[tid + s] > 0) {
                if (block_counts[tid] == 0) {
                    block_groups[tid * 2] = other_rf;
                    block_groups[tid * 2 + 1] = other_ls;
                    block_counts[tid] = block_counts[tid + s];
                    block_qty[tid] = block_qty[tid + s];
                    block_price[tid] = block_price[tid + s];
                    block_disc_price[tid] = block_disc_price[tid + s];
                    block_charge[tid] = block_charge[tid + s];
                    block_disc[tid] = block_disc[tid + s];
                } else if (block_groups[tid * 2] == other_rf && block_groups[tid * 2 + 1] == other_ls) {
                    block_counts[tid] += block_counts[tid + s];
                    block_qty[tid] += block_qty[tid + s];
                    block_price[tid] += block_price[tid + s];
                    block_disc_price[tid] += block_disc_price[tid + s];
                    block_charge[tid] += block_charge[tid + s];
                    block_disc[tid] += block_disc[tid + s];
                }
            }
        }
        __syncthreads();
    }
    
    if (tid == 0 && block_counts[0] > 0) {
        int32_t rf_val = block_groups[0];
        int32_t ls_val = block_groups[1];
        int64_t group_key = ((int64_t)rf_val << 32) | (uint32_t)ls_val;
        
        int idx_insert = atomicAdd(num_groups_out, 1);
        
        group_keys_out[idx_insert] = group_key;
        group_counts_out[idx_insert] = block_counts[0];
        group_sum_qty[idx_insert] = block_qty[0];
        group_sum_price[idx_insert] = block_price[0];
        group_sum_disc_price[idx_insert] = block_disc_price[0];
        group_sum_charge[idx_insert] = block_charge[0];
        group_sum_disc[idx_insert] = block_disc[0];
    }
}

void q1_launcher(
    torch::Tensor rf,
    torch::Tensor ls,
    torch::Tensor qty,
    torch::Tensor price,
    torch::Tensor disc,
    torch::Tensor tax,
    torch::Tensor shipdate_days,
    int32_t date_hi,
    
    torch::Tensor rf_out,
    torch::Tensor ls_out,
    torch::Tensor sum_qty,
    torch::Tensor sum_price,
    torch::Tensor sum_disc_price,
    torch::Tensor sum_charge,
    torch::Tensor avg_qty,
    torch::Tensor avg_price,
    torch::Tensor avg_disc,
    torch::Tensor count_order
) {
    TORCH_CHECK(rf.scalar_type() == torch::kInt32);
    TORCH_CHECK(ls.scalar_type() == torch::kInt32);
    TORCH_CHECK(qty.scalar_type() == torch::kFloat64);
    TORCH_CHECK(price.scalar_type() == torch::kFloat64);
    TORCH_CHECK(disc.scalar_type() == torch::kFloat64);
    TORCH_CHECK(tax.scalar_type() == torch::kFloat64);
    TORCH_CHECK(shipdate_days.scalar_type() == torch::kInt32);
    
    if (!rf.is_cuda()) rf = rf.cuda();
    if (!ls.is_cuda()) ls = ls.cuda();
    if (!qty.is_cuda()) qty = qty.cuda();
    if (!price.is_cuda()) price = price.cuda();
    if (!disc.is_cuda()) disc = disc.cuda();
    if (!tax.is_cuda()) tax = tax.cuda();
    if (!shipdate_days.is_cuda()) shipdate_days = shipdate_days.cuda();
    
    rf = rf.contiguous();
    ls = ls.contiguous();
    qty = qty.contiguous();
    price = price.contiguous();
    disc = disc.contiguous();
    tax = tax.contiguous();
    shipdate_days = shipdate_days.contiguous();
    
    int64_t n = rf.numel();
    
    auto device = rf.device();
    int max_groups = min(256, (int)(n / BLOCK_SIZE) + 1);
    
    auto group_keys = torch::zeros({max_groups}, torch::kInt64, device);
    auto group_counts = torch::zeros({max_groups}, torch::kInt64, device);
    auto group_sum_qty_tmp = torch::zeros({max_groups}, torch::kFloat64, device);
    auto group_sum_price_tmp = torch::zeros({max_groups}, torch::kFloat64, device);
    auto group_sum_disc_price_tmp = torch::zeros({max_groups}, torch::kFloat64, device);
    auto group_sum_charge_tmp = torch::zeros({max_groups}, torch::kFloat64, device);
    auto group_sum_disc_tmp = torch::zeros({max_groups}, torch::kFloat64, device);
    auto num_groups_device = torch::zeros({1}, torch::kInt32, device);
    
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    q1_kernel<<<blocks, BLOCK_SIZE>>>(
        rf.data_ptr<int32_t>(),
        ls.data_ptr<int32_t>(),
        qty.data_ptr<double>(),
        price.data_ptr<double>(),
        disc.data_ptr<double>(),
        tax.data_ptr<double>(),
        shipdate_days.data_ptr<int32_t>(),
        date_hi,
        n,
        
        group_keys.data_ptr<int64_t>(),
        group_counts.data_ptr<int64_t>(),
        group_sum_qty_tmp.data_ptr<double>(),
        group_sum_price_tmp.data_ptr<double>(),
        group_sum_disc_price_tmp.data_ptr<double>(),
        group_sum_charge_tmp.data_ptr<double>(),
        group_sum_disc_tmp.data_ptr<double>(),
        
        num_groups_device.data_ptr<int32_t>()
    );
    
    cudaDeviceSynchronize();
    
    int num_groups_h = num_groups_device.item<int32_t>();
    if (num_groups_h == 0) num_groups_h = 0;
    if (num_groups_h > max_groups) num_groups_h = max_groups;
    
    auto group_keys_h = group_keys.slice(0, 0, num_groups_h).cpu();
    auto group_counts_h = group_counts.slice(0, 0, num_groups_h).cpu();
    auto group_sum_qty_h = group_sum_qty_tmp.slice(0, 0, num_groups_h).cpu();
    auto group_sum_price_h = group_sum_price_tmp.slice(0, 0, num_groups_h).cpu();
    auto group_sum_disc_price_h = group_sum_disc_price_tmp.slice(0, 0, num_groups_h).cpu();
    auto group_sum_charge_h = group_sum_charge_tmp.slice(0, 0, num_groups_h).cpu();
    auto group_sum_disc_h = group_sum_disc_tmp.slice(0, 0, num_groups_h).cpu();
    
    std::vector<std::pair<int64_t, int>> indexed_groups;
    for (int i = 0; i < num_groups_h; i++) {
        indexed_groups.push_back({group_keys_h[i].item<int64_t>(), i});
    }
    std::sort(indexed_groups.begin(), indexed_groups.end());
    
    std::vector<int32_t> rf_vec, ls_vec;
    std::vector<int64_t> cnt_vec;
    std::vector<double> qty_vec, price_vec, disc_price_vec, charge_vec, disc_vec;
    
    for (auto& p : indexed_groups) {
        int idx = p.second;
        int64_t key = p.first;
        int32_t rf_val = (int32_t)(key >> 32);
        int32_t ls_val = (int32_t)(key & 0xFFFFFFFF);
        
        rf_vec.push_back(rf_val);
        ls_vec.push_back(ls_val);
        cnt_vec.push_back(group_counts_h[idx].item<int64_t>());
        qty_vec.push_back(group_sum_qty_h[idx].item<double>());
        price_vec.push_back(group_sum_price_h[idx].item<double>());
        disc_price_vec.push_back(group_sum_disc_price_h[idx].item<double>());
        charge_vec.push_back(group_sum_charge_h[idx].item<double>());
        disc_vec.push_back(group_sum_disc_h[idx].item<double>());
    }
    
    rf_out.resize_({(int64_t)rf_vec.size()});
    ls_out.resize_({(int64_t)ls_vec.size()});
    sum_qty.resize_({(int64_t)qty_vec.size()});
    sum_price.resize_({(int64_t)price_vec.size()});
    sum_disc_price.resize_({(int64_t)disc_price_vec.size()});
    sum_charge.resize_({(int64_t)charge_vec.size()});
    count_order.resize_({(int64_t)cnt_vec.size()});
    
    for (size_t i = 0; i < rf_vec.size(); i++) {
        rf_out[i] = rf_vec[i];
        ls_out[i] = ls_vec[i];
        sum_qty[i] = qty_vec[i];
        sum_price[i] = price_vec[i];
        sum_disc_price[i] = disc_price_vec[i];
        sum_charge[i] = charge_vec[i];
        count_order[i] = cnt_vec[i];
        
        double cnt_f = (double)cnt_vec[i];
        avg_qty[i] = qty_vec[i] / cnt_f;
        avg_price[i] = price_vec[i] / cnt_f;
        avg_disc[i] = disc_vec[i] / cnt_f;
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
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
    CUDA-fused Q1 hot path: filter by shipdate, compute aggregates per (return_flag, line_status) group.
    Runs one fused kernel that filters, projects (discount calculations), and block-level reduces.
    Returns 10 output tensors in order: rf, ls, sum_qty, sum_price, sum_disc_price, sum_charge, 
    avg_qty, avg_price, avg_disc, count_order.
    """
    device = l_returnflag_code.device
    
    rf_out = torch.zeros({1}, dtype=torch.int64, device=device)
    ls_out = torch.zeros({1}, dtype=torch.int64, device=device)
    sum_qty = torch.zeros({1}, dtype=torch.float64, device=device)
    sum_price = torch.zeros({1}, dtype=torch.float64, device=device)
    sum_disc_price = torch.zeros({1}, dtype=torch.float64, device=device)
    sum_charge = torch.zeros({1}, dtype=torch.float64, device=device)
    avg_qty = torch.zeros({1}, dtype=torch.float64, device=device)
    avg_price = torch.zeros({1}, dtype=torch.float64, device=device)
    avg_disc = torch.zeros({1}, dtype=torch.float64, device=device)
    count_order = torch.zeros({1}, dtype=torch.int64, device=device)
    
    _EXT.q1_launcher(
        l_returnflag_code.to(torch.int32),
        l_linestatus_code.to(torch.int32),
        l_quantity.to(torch.float64),
        l_extendedprice.to(torch.float64),
        l_discount.to(torch.float64),
        l_tax.to(torch.float64),
        l_shipdate_days.to(torch.int32),
        int(shipdate_hi_days),
        
        rf_out,
        ls_out,
        sum_qty,
        sum_price,
        sum_disc_price,
        sum_charge,
        avg_qty,
        avg_price,
        avg_disc,
        count_order,
    )
    
    return (
        rf_out.to(torch.int64),
        ls_out.to(torch.int64),
        sum_qty,
        sum_price,
        sum_disc_price,
        sum_charge,
        avg_qty,
        avg_price,
        avg_disc,
        count_order,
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

    # Encode string columns l_returnflag, l_linestatus to integer codes (single-char strings).
    rf_series = df_lineitem["l_returnflag"].astype("str")
    ls_series = df_lineitem["l_linestatus"].astype("str")

    # Use categorical codes for encoding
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

    # Decode category codes back to strings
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
