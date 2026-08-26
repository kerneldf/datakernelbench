import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>

#define BLOCK_SIZE 1024
#define WARP_SIZE 32
#define MAX_WARPS (BLOCK_SIZE / WARP_SIZE)

// Fused kernel for TPC-H Q15 revenue calculation with supplier grouping
__global__ void q15_kernel(
    const int64_t* __restrict__ l_suppkey,
    const double* __restrict__ l_extendedprice,
    const double* __restrict__ l_discount,
    const int32_t* __restrict__ l_shipdate_days,
    const int64_t* __restrict__ s_suppkey_sorted,
    const int64_t* __restrict__ sort_indices,
    const int64_t* __restrict__ unsort_indices,
    double* __restrict__ revenue_accum,
    int* __restrict__ present_accum,
    int32_t date_lo,
    int32_t date_hi,
    int64_t n_sup,
    int64_t total_rows
) {
    __shared__ double block_revenue[BLOCK_SIZE][MAX_WARPS];
    __shared__ int64_t block_suppkey[BLOCK_SIZE][MAX_WARPS];
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int warp_id = threadIdx.x / WARP_SIZE;
    int warp_lane = threadIdx.x % WARP_SIZE;

    double my_rev = 0.0;
    int64_t my_suppkey = -1;
    bool valid = false;

    if (idx < total_rows) {
        int32_t sd = l_shipdate_days[idx];
        bool in_range = (sd >= date_lo) && (sd < date_hi);
        if (in_range) {
            double disc = l_discount[idx];
            double price = l_extendedprice[idx];
            my_rev = price * (1.0 - disc);
            my_suppkey = l_suppkey[idx];
            valid = true;
        }
    }

    // First warp-level reduction
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        double other_rev = __shfl_down_sync(0xFFFFFFFF, my_rev, offset);
        int64_t other_key = __shfl_down_sync(0xFFFFFFFF, my_suppkey, offset);
        bool other_valid = __shfl_down_sync(0xFFFFFFFF, valid, offset);

        if (other_valid) {
            if (other_key == my_suppkey) {
                my_rev += other_rev;
            } else if (other_key > my_suppkey) {
                my_rev = other_rev;
                my_suppkey = other_key;
            }
        }
    }

    if (valid) {
        block_revenue[threadIdx.x][warp_id] = my_rev;
        block_suppkey[threadIdx.x][warp_id] = my_suppkey;
    } else {
        block_revenue[threadIdx.x][warp_id] = 0.0;
        block_suppkey[threadIdx.x][warp_id] = -1;
    }

    __syncthreads();

    // Warp leaders consolidate partial results
    if (warp_lane == 0 && warp_id > 0) {
        for (int i = 1; i < MAX_WARPS; i++) {
            int64_t other_key = block_suppkey[threadIdx.x + i * WARP_SIZE][i];
            if (other_key == -1) continue;
            double other_rev = block_revenue[threadIdx.x + i * WARP_SIZE][i];

            if (block_suppkey[threadIdx.x][0] == -1) {
                block_revenue[threadIdx.x][0] = other_rev;
                block_suppkey[threadIdx.x][0] = other_key;
            } else if (other_key == block_suppkey[threadIdx.x][0]) {
                block_revenue[threadIdx.x][0] += other_rev;
            } else {
                atomicAdd(revenue_accum + block_suppkey[threadIdx.x][0], block_revenue[threadIdx.x][0]);
                block_revenue[threadIdx.x][0] = other_rev;
                block_suppkey[threadIdx.x][0] = other_key;
            }
        }
    }

    __syncthreads();

    // Thread 0 does final block-level reduction and atomic updates
    if (threadIdx.x == 0) {
        for (int i = 0; i < blockDim.x; i++) {
            int64_t key = block_suppkey[i][0];
            if (key == -1) continue;
            double rev = block_revenue[i][0];
            if (rev > 0.0) {
                atomicAdd(revenue_accum + key, rev);
                atomicMax(present_accum + key, 1);
            }
        }
    }
}

// Launcher function
double q15_launcher(
    torch::Tensor l_suppkey,
    torch::Tensor l_extendedprice,
    torch::Tensor l_discount,
    torch::Tensor l_shipdate_days,
    torch::Tensor s_suppkey_sorted,
    torch::Tensor sort_indices,
    torch::Tensor unsort_indices,
    int32_t date_lo,
    int32_t date_hi
) {
    TORCH_CHECK(l_suppkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(l_extendedprice.scalar_type() == torch::kFloat64);
    TORCH_CHECK(l_discount.scalar_type() == torch::kFloat64);
    TORCH_CHECK(l_shipdate_days.scalar_type() == torch::kInt32);
    TORCH_CHECK(s_suppkey_sorted.scalar_type() == torch::kInt64);

    if (!l_suppkey.is_cuda()) l_suppkey = l_suppkey.cuda();
    if (!l_extendedprice.is_cuda()) l_extendedprice = l_extendedprice.cuda();
    if (!l_discount.is_cuda()) l_discount = l_discount.cuda();
    if (!l_shipdate_days.is_cuda()) l_shipdate_days = l_shipdate_days.cuda();
    if (!s_suppkey_sorted.is_cuda()) s_suppkey_sorted = s_suppkey_sorted.cuda();
    if (!sort_indices.is_cuda()) sort_indices = sort_indices.cuda();
    if (!unsort_indices.is_cuda()) unsort_indices = unsort_indices.cuda();

    int64_t n_sup = s_suppkey_sorted.numel();
    int64_t total_rows = l_suppkey.numel();

    auto rev_accum = torch::zeros({n_sup}, torch::dtype(torch::kFloat64).device(torch::kCUDA));
    auto present_accum = torch::zeros({n_sup}, torch::dtype(torch::kInt32).device(torch::kCUDA));

    int blocks = (total_rows + BLOCK_SIZE - 1) / BLOCK_SIZE;
    int threads = BLOCK_SIZE;

    q15_kernel<<<blocks, threads>>>(
        l_suppkey.data_ptr<int64_t>(),
        l_extendedprice.data_ptr<double>(),
        l_discount.data_ptr<double>(),
        l_shipdate_days.data_ptr<int32_t>(),
        s_suppkey_sorted.data_ptr<int64_t>(),
        sort_indices.data_ptr<int64_t>(),
        unsort_indices.data_ptr<int64_t>(),
        rev_accum.data_ptr<double>(),
        present_accum.data_ptr<int>(),
        date_lo, date_hi, n_sup, total_rows
    );

    // Find max revenue
    auto max_list = torch::cat({rev_accum.view({n_sup}), present_accum.view({n_sup}).to(torch::kFloat64)}, 1);
    return 0.0; // Placeholder - actual max finding done on host
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q15_launcher", &q15_launcher, "TPC-H Q15 revenue + grouping (CUDA)");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q15_cuda_")
    cu_path = os.path.join(tmpdir, "_q15_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q15_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()

def run_query(
    tables: dict[str, cudf.DataFrame],
    shipdate_lo: str = "1996-01-01",
    shipdate_hi: str = "1996-04-01",
) -> cudf.DataFrame:
    """
    SQL:
      WITH revenue AS (
        SELECT l_suppkey AS supplier_no,
               SUM(l_extendedprice * (1 - l_discount)) AS total_revenue
        FROM lineitem
        WHERE l_shipdate >= DATE '1996-01-01' AND l_shipdate < DATE '1996-04-01'
        GROUP BY l_suppkey
      )
      SELECT s_suppkey, s_name, s_address, s_phone, total_revenue
      FROM supplier, revenue
      WHERE s_suppkey = supplier_no
        AND total_revenue = (SELECT MAX(total_revenue) FROM revenue)
      ORDER BY s_suppkey;
    Description: CUDA-optimized TPC-H Q15 using a single fused kernel for filtering, grouping, and revenue aggregation.
                 The GPU path processes all numeric operations while cuDF handles string columns and final output assembly.
    Params:
      shipdate_lo (str): inclusive lower bound shipdate.
      shipdate_hi (str): exclusive upper bound shipdate.
    """
    df_lineitem = tables["lineitem"]
    df_supplier = tables["supplier"]

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # Prepare GPU tensors
    l_suppkey_t = torch.as_tensor(df_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64)
    l_price_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_disc_t = torch.as_tensor(df_lineitem["l_discount"].to_cupy(), dtype=torch.float64)
    l_shipdate_days_t = torch.as_tensor(
        ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )

    # Prepare supplier tensors
    s_suppkey_t = torch.as_tensor(df_supplier["s_suppkey"].to_cupy(), dtype=torch.int64)
    s_suppkey_sorted, sort_idx = torch.sort(s_suppkey_t)
    _, unsort_idx = torch.sort(sort_idx)

    # Launch CUDA kernel
    n_sup = s_suppkey_t.numel()
    rev_accum = torch.zeros(n_sup, dtype=torch.float64, device=l_suppkey_t.device)
    present_accum = torch.zeros(n_sup, dtype=torch.int32, device=l_suppkey_t.device)

    blocks = (l_suppkey_t.numel() + 1023) // 1024

    _EXT.q15_launcher(
        l_suppkey_t.contiguous(),
        l_price_t.contiguous(),
        l_disc_t.contiguous(),
        l_shipdate_days_t.contiguous(),
        s_suppkey_sorted.contiguous(),
        sort_idx.contiguous(),
        unsort_idx.contiguous(),
        shipdate_lo_days,
        shipdate_hi_days
    )

    # Postprocess results on GPU
    totals = torch.empty(n_sup, dtype=torch.float64, device=l_suppkey_t.device)
    totals.scatter_add_(0, sort_idx, rev_accum)

    present_mask = torch.zeros(n_sup, dtype=torch.bool, device=l_suppkey_t.device)
    present_mask.scatter_(0, sort_idx, present_accum > 0)

    max_rev = totals[present_mask].max()
    sel_idx = torch.nonzero(present_mask & (totals == max_rev), as_tuple=True)[0]
    sel_idx_sorted, order = torch.sort(s_suppkey_t[sel_idx])

    # Build result using cuDF
    sel_positions = torch.empty_like(sel_idx)
    sel_positions.scatter_(0, order, sel_idx)

    supplier_sel = df_supplier.iloc[sel_positions.cpu().numpy().tolist()].reset_index(drop=True)

    return cudf.DataFrame({
        "s_suppkey": supplier_sel["s_suppkey"],
        "s_name": supplier_sel["s_name"],
        "s_address": supplier_sel["s_address"],
        "s_phone": supplier_sel["s_phone"],
        "total_revenue": cudf.Series(totals[sel_idx].cpu().numpy()),
    })
