import os
import tempfile
from typing import Any

import cudf
import cupy as cp
import pandas as pd
import torch
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

#define BLOCK_SIZE 1024

static inline void check_last_cuda_error(const char* where) {
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, where, ": ", cudaGetErrorString(err));
}

__device__ __forceinline__ int64_t atomic_add_i64(int64_t* ptr, int64_t val) {
    return static_cast<int64_t>(
        atomicAdd(reinterpret_cast<unsigned long long*>(ptr),
                  static_cast<unsigned long long>(val))
    );
}

__global__ void filter_lineitem_date_kernel(
    const int64_t* __restrict__ l_partkey,
    const int64_t* __restrict__ l_suppkey,
    const double* __restrict__ l_quantity,
    const int32_t* __restrict__ l_shipdate_days,
    int32_t date_lo,
    int32_t date_hi,
    int64_t n,
    int64_t* __restrict__ out_partkey,
    int64_t* __restrict__ out_suppkey,
    double* __restrict__ out_quantity,
    int64_t* __restrict__ counter
) {
    __shared__ int scan[BLOCK_SIZE];
    __shared__ int64_t block_base;

    int tid = threadIdx.x;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;

    int keep = 0;
    if (idx < n) {
        int32_t d = l_shipdate_days[idx];
        keep = (d >= date_lo && d < date_hi) ? 1 : 0;
    }

    scan[tid] = keep;
    __syncthreads();

    #pragma unroll
    for (int offset = 1; offset < BLOCK_SIZE; offset <<= 1) {
        int v = 0;
        if (tid >= offset) {
            v = scan[tid - offset];
        }
        __syncthreads();
        scan[tid] += v;
        __syncthreads();
    }

    int block_count = scan[BLOCK_SIZE - 1];
    if (tid == 0) {
        block_base = atomic_add_i64(counter, static_cast<int64_t>(block_count));
    }
    __syncthreads();

    if (keep) {
        int64_t pos = block_base + static_cast<int64_t>(scan[tid] - 1);
        out_partkey[pos] = l_partkey[idx];
        out_suppkey[pos] = l_suppkey[idx];
        out_quantity[pos] = l_quantity[idx];
    }
}

__global__ void mark_qualifying_suppliers_kernel(
    const int64_t* __restrict__ ps_suppkey,
    const int64_t* __restrict__ ps_availqty,
    const double* __restrict__ sum_qty,
    int64_t n,
    int64_t mark_size,
    uint8_t* __restrict__ mark
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }

    double qty_sum = sum_qty[idx];
    double avail = static_cast<double>(ps_availqty[idx]);
    int64_t supp = ps_suppkey[idx];

    if (qty_sum > 0.0 && avail > 0.5 * qty_sum && supp >= 0 && supp < mark_size) {
        mark[supp] = static_cast<uint8_t>(1);
    }
}

__global__ void compact_supplier_indices_kernel(
    const int64_t* __restrict__ s_suppkey,
    int64_t n,
    int64_t mark_size,
    const uint8_t* __restrict__ mark,
    int64_t* __restrict__ out_idx,
    int64_t* __restrict__ counter
) {
    __shared__ int scan[BLOCK_SIZE];
    __shared__ int64_t block_base;

    int tid = threadIdx.x;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;

    int keep = 0;
    if (idx < n) {
        int64_t supp = s_suppkey[idx];
        keep = (supp >= 0 && supp < mark_size && mark[supp] != 0) ? 1 : 0;
    }

    scan[tid] = keep;
    __syncthreads();

    #pragma unroll
    for (int offset = 1; offset < BLOCK_SIZE; offset <<= 1) {
        int v = 0;
        if (tid >= offset) {
            v = scan[tid - offset];
        }
        __syncthreads();
        scan[tid] += v;
        __syncthreads();
    }

    int block_count = scan[BLOCK_SIZE - 1];
    if (tid == 0) {
        block_base = atomic_add_i64(counter, static_cast<int64_t>(block_count));
    }
    __syncthreads();

    if (keep) {
        int64_t pos = block_base + static_cast<int64_t>(scan[tid] - 1);
        out_idx[pos] = idx;
    }
}

std::vector<torch::Tensor> q20_filter_lineitem_launcher(
    torch::Tensor l_partkey,
    torch::Tensor l_suppkey,
    torch::Tensor l_quantity,
    torch::Tensor l_shipdate_days,
    int32_t date_lo,
    int32_t date_hi
) {
    if (!l_partkey.is_cuda()) l_partkey = l_partkey.to(torch::Device(torch::kCUDA));
    if (!l_suppkey.is_cuda()) l_suppkey = l_suppkey.to(torch::Device(torch::kCUDA));
    if (!l_quantity.is_cuda()) l_quantity = l_quantity.to(torch::Device(torch::kCUDA));
    if (!l_shipdate_days.is_cuda()) l_shipdate_days = l_shipdate_days.to(torch::Device(torch::kCUDA));

    c10::cuda::CUDAGuard device_guard(l_partkey.device());

    l_partkey = l_partkey.contiguous();
    l_suppkey = l_suppkey.contiguous();
    l_quantity = l_quantity.contiguous();
    l_shipdate_days = l_shipdate_days.contiguous();

    TORCH_CHECK(l_partkey.scalar_type() == torch::kInt64, "l_partkey must be int64");
    TORCH_CHECK(l_suppkey.scalar_type() == torch::kInt64, "l_suppkey must be int64");
    TORCH_CHECK(l_quantity.scalar_type() == torch::kFloat64, "l_quantity must be float64");
    TORCH_CHECK(l_shipdate_days.scalar_type() == torch::kInt32, "l_shipdate_days must be int32");
    TORCH_CHECK(l_suppkey.numel() == l_partkey.numel(), "suppkey length mismatch");
    TORCH_CHECK(l_quantity.numel() == l_partkey.numel(), "quantity length mismatch");
    TORCH_CHECK(l_shipdate_days.numel() == l_partkey.numel(), "shipdate length mismatch");

    int64_t n = l_partkey.numel();

    auto long_opts = l_partkey.options().dtype(torch::kInt64);
    auto double_opts = l_quantity.options().dtype(torch::kFloat64);

    torch::Tensor out_partkey = torch::empty({n}, long_opts);
    torch::Tensor out_suppkey = torch::empty({n}, long_opts);
    torch::Tensor out_quantity = torch::empty({n}, double_opts);
    torch::Tensor counter = torch::zeros({1}, long_opts);

    if (n > 0) {
        int blocks = static_cast<int>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
        filter_lineitem_date_kernel<<<blocks, BLOCK_SIZE, 0, at::cuda::getCurrentCUDAStream()>>>(
            l_partkey.data_ptr<int64_t>(),
            l_suppkey.data_ptr<int64_t>(),
            l_quantity.data_ptr<double>(),
            l_shipdate_days.data_ptr<int32_t>(),
            date_lo,
            date_hi,
            n,
            out_partkey.data_ptr<int64_t>(),
            out_suppkey.data_ptr<int64_t>(),
            out_quantity.data_ptr<double>(),
            counter.data_ptr<int64_t>()
        );
        check_last_cuda_error("filter_lineitem_date_kernel failed");
    }

    return {out_partkey, out_suppkey, out_quantity, counter};
}

std::vector<torch::Tensor> q20_select_suppliers_launcher(
    torch::Tensor ps_suppkey,
    torch::Tensor ps_availqty,
    torch::Tensor sum_qty,
    torch::Tensor s_suppkey,
    int64_t max_suppkey
) {
    if (!ps_suppkey.is_cuda()) ps_suppkey = ps_suppkey.to(torch::Device(torch::kCUDA));
    if (!ps_availqty.is_cuda()) ps_availqty = ps_availqty.to(torch::Device(torch::kCUDA));
    if (!sum_qty.is_cuda()) sum_qty = sum_qty.to(torch::Device(torch::kCUDA));
    if (!s_suppkey.is_cuda()) s_suppkey = s_suppkey.to(torch::Device(torch::kCUDA));

    c10::cuda::CUDAGuard device_guard(s_suppkey.device());

    ps_suppkey = ps_suppkey.contiguous();
    ps_availqty = ps_availqty.contiguous();
    sum_qty = sum_qty.contiguous();
    s_suppkey = s_suppkey.contiguous();

    TORCH_CHECK(ps_suppkey.scalar_type() == torch::kInt64, "ps_suppkey must be int64");
    TORCH_CHECK(ps_availqty.scalar_type() == torch::kInt64, "ps_availqty must be int64");
    TORCH_CHECK(sum_qty.scalar_type() == torch::kFloat64, "sum_qty must be float64");
    TORCH_CHECK(s_suppkey.scalar_type() == torch::kInt64, "s_suppkey must be int64");
    TORCH_CHECK(ps_availqty.numel() == ps_suppkey.numel(), "ps_availqty length mismatch");
    TORCH_CHECK(sum_qty.numel() == ps_suppkey.numel(), "sum_qty length mismatch");

    int64_t n_ps = ps_suppkey.numel();
    int64_t n_s = s_suppkey.numel();
    int64_t mark_size = max_suppkey + 1;
    if (mark_size < 1) {
        mark_size = 1;
    }

    auto long_opts = s_suppkey.options().dtype(torch::kInt64);
    auto byte_opts = s_suppkey.options().dtype(torch::kByte);

    torch::Tensor mark = torch::zeros({mark_size}, byte_opts);
    torch::Tensor selected_idx = torch::empty({n_s}, long_opts);
    torch::Tensor counter = torch::zeros({1}, long_opts);

    if (n_ps > 0) {
        int blocks_ps = static_cast<int>((n_ps + BLOCK_SIZE - 1) / BLOCK_SIZE);
        mark_qualifying_suppliers_kernel<<<blocks_ps, BLOCK_SIZE, 0, at::cuda::getCurrentCUDAStream()>>>(
            ps_suppkey.data_ptr<int64_t>(),
            ps_availqty.data_ptr<int64_t>(),
            sum_qty.data_ptr<double>(),
            n_ps,
            mark_size,
            mark.data_ptr<uint8_t>()
        );
        check_last_cuda_error("mark_qualifying_suppliers_kernel failed");
    }

    if (n_s > 0) {
        int blocks_s = static_cast<int>((n_s + BLOCK_SIZE - 1) / BLOCK_SIZE);
        compact_supplier_indices_kernel<<<blocks_s, BLOCK_SIZE, 0, at::cuda::getCurrentCUDAStream()>>>(
            s_suppkey.data_ptr<int64_t>(),
            n_s,
            mark_size,
            mark.data_ptr<uint8_t>(),
            selected_idx.data_ptr<int64_t>(),
            counter.data_ptr<int64_t>()
        );
        check_last_cuda_error("compact_supplier_indices_kernel failed");
    }

    return {selected_idx, counter};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q20_filter_lineitem_launcher", &q20_filter_lineitem_launcher,
          "TPC-H Q20 lineitem date filter/compact (CUDA)");
    m.def("q20_select_suppliers_launcher", &q20_select_suppliers_launcher,
          "TPC-H Q20 qualifying supplier semi-join (CUDA)");
}
'''


def _load_cuda() -> Any:
    """Compile the CUDA extension once at import; all GPU kernels live in _CUDA_SOURCE."""
    tmpdir = tempfile.mkdtemp(prefix="q20_cuda_")
    cu_path = os.path.join(tmpdir, "_q20_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q20_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


_EXT = _load_cuda()


def _torch_to_cudf_series(tensor: torch.Tensor) -> cudf.Series:
    """
    Convert a CUDA torch tensor view to a cuDF Series through DLPack without a host copy.

    Runs on GPU memory only. This keeps CUDA-compacted columns resident on device so cuDF
    can perform its optimized hash groupby/join without materializing Python lists.
    """
    if not tensor.is_cuda:
        tensor = tensor.cuda()
    tensor = tensor.contiguous()
    arr = cp.from_dlpack(tensor)
    return cudf.Series(arr)


def _empty_supplier_result(df_supplier: cudf.DataFrame) -> cudf.DataFrame:
    """Return an empty cuDF result with the exact SELECT column names and order."""
    return df_supplier.head(0)[["s_name", "s_address"]].reset_index(drop=True)


def _filter_lineitem_date_cuda(
    df_lineitem: cudf.DataFrame,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> cudf.DataFrame:
    """
    CUDA hot path: coalesced scan of lineitem date/key/quantity columns and block-compaction.

    The kernel fuses date filtering and projection into one pass over the large lineitem table,
    using one global atomic per block to reserve output space. This avoids building a large
    boolean mask plus three separate filtered cuDF columns before the subsequent cuDF groupby.
    """
    l_partkey = torch.as_tensor(df_lineitem["l_partkey"].to_cupy(), dtype=torch.int64)
    l_suppkey = torch.as_tensor(df_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64)
    l_quantity = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    l_shipdate_days = torch.as_tensor(
        ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy(),
        dtype=torch.int32,
    )

    out_partkey, out_suppkey, out_quantity, counter = _EXT.q20_filter_lineitem_launcher(
        l_partkey,
        l_suppkey,
        l_quantity,
        l_shipdate_days,
        int(shipdate_lo_days),
        int(shipdate_hi_days),
    )
    n_keep = int(counter.cpu().item())

    return cudf.DataFrame(
        {
            "l_partkey": _torch_to_cudf_series(out_partkey[:n_keep]),
            "l_suppkey": _torch_to_cudf_series(out_suppkey[:n_keep]),
            "l_quantity": _torch_to_cudf_series(out_quantity[:n_keep]),
        }
    )


def _query_core(
    joined_ps_suppkey: torch.Tensor,
    joined_ps_availqty: torch.Tensor,
    joined_sum_qty: torch.Tensor,
    supplier_s_suppkey: torch.Tensor,
    max_suppkey: int,
) -> torch.Tensor:
    """
    CUDA hot path for the final IN predicate.

    The first CUDA kernel marks supplier keys whose partsupp row satisfies
    ps_availqty > 0.5 * sum(l_quantity); the second CUDA kernel compacts matching supplier
    row indices. This replaces torch.unique/torch.isin with a direct dense-key semi-join,
    which is faster for TPC-H supplier keys because the key domain is small and dense.
    """
    selected_idx, counter = _EXT.q20_select_suppliers_launcher(
        joined_ps_suppkey,
        joined_ps_availqty,
        joined_sum_qty,
        supplier_s_suppkey,
        int(max_suppkey),
    )
    n_selected = int(counter.cpu().item())
    return selected_idx[:n_selected]


def run_query(
    tables: dict[str, cudf.DataFrame],
    name_prefix: str = "forest",
    nation_name: str = "CANADA",
    shipdate_lo: str = "1994-01-01",
    shipdate_hi: str = "1995-01-01",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT s_name, s_address
        FROM supplier, nation
        WHERE s_suppkey IN (
            SELECT ps_suppkey
            FROM partsupp
            WHERE ps_partkey IN (
                SELECT p_partkey
                FROM part
                WHERE p_name LIKE 'forest%')
              AND ps_availqty > (
                SELECT 0.5 * sum(l_quantity)
                FROM lineitem
                WHERE l_partkey = ps_partkey
                  AND l_suppkey = ps_suppkey
                  AND l_shipdate >= DATE '1994-01-01'
                  AND l_shipdate <  DATE '1995-01-01'))
          AND s_nationkey = n_nationkey
          AND n_name = 'CANADA'
        ORDER BY s_name;

    Description:
        TPC-H Q20. cuDF handles string prefix filtering, small dimension filtering, and the
        hash groupby/join steps it is highly optimized for. Hand-written CUDA handles the
        large memory-bound lineitem date filter/projection in one fused coalesced pass and
        the final supplier-key semi-join with a dense GPU mark table. This avoids the
        reference plan's expensive torch.unique over composite keys and reduces temporary
        boolean/filter columns on the largest scan.

    Params:
        tables: Dictionary of cuDF DataFrames containing supplier, nation, partsupp, part,
            and lineitem.
        name_prefix: Prefix for p_name LIKE '<prefix>%'.
        nation_name: Nation name filter.
        shipdate_lo: Inclusive lower shipdate bound.
        shipdate_hi: Exclusive upper shipdate bound.
    """
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]
    df_partsupp = tables["partsupp"]
    df_part = tables["part"]
    df_lineitem = tables["lineitem"]

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    nation_keys = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supplier_in_nation = df_supplier.merge(
        nation_keys,
        left_on="s_nationkey",
        right_on="n_nationkey",
        how="inner",
    ).reset_index(drop=True)

    if len(supplier_in_nation) == 0:
        return _empty_supplier_result(df_supplier)

    part_keys = df_part[df_part["p_name"].str.startswith(name_prefix)][["p_partkey"]]
    if len(part_keys) == 0:
        return _empty_supplier_result(df_supplier)

    filtered_partsupp = df_partsupp.merge(
        part_keys,
        left_on="ps_partkey",
        right_on="p_partkey",
        how="inner",
    )[["ps_partkey", "ps_suppkey", "ps_availqty"]]

    if len(filtered_partsupp) == 0:
        return _empty_supplier_result(df_supplier)

    filtered_lineitem = _filter_lineitem_date_cuda(
        df_lineitem,
        shipdate_lo_days,
        shipdate_hi_days,
    )

    if len(filtered_lineitem) == 0:
        return _empty_supplier_result(df_supplier)

    lineitem_sums = (
        filtered_lineitem.groupby(["l_partkey", "l_suppkey"], as_index=False)
        .agg({"l_quantity": "sum"})
    )

    joined = filtered_partsupp.merge(
        lineitem_sums,
        left_on=["ps_partkey", "ps_suppkey"],
        right_on=["l_partkey", "l_suppkey"],
        how="inner",
    )

    if len(joined) == 0:
        return _empty_supplier_result(df_supplier)

    joined_ps_suppkey = torch.as_tensor(joined["ps_suppkey"].to_cupy(), dtype=torch.int64)
    joined_ps_availqty = torch.as_tensor(joined["ps_availqty"].to_cupy(), dtype=torch.int64)
    joined_sum_qty = torch.as_tensor(joined["l_quantity"].to_cupy(), dtype=torch.float64)
    supplier_s_suppkey = torch.as_tensor(supplier_in_nation["s_suppkey"].to_cupy(), dtype=torch.int64)

    max_suppkey = int(df_supplier["s_suppkey"].max()) if len(df_supplier) else 0
    selected_idx = _query_core(
        joined_ps_suppkey,
        joined_ps_availqty,
        joined_sum_qty,
        supplier_s_suppkey,
        max_suppkey,
    )

    if selected_idx.numel() == 0:
        return _empty_supplier_result(df_supplier)

    selected_idx_series = _torch_to_cudf_series(selected_idx)
    result = supplier_in_nation.take(selected_idx_series)[["s_name", "s_address"]]
    result = result.sort_values("s_name").reset_index(drop=True)
    return result
