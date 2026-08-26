from __future__ import annotations

import os
import tempfile
from typing import Any

import cupy as cp
import torch
import cudf
import dask_cudf
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

#define BLOCK_SIZE 256

__global__ void q19_mask_kernel(
    const int64_t* __restrict__ partkey_ptr,
    const double* __restrict__ quantity_ptr,
    const int64_t* __restrict__ lookup_keys_ptr,
    const uint8_t* __restrict__ lookup_bits_ptr,
    bool* __restrict__ mask_ptr,
    int64_t* __restrict__ count_ptr,
    int64_t n_rows,
    int64_t n_keys,
    double q1_lo,
    double q1_hi,
    double q2_lo,
    double q2_hi,
    double q3_lo,
    double q3_hi
) {
    __shared__ unsigned int block_count[BLOCK_SIZE];

    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    bool keep = false;

    if (idx < n_rows) {
        int64_t key = partkey_ptr[idx];
        double qty = quantity_ptr[idx];

        int64_t lo = 0;
        int64_t hi = n_keys;
        while (lo < hi) {
            int64_t mid = lo + ((hi - lo) >> 1);
            int64_t mid_key = lookup_keys_ptr[mid];
            if (mid_key < key) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }

        if (lo < n_keys && lookup_keys_ptr[lo] == key) {
            uint8_t bits = lookup_bits_ptr[lo];
            bool b1 = ((bits & 1) != 0) && (qty >= q1_lo) && (qty <= q1_hi);
            bool b2 = ((bits & 2) != 0) && (qty >= q2_lo) && (qty <= q2_hi);
            bool b3 = ((bits & 4) != 0) && (qty >= q3_lo) && (qty <= q3_hi);
            keep = b1 || b2 || b3;
        }

        mask_ptr[idx] = keep;
    }

    block_count[threadIdx.x] = keep ? 1u : 0u;
    __syncthreads();

    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            block_count[threadIdx.x] += block_count[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0 && block_count[0] != 0u) {
        atomicAdd(reinterpret_cast<unsigned long long int*>(count_ptr),
                  static_cast<unsigned long long int>(block_count[0]));
    }
}

__global__ void q19_sum_kernel(
    const double* __restrict__ price_ptr,
    const double* __restrict__ discount_ptr,
    double* __restrict__ out_ptr,
    int64_t n_rows
) {
    __shared__ double block_sum[BLOCK_SIZE];

    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    double v = 0.0;

    if (idx < n_rows) {
        double price = price_ptr[idx];
        double disc = discount_ptr[idx];
        v = price * (1.0 - disc);
    }

    block_sum[threadIdx.x] = v;
    __syncthreads();

    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            block_sum[threadIdx.x] += block_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(out_ptr, block_sum[0]);
    }
}

std::vector<torch::Tensor> q19_mask_launcher(
    torch::Tensor partkey,
    torch::Tensor quantity,
    torch::Tensor lookup_keys,
    torch::Tensor lookup_bits,
    double q1_lo,
    double q1_hi,
    double q2_lo,
    double q2_hi,
    double q3_lo,
    double q3_hi
) {
    TORCH_CHECK(partkey.is_cuda(), "partkey must be CUDA");
    TORCH_CHECK(quantity.is_cuda(), "quantity must be CUDA");
    TORCH_CHECK(lookup_keys.is_cuda(), "lookup_keys must be CUDA");
    TORCH_CHECK(lookup_bits.is_cuda(), "lookup_bits must be CUDA");
    TORCH_CHECK(partkey.scalar_type() == torch::kInt64, "partkey must be int64");
    TORCH_CHECK(quantity.scalar_type() == torch::kFloat64, "quantity must be float64");
    TORCH_CHECK(lookup_keys.scalar_type() == torch::kInt64, "lookup_keys must be int64");
    TORCH_CHECK(lookup_bits.scalar_type() == torch::kUInt8, "lookup_bits must be uint8");
    TORCH_CHECK(partkey.numel() == quantity.numel(), "partkey/quantity length mismatch");

    partkey = partkey.contiguous();
    quantity = quantity.contiguous();
    lookup_keys = lookup_keys.contiguous();
    lookup_bits = lookup_bits.contiguous();

    int64_t n_rows = partkey.numel();
    int64_t n_keys = lookup_keys.numel();

    auto mask = torch::empty({n_rows}, partkey.options().dtype(torch::kBool));
    auto count = torch::zeros({1}, partkey.options().dtype(torch::kInt64));

    if (n_rows == 0 || n_keys == 0) {
        if (n_rows != 0) {
            mask.zero_();
        }
        return {mask, count};
    }

    int blocks = static_cast<int>((n_rows + BLOCK_SIZE - 1) / BLOCK_SIZE);
    auto stream = at::cuda::getCurrentCUDAStream();

    q19_mask_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
        partkey.data_ptr<int64_t>(),
        quantity.data_ptr<double>(),
        lookup_keys.data_ptr<int64_t>(),
        lookup_bits.data_ptr<uint8_t>(),
        mask.data_ptr<bool>(),
        count.data_ptr<int64_t>(),
        n_rows,
        n_keys,
        q1_lo,
        q1_hi,
        q2_lo,
        q2_hi,
        q3_lo,
        q3_hi
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {mask, count};
}

double q19_sum_launcher(torch::Tensor price, torch::Tensor discount) {
    TORCH_CHECK(price.is_cuda(), "price must be CUDA");
    TORCH_CHECK(discount.is_cuda(), "discount must be CUDA");
    TORCH_CHECK(price.scalar_type() == torch::kFloat64, "price must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(price.numel() == discount.numel(), "price/discount length mismatch");

    price = price.contiguous();
    discount = discount.contiguous();

    int64_t n_rows = price.numel();
    if (n_rows == 0) {
        return 0.0;
    }

    auto out = torch::zeros({1}, price.options());
    int blocks = static_cast<int>((n_rows + BLOCK_SIZE - 1) / BLOCK_SIZE);
    auto stream = at::cuda::getCurrentCUDAStream();

    q19_sum_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
        price.data_ptr<double>(),
        discount.data_ptr<double>(),
        out.data_ptr<double>(),
        n_rows
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out.item<double>();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q19_mask_launcher", &q19_mask_launcher, "TPC-H Q19 part/quantity mask (CUDA)");
    m.def("q19_sum_launcher", &q19_sum_launcher, "TPC-H Q19 revenue sum (CUDA)");
}
'''


_EXT: Any | None = None


def _load_cuda() -> Any:
    """Compile the CUDA extension lazily on each worker process; no query data is cached."""
    tmpdir = tempfile.mkdtemp(prefix="q19_cuda_")
    cu_path = os.path.join(tmpdir, "_q19_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q19_full_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


def _get_ext() -> Any:
    """Return the compiled CUDA module; module-level state is only the compiled kernel handle."""
    global _EXT
    if _EXT is None:
        _EXT = _load_cuda()
    return _EXT


def _empty_rules_frame() -> cudf.DataFrame:
    """Create empty metadata for the dask-cuDF part-table rule extraction stage."""
    return cudf.DataFrame(
        {
            "p_partkey": cudf.Series(dtype="int64"),
            "branch_bit": cudf.Series(dtype="uint8"),
        }
    )


def _process_partition_rules(
    df_part: cudf.DataFrame,
    brand1: str,
    brand2: str,
    brand3: str,
    containers1: tuple[str, ...],
    containers2: tuple[str, ...],
    containers3: tuple[str, ...],
    size1_lo: int,
    size1_hi: int,
    size2_lo: int,
    size2_hi: int,
    size3_lo: int,
    size3_hi: int,
) -> cudf.DataFrame:
    """
    Partition cuDF stage for the small part table.

    Runs inside dask workers on eager cuDF partitions, evaluates the three branch
    predicates with cuDF string operations, and emits a compact p_partkey -> bitmask
    rule table. This table is later sorted and copied once per query call to host
    bytes for safe dask distribution.
    """
    if df_part.shape[0] == 0:
        return _empty_rules_frame()

    m1 = (
        (df_part["p_brand"] == brand1)
        & (df_part["p_container"].isin(list(containers1)))
        & (df_part["p_size"] >= size1_lo)
        & (df_part["p_size"] <= size1_hi)
    )
    m2 = (
        (df_part["p_brand"] == brand2)
        & (df_part["p_container"].isin(list(containers2)))
        & (df_part["p_size"] >= size2_lo)
        & (df_part["p_size"] <= size2_hi)
    )
    m3 = (
        (df_part["p_brand"] == brand3)
        & (df_part["p_container"].isin(list(containers3)))
        & (df_part["p_size"] >= size3_lo)
        & (df_part["p_size"] <= size3_hi)
    )

    branch_bit = (
        (m1.astype("uint8") * 1)
        + (m2.astype("uint8") * 2)
        + (m3.astype("uint8") * 4)
    ).astype("uint8")
    keep = branch_bit != 0

    if int(keep.sum()) == 0:
        return _empty_rules_frame()

    out = cudf.DataFrame()
    out["p_partkey"] = df_part.loc[keep, "p_partkey"].astype("int64").reset_index(drop=True)
    out["branch_bit"] = branch_bit.loc[keep].astype("uint8").reset_index(drop=True)
    return out


def _query_core_main(
    l_partkey: torch.Tensor,
    l_quantity: torch.Tensor,
    lookup_keys: torch.Tensor,
    lookup_bits: torch.Tensor,
    q1_lo: float,
    q1_hi: float,
    q2_lo: float,
    q2_hi: float,
    q3_lo: float,
    q3_hi: float,
) -> tuple[torch.Tensor, int]:
    """
    GPU tensor/CUDA stage.

    A fused CUDA kernel performs lower_bound lookup into the sorted part-key rule
    table, applies branch-specific quantity checks, writes one boolean keep mask,
    and counts kept rows. This replaces several Torch vector temporaries
    (searchsorted indices, clamped indices, matched flags, branch masks).
    """
    if l_partkey.numel() == 0 or lookup_keys.numel() == 0:
        return torch.empty((l_partkey.numel(),), dtype=torch.bool, device=l_partkey.device), 0

    mask_t, count_t = _get_ext().q19_mask_launcher(
        l_partkey,
        l_quantity,
        lookup_keys,
        lookup_bits,
        float(q1_lo),
        float(q1_hi),
        float(q2_lo),
        float(q2_hi),
        float(q3_lo),
        float(q3_hi),
    )
    return mask_t, int(count_t.item())


def _query_core_revenue(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
) -> torch.Tensor:
    """
    GPU tensor/CUDA revenue reduction.

    Runs after the partition cuDF string filter has reduced candidates. CUDA fuses
    projection `l_extendedprice * (1 - l_discount)` with a block reduction and one
    global atomic add per block, avoiding a temporary product vector.
    """
    if l_extendedprice.numel() == 0:
        return torch.tensor(0.0, dtype=torch.float64, device=l_extendedprice.device)
    rev = _get_ext().q19_sum_launcher(l_extendedprice, l_discount)
    return torch.tensor(float(rev), dtype=torch.float64, device=l_extendedprice.device)


def _process_partition_main(
    df_part: cudf.DataFrame,
    lookup_keys_host: bytes,
    lookup_bits_host: bytes,
    q1_lo: float,
    q1_hi: float,
    q2_lo: float,
    q2_hi: float,
    q3_lo: float,
    q3_hi: float,
    shipmodes: tuple[str, ...],
    shipinstruct: str,
) -> float:
    """
    Per-lineitem-partition execution.

    Dask supplies a broad quantity-filtered cuDF partition. This wrapper converts
    only numeric columns to torch/CUDA tensors, runs the fused CUDA part/quantity
    mask, then applies the remaining low-cardinality shipmode/shipinstruct string
    predicates with cuDF only to the much smaller candidate set. The final revenue
    projection/reduction is another CUDA kernel.
    """
    if df_part.shape[0] == 0 or len(lookup_keys_host) == 0 or len(lookup_bits_host) == 0:
        return 0.0

    df_work = df_part.reset_index(drop=True)

    l_partkey = torch.as_tensor(df_work["l_partkey"].to_cupy(), dtype=torch.int64)
    l_quantity = torch.as_tensor(df_work["l_quantity"].to_cupy(), dtype=torch.float64)

    lookup_keys = torch.frombuffer(lookup_keys_host, dtype=torch.int64).to(device=l_partkey.device)
    lookup_bits = torch.frombuffer(lookup_bits_host, dtype=torch.uint8).to(device=l_partkey.device)

    keep_t, keep_count = _query_core_main(
        l_partkey,
        l_quantity,
        lookup_keys,
        lookup_bits,
        q1_lo,
        q1_hi,
        q2_lo,
        q2_hi,
        q3_lo,
        q3_hi,
    )

    if keep_count == 0:
        return 0.0

    candidates = df_work[cudf.Series(keep_t)]
    candidates = candidates[
        (candidates["l_shipmode"].isin(list(shipmodes)))
        & (candidates["l_shipinstruct"] == shipinstruct)
    ]

    if candidates.shape[0] == 0:
        return 0.0

    l_extendedprice = torch.as_tensor(candidates["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_discount = torch.as_tensor(candidates["l_discount"].to_cupy(), dtype=torch.float64)
    return float(_query_core_revenue(l_extendedprice, l_discount).item())


def _build_branch_lookup(df_rules: cudf.DataFrame) -> tuple[bytes, bytes]:
    """
    Materialize the compact rule table to sorted host bytes.

    This is query-call-local input-derived data, intentionally not cached across
    calls. Host bytes are pickle-safe for dask worker transfer.
    """
    if df_rules.shape[0] == 0:
        return b"", b""

    df_rules = df_rules[["p_partkey", "branch_bit"]].sort_values("p_partkey")

    keys_np = cp.asnumpy(df_rules["p_partkey"].astype("int64").to_cupy())
    bits_np = cp.asnumpy(df_rules["branch_bit"].astype("uint8").to_cupy())

    return keys_np.tobytes(), bits_np.tobytes()


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    brand1: str = "Brand#12",
    brand2: str = "Brand#23",
    brand3: str = "Brand#34",
    containers1: tuple[str, ...] = ("SM CASE", "SM BOX", "SM PACK", "SM PKG"),
    containers2: tuple[str, ...] = ("MED BAG", "MED BOX", "MED PKG", "MED PACK"),
    containers3: tuple[str, ...] = ("LG CASE", "LG BOX", "LG PACK", "LG PKG"),
    q1_lo: float = 1.0,
    q1_hi: float = 11.0,
    q2_lo: float = 10.0,
    q2_hi: float = 20.0,
    q3_lo: float = 20.0,
    q3_hi: float = 30.0,
    size1_lo: int = 1,
    size1_hi: int = 5,
    size2_lo: int = 1,
    size2_hi: int = 10,
    size3_lo: int = 1,
    size3_hi: int = 15,
    shipmodes: tuple[str, ...] = ("AIR", "AIR REG"),
    shipinstruct: str = "DELIVER IN PERSON",
) -> float:
    """
    SQL:
        SELECT
            sum(l_extendedprice * (1 - l_discount)) AS revenue
        FROM
            lineitem,
            part
        WHERE (p_partkey = l_partkey
            AND p_brand = 'Brand#12'
            AND p_container IN ('SM CASE', 'SM BOX', 'SM PACK', 'SM PKG')
            AND l_quantity >= 1
            AND l_quantity <= 1 + 10
            AND p_size BETWEEN 1 AND 5
            AND l_shipmode IN ('AIR', 'AIR REG')
            AND l_shipinstruct = 'DELIVER IN PERSON')
            OR (p_partkey = l_partkey
                AND p_brand = 'Brand#23'
                AND p_container IN ('MED BAG', 'MED BOX', 'MED PKG', 'MED PACK')
                AND l_quantity >= 10
                AND l_quantity <= 10 + 10
                AND p_size BETWEEN 1 AND 10
                AND l_shipmode IN ('AIR', 'AIR REG')
                AND l_shipinstruct = 'DELIVER IN PERSON')
            OR (p_partkey = l_partkey
                AND p_brand = 'Brand#34'
                AND p_container IN ('LG CASE', 'LG BOX', 'LG PACK', 'LG PKG')
                AND l_quantity >= 20
                AND l_quantity <= 20 + 10
                AND p_size BETWEEN 1 AND 15
                AND l_shipmode IN ('AIR', 'AIR REG')
                AND l_shipinstruct = 'DELIVER IN PERSON');

    Description:
        Dask-cuDF first extracts the small part-table rule set as
        (p_partkey, branch_bit) and applies only the broad numeric quantity range
        to lineitem. Each lineitem partition then runs a hand-written CUDA kernel
        that fuses sorted part-key lookup with branch quantity predicates and emits
        a single keep mask, greatly reducing Torch temporary allocations and HBM
        traffic versus separate searchsorted/where/mask operations. cuDF string
        predicates are deliberately delayed until after this selective numeric
        CUDA mask, so expensive string comparisons run only on candidate rows.
        A second CUDA kernel fuses the final revenue projection and reduction.

    Params:
        brand1, brand2, brand3: branch brand literals.
        containers1, containers2, containers3: branch p_container IN-list literals.
        q1_lo/q1_hi, q2_lo/q2_hi, q3_lo/q3_hi: branch l_quantity ranges.
        size1_lo/size1_hi, size2_lo/size2_hi, size3_lo/size3_hi: branch p_size ranges.
        shipmodes: l_shipmode IN-list literal.
        shipinstruct: l_shipinstruct equality literal.
    """
    meta_rules = _empty_rules_frame()

    df_part = tables["part"][["p_partkey", "p_brand", "p_container", "p_size"]]
    df_rules = df_part.map_partitions(
        _process_partition_rules,
        brand1,
        brand2,
        brand3,
        containers1,
        containers2,
        containers3,
        size1_lo,
        size1_hi,
        size2_lo,
        size2_hi,
        size3_lo,
        size3_hi,
        meta=meta_rules,
    )

    lookup_keys_host, lookup_bits_host = _build_branch_lookup(df_rules.compute())
    if len(lookup_keys_host) == 0 or len(lookup_bits_host) == 0:
        return 0.0

    min_q = min(q1_lo, q2_lo, q3_lo)
    max_q = max(q1_hi, q2_hi, q3_hi)

    df_lineitem = tables["lineitem"]
    df_lineitem = df_lineitem[
        (df_lineitem["l_quantity"] >= min_q)
        & (df_lineitem["l_quantity"] <= max_q)
    ][
        [
            "l_partkey",
            "l_quantity",
            "l_extendedprice",
            "l_discount",
            "l_shipmode",
            "l_shipinstruct",
        ]
    ]

    partials = df_lineitem.map_partitions(
        _process_partition_main,
        lookup_keys_host,
        lookup_bits_host,
        q1_lo,
        q1_hi,
        q2_lo,
        q2_hi,
        q3_lo,
        q3_hi,
        shipmodes,
        shipinstruct,
        meta=float,
    )

    return float(partials.sum().compute())
