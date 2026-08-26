import os
import tempfile
import zlib
from typing import Any

import cupy as cp
import torch
import cudf
import dask_cudf
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>

#define BLOCK_SIZE 256

__global__ void q19_mask_kernel(
    const int64_t* __restrict__ l_partkey,
    const double* __restrict__ l_quantity,
    const int64_t* __restrict__ lookup_keys,
    const uint8_t* __restrict__ lookup_bits,
    bool* __restrict__ out,
    int64_t n_rows,
    int64_t n_keys,
    double q1_lo,
    double q1_hi,
    double q2_lo,
    double q2_hi,
    double q3_lo,
    double q3_hi
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_rows) {
        return;
    }

    bool keep = false;
    if (n_keys > 0) {
        int64_t pk = l_partkey[idx];

        int64_t lo = 0;
        int64_t hi = n_keys;
        while (lo < hi) {
            int64_t mid = lo + ((hi - lo) >> 1);
            int64_t v = lookup_keys[mid];
            if (v < pk) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }

        uint8_t bits = 0;
        if (lo < n_keys && lookup_keys[lo] == pk) {
            bits = lookup_bits[lo];
        }

        if (bits != 0) {
            double q = l_quantity[idx];
            bool branch1 = ((bits & static_cast<uint8_t>(1)) != 0) && (q >= q1_lo) && (q <= q1_hi);
            bool branch2 = ((bits & static_cast<uint8_t>(2)) != 0) && (q >= q2_lo) && (q <= q2_hi);
            bool branch3 = ((bits & static_cast<uint8_t>(4)) != 0) && (q >= q3_lo) && (q <= q3_hi);
            keep = branch1 || branch2 || branch3;
        }
    }

    out[idx] = keep;
}

torch::Tensor q19_mask_launcher(
    torch::Tensor l_partkey,
    torch::Tensor l_quantity,
    torch::Tensor lookup_keys,
    torch::Tensor lookup_bits,
    double q1_lo,
    double q1_hi,
    double q2_lo,
    double q2_hi,
    double q3_lo,
    double q3_hi
) {
    TORCH_CHECK(l_partkey.is_cuda(), "l_partkey must be CUDA");
    TORCH_CHECK(l_quantity.is_cuda(), "l_quantity must be CUDA");
    TORCH_CHECK(lookup_keys.is_cuda(), "lookup_keys must be CUDA");
    TORCH_CHECK(lookup_bits.is_cuda(), "lookup_bits must be CUDA");

    TORCH_CHECK(l_partkey.scalar_type() == torch::kInt64, "l_partkey must be int64");
    TORCH_CHECK(l_quantity.scalar_type() == torch::kFloat64, "l_quantity must be float64");
    TORCH_CHECK(lookup_keys.scalar_type() == torch::kInt64, "lookup_keys must be int64");
    TORCH_CHECK(lookup_bits.scalar_type() == torch::kUInt8, "lookup_bits must be uint8");

    TORCH_CHECK(l_partkey.dim() == 1, "l_partkey must be 1D");
    TORCH_CHECK(l_quantity.dim() == 1, "l_quantity must be 1D");
    TORCH_CHECK(lookup_keys.dim() == 1, "lookup_keys must be 1D");
    TORCH_CHECK(lookup_bits.dim() == 1, "lookup_bits must be 1D");
    TORCH_CHECK(l_partkey.numel() == l_quantity.numel(), "lineitem tensor length mismatch");
    TORCH_CHECK(lookup_keys.numel() == lookup_bits.numel(), "lookup tensor length mismatch");

    const at::cuda::OptionalCUDAGuard device_guard(device_of(l_partkey));

    l_partkey = l_partkey.contiguous();
    l_quantity = l_quantity.contiguous();
    lookup_keys = lookup_keys.contiguous();
    lookup_bits = lookup_bits.contiguous();

    int64_t n_rows = l_partkey.numel();
    int64_t n_keys = lookup_keys.numel();

    auto out = torch::empty({n_rows}, l_partkey.options().dtype(torch::kBool));
    if (n_rows == 0) {
        return out;
    }

    int blocks = static_cast<int>((n_rows + BLOCK_SIZE - 1) / BLOCK_SIZE);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    q19_mask_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
        l_partkey.data_ptr<int64_t>(),
        l_quantity.data_ptr<double>(),
        lookup_keys.data_ptr<int64_t>(),
        lookup_bits.data_ptr<uint8_t>(),
        out.data_ptr<bool>(),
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
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q19_mask_launcher", &q19_mask_launcher, "TPC-H Q19 branch lookup mask (CUDA)");
}
'''


_EXT: Any = None


def _load_cuda() -> Any:
    """Compile the CUDA hot-path extension from the embedded .cu source on disk."""
    tmpdir = tempfile.mkdtemp(prefix="q19_cuda_")
    cu_path = os.path.join(tmpdir, "_q19_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q19_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


def _get_ext() -> Any:
    """Lazy-load the compiled CUDA extension; module state stores only compiled code."""
    global _EXT
    if _EXT is None:
        _EXT = _load_cuda()
    return _EXT


def _empty_rules_frame() -> cudf.DataFrame:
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


def _launch_q19_mask(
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
) -> torch.Tensor:
    """
    Runs on GPU tensors via a hand-written CUDA kernel.

    The kernel fuses sorted lookup-key binary search, branch-bit extraction, and
    branch-specific quantity predicates into one coalesced pass over the lineitem
    partition, avoiding the intermediate tensors created by torch.searchsorted,
    torch.where, and separate boolean expressions.
    """
    return _get_ext().q19_mask_launcher(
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
) -> torch.Tensor:
    """
    GPU tensor hot path for Q19.

    Called from each eager cuDF partition after columns have been converted to
    Torch tensors. A CUDA kernel performs the part-key lookup and quantity-branch
    tests in one fused pass and returns the same boolean keep mask as the
    reference Torch implementation.
    """
    return _launch_q19_mask(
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


def _get_lookup_tensors(
    lookup_keys_host: bytes,
    lookup_bits_host: bytes,
    lookup_token: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Materialize the small host lookup bytes as GPU Torch tensors for this call.

    This intentionally does not cache input-derived lookup tensors across
    run_query calls; only the compiled CUDA extension is kept as module state.
    """
    del lookup_token
    lookup_keys = torch.frombuffer(lookup_keys_host, dtype=torch.int64).to(device=device)
    lookup_bits = torch.frombuffer(lookup_bits_host, dtype=torch.uint8).to(device=device)
    return lookup_keys, lookup_bits


def _process_partition_main(
    df_part: cudf.DataFrame,
    lookup_keys_host: bytes,
    lookup_bits_host: bytes,
    lookup_token: int,
    q1_lo: float,
    q1_hi: float,
    q2_lo: float,
    q2_hi: float,
    q3_lo: float,
    q3_hi: float,
    shipmodes: tuple[str, ...],
    shipinstruct: str,
) -> float:
    if df_part.shape[0] == 0 or len(lookup_keys_host) == 0 or len(lookup_bits_host) == 0:
        return 0.0

    df_work = df_part.reset_index(drop=True)

    l_partkey = torch.as_tensor(df_work["l_partkey"].to_cupy(), dtype=torch.int64)
    lookup_keys, lookup_bits = _get_lookup_tensors(
        lookup_keys_host,
        lookup_bits_host,
        lookup_token,
        l_partkey.device,
    )

    keep_t = _query_core_main(
        l_partkey,
        torch.as_tensor(df_work["l_quantity"].to_cupy(), dtype=torch.float64),
        lookup_keys,
        lookup_bits,
        q1_lo,
        q1_hi,
        q2_lo,
        q2_hi,
        q3_lo,
        q3_hi,
    )

    if not bool(torch.any(keep_t).item()):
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
    return float(torch.sum(l_extendedprice * (1.0 - l_discount)).item())


def _build_branch_lookup(df_rules: cudf.DataFrame) -> tuple[bytes, bytes]:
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
        Builds a compact sorted p_partkey -> branch-bit lookup from the filtered part
        table. The large lineitem table is scanned once with only the cheap broad
        quantity predicate in dask-cuDF. Per partition, Torch applies the part-key
        lookup and branch-specific quantity predicates first; only the much smaller
        candidate set then receives string shipmode/shipinstruct filtering before
        computing local revenue sums.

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

    lookup_token = int(
        zlib.crc32(lookup_keys_host) ^ zlib.crc32(lookup_bits_host) ^ len(lookup_keys_host)
    )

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
        lookup_token,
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
