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

__global__ void q12_kernel(
    const int32_t* __restrict__ shipmode_code,   // 0=MAIL, 1=SHIP
    const int32_t* __restrict__ priority_high,   // 0/1
    const int32_t* __restrict__ commitdate,
    const int32_t* __restrict__ receiptdate,
    const int32_t* __restrict__ shipdate,
    int32_t receipt_lo,
    int32_t receipt_hi,
    unsigned long long* __restrict__ out_counts, // [4]: high0, low0, high1, low1
    int64_t n_elements
) {
    __shared__ unsigned long long s_counts[4];
    if (threadIdx.x < 4) s_counts[threadIdx.x] = 0ULL;
    __syncthreads();

    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)blockDim.x * gridDim.x;

    for (int64_t i = idx; i < n_elements; i += stride) {
        int32_t cd = commitdate[i];
        int32_t rd = receiptdate[i];
        int32_t sd = shipdate[i];
        bool keep = (cd < rd) && (sd < cd) && (rd >= receipt_lo) && (rd < receipt_hi);
        if (keep) {
            int32_t code = shipmode_code[i];
            int32_t hi = priority_high[i];
            // index into [4]: code*2 + (hi?0:1) -> we'll store high at code*2, low at code*2+1
            int slot_high = code * 2;
            int slot_low = code * 2 + 1;
            if (hi) {
                atomicAdd(&s_counts[slot_high], 1ULL);
            } else {
                atomicAdd(&s_counts[slot_low], 1ULL);
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < 4) {
        atomicAdd(&out_counts[threadIdx.x], s_counts[threadIdx.x]);
    }
}

torch::Tensor q12_launcher(
    torch::Tensor shipmode_code,
    torch::Tensor priority_high,
    torch::Tensor commitdate,
    torch::Tensor receiptdate,
    torch::Tensor shipdate,
    int64_t receipt_lo,
    int64_t receipt_hi
) {
    TORCH_CHECK(shipmode_code.scalar_type() == torch::kInt32);
    TORCH_CHECK(priority_high.scalar_type() == torch::kInt32);
    TORCH_CHECK(commitdate.scalar_type() == torch::kInt32);
    TORCH_CHECK(receiptdate.scalar_type() == torch::kInt32);
    TORCH_CHECK(shipdate.scalar_type() == torch::kInt32);

    shipmode_code = shipmode_code.contiguous();
    priority_high = priority_high.contiguous();
    commitdate = commitdate.contiguous();
    receiptdate = receiptdate.contiguous();
    shipdate = shipdate.contiguous();

    int64_t n = shipmode_code.numel();
    auto opts = torch::TensorOptions().dtype(torch::kInt64).device(shipmode_code.device());
    auto out = torch::zeros({4}, opts);

    int device_id = shipmode_code.device().index();
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, device_id);
    int sm_count = prop.multiProcessorCount;
    int blocks = sm_count * 16;
    int max_blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    if (blocks > max_blocks) blocks = max_blocks;
    if (blocks < 1) blocks = 1;

    q12_kernel<<<blocks, BLOCK_SIZE>>>(
        shipmode_code.data_ptr<int32_t>(),
        priority_high.data_ptr<int32_t>(),
        commitdate.data_ptr<int32_t>(),
        receiptdate.data_ptr<int32_t>(),
        shipdate.data_ptr<int32_t>(),
        (int32_t)receipt_lo,
        (int32_t)receipt_hi,
        reinterpret_cast<unsigned long long*>(out.data_ptr<int64_t>()),
        n
    );
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q12_launcher", &q12_launcher, "TPC-H Q12 fused filter+groupby (CUDA)");
}
'''


def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q12_cuda_")
    cu_path = os.path.join(tmpdir, "_q12_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q12_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90", "--use_fast_math"],
        with_cuda=True,
        build_directory=build_dir,
    )


_EXT = _load_cuda()


def run_query(
    tables: dict[str, cudf.DataFrame],
    shipmode1: str = "MAIL",
    shipmode2: str = "SHIP",
    receipt_lo: str = "1994-01-01",
    receipt_hi: str = "1995-01-01",
    priority1: str = "1-URGENT",
    priority2: str = "2-HIGH",
) -> cudf.DataFrame:
    """
    SQL: SELECT l_shipmode, SUM(CASE WHEN o_orderpriority IN ('1-URGENT','2-HIGH') THEN 1 ELSE 0 END) AS high_line_count,
         SUM(CASE WHEN o_orderpriority NOT IN ('1-URGENT','2-HIGH') THEN 1 ELSE 0 END) AS low_line_count
         FROM orders, lineitem WHERE o_orderkey = l_orderkey AND l_shipmode IN ('MAIL','SHIP')
         AND l_commitdate < l_receiptdate AND l_shipdate < l_commitdate
         AND l_receiptdate >= '1994-01-01' AND l_receiptdate < '1995-01-01'
         GROUP BY l_shipmode ORDER BY l_shipmode;

    Description: TPC-H Q12. cuDF handles the lineitem shipmode pre-filter, the
    join with orders, and the string→code projections. A single fused CUDA
    kernel then performs the date-predicate filter and group-by aggregation
    in one pass over the joined columns, using shared-memory atomics per
    block + one global atomic per block, avoiding multiple temporary tensors.

    Params:
      shipmode1, shipmode2: allowed shipping modes (MAIL, SHIP).
      receipt_lo, receipt_hi: receipt date range.
      priority1, priority2: high-priority order priority values.
    """
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    receipt_lo_days = int(pd.to_datetime(receipt_lo).timestamp() // 86400)
    receipt_hi_days = int(pd.to_datetime(receipt_hi).timestamp() // 86400)

    # Pre-filter lineitem on shipmode (small projection of needed columns)
    li = df_lineitem[df_lineitem["l_shipmode"].isin([shipmode1, shipmode2])][
        ["l_orderkey", "l_shipmode", "l_commitdate", "l_receiptdate", "l_shipdate"]
    ]
    o = df_orders[["o_orderkey", "o_orderpriority"]]

    joined = li.merge(o, left_on="l_orderkey", right_on="o_orderkey")

    shipmode_code = (joined["l_shipmode"] == shipmode2).astype("int32")
    priority_high = (
        (joined["o_orderpriority"] == priority1)
        | (joined["o_orderpriority"] == priority2)
    ).astype("int32")

    commit_t = torch.as_tensor(
        ((joined["l_commitdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    receipt_t = torch.as_tensor(
        ((joined["l_receiptdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    ship_t = torch.as_tensor(
        ((joined["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    shipmode_t = torch.as_tensor(shipmode_code.to_cupy(), dtype=torch.int32)
    priority_t = torch.as_tensor(priority_high.to_cupy(), dtype=torch.int32)

    counts = _EXT.q12_launcher(
        shipmode_t, priority_t, commit_t, receipt_t, ship_t,
        receipt_lo_days, receipt_hi_days,
    )
    counts_host = counts.cpu().tolist()
    # layout: [high_MAIL, low_MAIL, high_SHIP, low_SHIP]
    high_mail, low_mail, high_ship, low_ship = counts_host

    # Order alphabetically: MAIL < SHIP
    names = sorted([shipmode1, shipmode2])
    high_map = {shipmode1: high_mail, shipmode2: high_ship}
    low_map = {shipmode1: low_mail, shipmode2: low_ship}

    result = cudf.DataFrame({
        "l_shipmode": names,
        "high_line_count": [high_map[n] for n in names],
        "low_line_count": [low_map[n] for n in names],
    })
    return result
