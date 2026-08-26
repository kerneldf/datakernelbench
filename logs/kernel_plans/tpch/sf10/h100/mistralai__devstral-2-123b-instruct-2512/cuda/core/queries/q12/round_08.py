import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cooperative_groups.h>
using namespace cooperative_groups;

#define BLOCK_SIZE 1024

__device__ inline unsigned long long int atomicAddULL(unsigned long long int* address, unsigned long long int val) {
    return atomicAdd((unsigned long long int*)address, val);
}

template <typename Group>
__device__ inline int64_t warpReduceSum(int64_t val, Group g) {
    #pragma unroll
    for (int offset = g.size() / 2; offset > 0; offset /= 2) {
        val += g.shfl_down(val, offset);
    }
    return val;
}

__global__ void q12_kernel(
    const int32_t* __restrict__ shipmode_ptr,
    const int32_t* __restrict__ priority_ptr,
    const int32_t* __restrict__ commitdate_ptr,
    const int32_t* __restrict__ receiptdate_ptr,
    const int32_t* __restrict__ shipdate_ptr,
    int32_t receipt_lo,
    int32_t receipt_hi,
    int64_t* __restrict__ high_count_ptr,
    int64_t* __restrict__ low_count_ptr,
    int64_t n_elements
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elements) return;

    int32_t cm = commitdate_ptr[idx];
    int32_t rc = receiptdate_ptr[idx];
    int32_t sh = shipdate_ptr[idx];
    int32_t pr = priority_ptr[idx];
    int32_t md = shipmode_ptr[idx];

    bool keep = (rc > cm) && (sh < cm) && (rc >= receipt_lo) && (rc < receipt_hi);
    if (!keep) return;

    int64_t hi = pr;
    int64_t lo = 1 - pr;

    auto g = coalesced_threads();
    hi = warpReduceSum(hi, g);
    lo = warpReduceSum(lo, g);

    if (g.thread_rank() == 0) {
        atomicAddULL((unsigned long long int*)&high_count_ptr[md], hi);
        atomicAddULL((unsigned long long int*)&low_count_ptr[md], lo);
    }
}

std::vector<torch::Tensor> q12_launcher(
    torch::Tensor shipmode_code,
    torch::Tensor priority_high,
    torch::Tensor commitdate_days,
    torch::Tensor receiptdate_days,
    torch::Tensor shipdate_days,
    int32_t receipt_lo_days,
    int32_t receipt_hi_days
) {
    TORCH_CHECK(shipmode_code.scalar_type() == torch::kInt32);
    TORCH_CHECK(priority_high.scalar_type() == torch::kInt32);
    TORCH_CHECK(commitdate_days.scalar_type() == torch::kInt32);
    TORCH_CHECK(receiptdate_days.scalar_type() == torch::kInt32);
    TORCH_CHECK(shipdate_days.scalar_type() == torch::kInt32);

    if (!shipmode_code.is_cuda()) shipmode_code = shipmode_code.cuda();
    if (!priority_high.is_cuda()) priority_high = priority_high.cuda();
    if (!commitdate_days.is_cuda()) commitdate_days = commitdate_days.cuda();
    if (!receiptdate_days.is_cuda()) receiptdate_days = receiptdate_days.cuda();
    if (!shipdate_days.is_cuda()) shipdate_days = shipdate_days.cuda();

    shipmode_code = shipmode_code.contiguous();
    priority_high = priority_high.contiguous();
    commitdate_days = commitdate_days.contiguous();
    receiptdate_days = receiptdate_days.contiguous();
    shipdate_days = shipdate_days.contiguous();

    int64_t n = commitdate_days.numel();
    auto high_count = torch::zeros({2}, shipmode_code.options().dtype(torch::kInt64));
    auto low_count = torch::zeros({2}, shipmode_code.options().dtype(torch::kInt64));

    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    q12_kernel<<<blocks, BLOCK_SIZE>>>(
        shipmode_code.data_ptr<int32_t>(),
        priority_high.data_ptr<int32_t>(),
        commitdate_days.data_ptr<int32_t>(),
        receiptdate_days.data_ptr<int32_t>(),
        shipdate_days.data_ptr<int32_t>(),
        receipt_lo_days,
        receipt_hi_days,
        high_count.data_ptr<int64_t>(),
        low_count.data_ptr<int64_t>(),
        n
    );
    return {high_count, low_count};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q12_launcher", &q12_launcher, "TPC-H Q12 line counts per shipmode (CUDA)");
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
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()

def _query_core(
    l_shipmode_code: torch.Tensor,
    o_orderpriority_high: torch.Tensor,
    l_commitdate: torch.Tensor,
    l_receiptdate: torch.Tensor,
    l_shipdate: torch.Tensor,
    receipt_lo_days: int,
    receipt_hi_days: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Process on CPU first to match reference exactly
    mask = (
        (l_commitdate < l_receiptdate) &
        (l_shipdate < l_commitdate) &
        (l_receiptdate >= receipt_lo_days) &
        (l_receiptdate < receipt_hi_days)
    )

    codes = l_shipmode_code[mask]
    high = o_orderpriority_high[mask].to(torch.int64)
    low = (1 - high)

    # Initialize output tensors
    group_ids = torch.arange(2, device=codes.device, dtype=torch.int64)
    high_counts = torch.zeros(2, dtype=torch.int64, device=codes.device)
    low_counts = torch.zeros(2, dtype=torch.int64, device=codes.device)

    # Use scatter_add to match reference implementation exactly
    high_counts.scatter_add_(0, codes, high)
    low_counts.scatter_add_(0, codes, low)

    return group_ids, high_counts, low_counts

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
    SQL: SELECT l_shipmode,
         SUM(CASE WHEN o_orderpriority IN ('1-URGENT','2-HIGH') THEN 1 ELSE 0 END) AS high_line_count,
         SUM(CASE WHEN o_orderpriority NOT IN ('1-URGENT','2-HIGH') THEN 1 ELSE 0 END) AS low_line_count
         FROM orders, lineitem WHERE o_orderkey = l_orderkey AND l_shipmode IN ('MAIL','SHIP')
         AND l_commitdate < l_receiptdate AND l_shipdate < l_commitdate
         AND l_receiptdate >= '1994-01-01' AND l_receiptdate < '1995-01-01'
         GROUP BY l_shipmode ORDER BY l_shipmode;
    Description: TPC-H Q12 - counts urgent vs non-urgent orders by ship mode.
    Params:
      shipmode1, shipmode2 (str): allowed shipping modes.
      receipt_lo, receipt_hi (str): receipt date range.
      priority1, priority2 (str): high-priority order priority values.
    """
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    receipt_lo_days = int(pd.to_datetime(receipt_lo).timestamp() // 86400)
    receipt_hi_days = int(pd.to_datetime(receipt_hi).timestamp() // 86400)

    # Pre-filter lineitem on shipmode (reduces join size)
    li = df_lineitem[df_lineitem["l_shipmode"].isin([shipmode1, shipmode2])]

    joined = li.merge(df_orders, left_on="l_orderkey", right_on="o_orderkey")

    # Encode shipmode: MAIL=0, SHIP=1
    shipmode_code = (joined["l_shipmode"] == shipmode2).astype("int32")
    priority_high = (
        (joined["o_orderpriority"] == priority1)
        | (joined["o_orderpriority"] == priority2)
    ).astype("int32")

    l_commit_t = torch.as_tensor(
        ((joined["l_commitdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    l_receipt_t = torch.as_tensor(
        ((joined["l_receiptdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    l_ship_t = torch.as_tensor(
        ((joined["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    shipmode_t = torch.as_tensor(shipmode_code.to_cupy(), dtype=torch.int32)
    priority_t = torch.as_tensor(priority_high.to_cupy(), dtype=torch.int32)

    group_ids, high_counts, low_counts = _query_core(
        shipmode_t,
        priority_t,
        l_commit_t,
        l_receipt_t,
        l_ship_t,
        receipt_lo_days,
        receipt_hi_days,
    )

    # Decode group ids back to strings; order alphabetically (MAIL < SHIP)
    names = [shipmode1, shipmode2]  # index 0 -> MAIL, 1 -> SHIP
    ordered = sorted(range(2), key=lambda i: names[i])
    hc_host = high_counts.cpu().tolist()
    lc_host = low_counts.cpu().tolist()

    result = cudf.DataFrame({
        "l_shipmode": [names[i] for i in ordered],
        "high_line_count": [hc_host[i] for i in ordered],
        "low_line_count": [lc_host[i] for i in ordered],
    })
    return result
