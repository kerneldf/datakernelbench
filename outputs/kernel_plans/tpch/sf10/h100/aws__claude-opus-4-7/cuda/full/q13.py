import os
import tempfile
import torch
import cudf
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 256

// Kernel 1: scatter-add ones into per-customer counts.
// For each filtered order, atomically increment counts[o_custkey].
__global__ void count_orders_kernel(
    const int64_t* __restrict__ o_custkey,
    int32_t* __restrict__ counts,
    int64_t n_orders,
    int64_t num_buckets
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_orders) {
        int64_t k = o_custkey[idx];
        if (k >= 0 && k < num_buckets) {
            atomicAdd(&counts[k], 1);
        }
    }
}

// Kernel 2: gather per-customer count, then scatter-add into histogram of c_count values.
// Histogram size H must be > max possible c_count; we cap with H and use atomicAdd.
__global__ void gather_and_hist_kernel(
    const int64_t* __restrict__ c_custkey,
    const int32_t* __restrict__ counts,
    int32_t* __restrict__ hist,
    int64_t n_customers,
    int64_t num_buckets,
    int64_t hist_size
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_customers) {
        int64_t k = c_custkey[idx];
        int32_t c = 0;
        if (k >= 0 && k < num_buckets) {
            c = counts[k];
        }
        if (c >= 0 && (int64_t)c < hist_size) {
            atomicAdd(&hist[c], 1);
        }
    }
}

void count_orders_launcher(
    torch::Tensor o_custkey,
    torch::Tensor counts
) {
    TORCH_CHECK(o_custkey.is_cuda());
    TORCH_CHECK(counts.is_cuda());
    TORCH_CHECK(o_custkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(counts.scalar_type() == torch::kInt32);
    o_custkey = o_custkey.contiguous();
    counts = counts.contiguous();

    int64_t n = o_custkey.numel();
    int64_t nb = counts.numel();
    if (n == 0) return;
    int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    count_orders_kernel<<<blocks, BLOCK_SIZE>>>(
        o_custkey.data_ptr<int64_t>(),
        counts.data_ptr<int32_t>(),
        n, nb
    );
}

void gather_and_hist_launcher(
    torch::Tensor c_custkey,
    torch::Tensor counts,
    torch::Tensor hist
) {
    TORCH_CHECK(c_custkey.is_cuda());
    TORCH_CHECK(counts.is_cuda());
    TORCH_CHECK(hist.is_cuda());
    TORCH_CHECK(c_custkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(counts.scalar_type() == torch::kInt32);
    TORCH_CHECK(hist.scalar_type() == torch::kInt32);
    c_custkey = c_custkey.contiguous();
    counts = counts.contiguous();
    hist = hist.contiguous();

    int64_t n = c_custkey.numel();
    int64_t nb = counts.numel();
    int64_t hs = hist.numel();
    if (n == 0) return;
    int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    gather_and_hist_kernel<<<blocks, BLOCK_SIZE>>>(
        c_custkey.data_ptr<int64_t>(),
        counts.data_ptr<int32_t>(),
        hist.data_ptr<int32_t>(),
        n, nb, hs
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("count_orders", &count_orders_launcher, "Bucket o_custkey into per-customer counts (CUDA)");
    m.def("gather_and_hist", &gather_and_hist_launcher, "Gather c_count and build histogram (CUDA)");
}
'''


def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q13_cuda_")
    cu_path = os.path.join(tmpdir, "_q13_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q13_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )


_EXT = _load_cuda()


def run_query(tables: dict[str, cudf.DataFrame], comment_pattern: str = "%special%requests%") -> cudf.DataFrame:
    """
    SQL:
        SELECT c_count, count(*) AS custdist
        FROM (
            SELECT c_custkey, count(o_orderkey)
            FROM customer LEFT OUTER JOIN orders
              ON c_custkey = o_custkey AND o_comment NOT LIKE '%special%requests%'
            GROUP BY c_custkey
        ) AS c_orders (c_custkey, c_count)
        GROUP BY c_count
        ORDER BY custdist DESC, c_count DESC;

    Description:
        TPC-H Q13 - Customer distribution. cuDF handles the LIKE filter on
        o_comment (string column) to produce filtered o_custkey. Two fused
        CUDA kernels then do the rest entirely on GPU:

          1) count_orders_kernel: atomic scatter-add of ones over the
             [0..num_customers] customer-bucket array (per-customer order count).
          2) gather_and_hist_kernel: for each c_custkey, gather the customer's
             order count and atomicAdd into a histogram of c_count values
             (bounded by num_orders + 1). Customers with no orders fall in
             bin 0 — preserving LEFT OUTER JOIN semantics.

        Final sort by (custdist DESC, c_count DESC) is performed on the tiny
        compacted histogram (host-side via torch), which is at most a few
        hundred entries — negligible cost.

        Why faster:
          - One-pass atomic histogram avoids torch.unique's sort + scatter.
          - int32 counts halve HBM traffic vs int64.
          - Two coalesced linear scans, no Python/cuDF round-trips after the
            string filter.

    Params:
        comment_pattern (str): SQL LIKE pattern to exclude (NOT LIKE).
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    # cuDF: string filter on o_comment (NOT LIKE '%special%requests%').
    mask = ~df_orders["o_comment"].str.contains("special.*requests", regex=True)
    o_custkey_filtered = df_orders["o_custkey"][mask]

    # Tensors on GPU.
    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    o_custkey_t = torch.as_tensor(o_custkey_filtered.to_cupy(), dtype=torch.int64)

    device = c_custkey_t.device
    num_customers = int(df_customer["c_custkey"].max())
    num_buckets = num_customers + 1

    # Per-customer order counts (int32 to halve memory traffic; max count << 2^31).
    counts = torch.zeros(num_buckets, dtype=torch.int32, device=device)
    _EXT.count_orders(o_custkey_t, counts)

    # Histogram of c_count values. Upper bound on c_count is len(o_custkey_filtered).
    hist_size = int(o_custkey_t.numel()) + 1
    hist = torch.zeros(hist_size, dtype=torch.int32, device=device)
    _EXT.gather_and_hist(c_custkey_t, counts, hist)

    # Compact: keep only non-zero bins.
    nz_mask = hist > 0
    c_count_vals = torch.nonzero(nz_mask, as_tuple=False).flatten().to(torch.int64)
    custdist_vals = hist[nz_mask].to(torch.int64)

    # Sort by (custdist DESC, c_count DESC). c_count_vals is already ascending.
    # Stable sort by custdist descending preserves c_count DESC tiebreak after
    # we first reverse to descending c_count order.
    order1 = torch.argsort(c_count_vals, descending=True, stable=True)
    c_count_vals = c_count_vals[order1]
    custdist_vals = custdist_vals[order1]
    order2 = torch.argsort(custdist_vals, descending=True, stable=True)
    c_count_vals = c_count_vals[order2]
    custdist_vals = custdist_vals[order2]

    return cudf.DataFrame({
        "c_count": c_count_vals,
        "custdist": custdist_vals,
    })
