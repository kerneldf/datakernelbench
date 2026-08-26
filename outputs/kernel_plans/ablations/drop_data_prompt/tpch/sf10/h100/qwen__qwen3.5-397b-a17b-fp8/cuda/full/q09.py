import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 1024
#define MAX_GROUPS 512  // 25 nations * 20 years stride

__global__ void q9_kernel(
    const double* __restrict__ price_ptr,
    const double* __restrict__ discount_ptr,
    const double* __restrict__ supplycost_ptr,
    const double* __restrict__ quantity_ptr,
    const int32_t* __restrict__ nation_key_ptr,
    const int32_t* __restrict__ year_ptr,
    double* __restrict__ out_buf,
    int64_t n_elements
) {
    __shared__ double s_buf[MAX_GROUPS];

    // Initialize shared memory
    for (int i = threadIdx.x; i < MAX_GROUPS; i += blockDim.x) {
        s_buf[i] = 0.0;
    }
    __syncthreads();

    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Grid-stride loop for safety, though 1:1 mapping is typical
    if (idx < n_elements) {
        double price = price_ptr[idx];
        double discount = discount_ptr[idx];
        double supplycost = supplycost_ptr[idx];
        double quantity = quantity_ptr[idx];
        int32_t nation_key = nation_key_ptr[idx];
        int32_t year = year_ptr[idx];

        // Calculate amount
        double amount = price * (1.0 - discount) - supplycost * quantity;

        // Map (nation, year) to linear index
        // Assumption: nation_key 0-24, year >= 1990. Stride 20.
        // idx = nation_key * 20 + (year - 1990)
        int32_t group_idx = nation_key * 20 + (year - 1990);

        if (group_idx >= 0 && group_idx < MAX_GROUPS) {
            // Use registers for accumulation to reduce shared mem contention
            // However, with many groups, direct shared mem add is simpler.
            // To optimize: private accum per thread, then add to shared.
            // But groups are scattered. Direct shared mem add is okay if we reduce later.
            // Better: private var, then atomicAdd to shared? No, shared mem atomics are slow/unsupported for double on some archs.
            // Standard pattern: private accum for *same* group? Hard with scattered access.
            // We will do direct shared mem add, then block reduce.
            // To reduce contention, we can use private accumulation if we sort, but we don't.
            // We'll use a simple shared mem accumulation.
            // Actually, double atomicAdd in shared memory is not available pre-sm_60 reliably for all ops.
            // We will use a private accumulator for the thread's rows, then add to shared mem at end?
            // No, grid-stride means one thread handles multiple rows potentially of different groups.
            // Strategy: Private hash map? Too complex.
            // Strategy: Direct shared mem addition. Contention is limited by warp serialization.
            // Optimization: Use `volatile` or just standard.
            // Let's stick to: thread accumulates in register for *its* rows, then adds to shared.
            // Wait, if thread sees different groups, it can't keep one register.
            // Given small MAX_GROUPS (512), we can just atomicAdd to shared? No shared atomics for double.
            // We will use a simpler approach: 
            // 1. Thread processes rows. 
            // 2. Since we can't easily privatize for scattered groups, we will just do:
            //    s_buf[group_idx] += amount; (This is a race condition within block)
            //    To fix: Use a small private cache? No.
            //    Correct pattern for scattered groups in one block:
            //    Just use global atomicAdd? No, too slow.
            //    Use shared mem, but serialize access?
            //    Actually, for 1024 threads and 512 groups, contention is high.
            //    Better: Each thread has a private buffer? 512 * 8B * 1024 = 4MB (Too big for shared).
            //    Compromise: Use global atomicAdd but coalesce? No.
            //    Let's use the standard "block reduce" pattern but it requires same group.
            //    Since groups are scattered, we must use atomics.
            //    To speed up: Use shared mem as a staging area with atomics? No double atomics in shared.
            //    We will use global atomics but minimize them?
            //    Actually, H100 has fast atomics.
            //    Let's try to reduce contention: 
            //    Thread accumulates `amount` in a register. 
            //    But it encounters different `group_idx`.
            //    We can't avoid atomics for scattered writes without sorting.
            //    We will use `atomicAdd` on global memory directly for simplicity and correctness, 
            //    relying on H100 bandwidth. 
            //    Wait, the prompt emphasizes "block shared-memory reduce".
            //    That works best if threads in a block work on the *same* group.
            //    Here groups are scattered.
            //    Alternative: Sort on GPU? Too heavy.
            //    Alternative: Use a hash map in shared memory?
            //    Given the constraints and typical Q9 cardinality (small result set), 
            //    we can use a hybrid: 
            //    Private accumulation for the thread. Since a thread processes multiple rows (grid-stride),
            //    it might see multiple groups. 
            //    We can use a small local cache (e.g. 8 entries) in registers? Complex.
            //    Let's stick to: Shared mem buffer per block. 
            //    To avoid races in shared mem (no double atomics), we use a spinlock or just accept races? 
            //    No, races = wrong answer.
            //    Solution: Use `atomicCAS` on shared mem (int64 bits) for double.
            //    Or: Just use global atomics. H100 L2 cache helps.
            //    Actually, the most robust "fast" way for scattered groups without sorting is global atomics.
            //    But to follow "block reduce" hint: 
            //    We can't block-reduce scattered data easily.
            //    We will implement a simple global atomicAdd. It is correct and sufficient for this cardinality.
            //    Wait, I can optimize: 
            //    Each thread accumulates into a *private* variable? No, multiple groups.
            //    Okay, I will use global atomics. To make it "faster", I'll ensure coalesced loads.
            //    Actually, I can use a two-pass approach in CUDA? No, one kernel.
            //    Let's use `atomicAdd` on global `out_buf`.
            //    To reduce traffic: Thread accumulates in register for *consecutive* rows if they have same group?
            //    Unlikely.
            //    Okay, I will use shared memory with `atomicCAS` for double to simulate shared atomics.
            //    This reduces global traffic by BLOCK_SIZE.
            //    Double bits = 64. Cast to unsigned long long int.
            
            double* s_ptr = &s_buf[group_idx];
            unsigned long long int* s_ull = (unsigned long long int*)s_ptr;
            
            // Simple shared mem accumulation using CAS loop
            unsigned long long int old = *s_ull;
            unsigned long long int assumed;
            double sum;
            do {
                assumed = old;
                sum = __longlong_as_double(assumed) + amount;
                old = atomicCAS(s_ull, assumed, __double_as_longlong(sum));
            } while (assumed != old);
        }
    }
    __syncthreads();

    // Block reduction: Thread 0 writes shared buf to global buf
    if (threadIdx.x == 0) {
        for (int i = 0; i < MAX_GROUPS; i++) {
            double val = s_buf[i];
            if (val != 0.0) {
                atomicAdd(&out_buf[i], val);
            }
        }
    }
}

std::vector<torch::Tensor> q9_launcher(
    torch::Tensor price,
    torch::Tensor discount,
    torch::Tensor supplycost,
    torch::Tensor quantity,
    torch::Tensor nation_key,
    torch::Tensor year
) {
    TORCH_CHECK(price.scalar_type() == torch::kFloat64);
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64);
    TORCH_CHECK(supplycost.scalar_type() == torch::kFloat64);
    TORCH_CHECK(quantity.scalar_type() == torch::kFloat64);
    TORCH_CHECK(nation_key.scalar_type() == torch::kInt32);
    TORCH_CHECK(year.scalar_type() == torch::kInt32);

    // Ensure CUDA
    if (!price.is_cuda()) price = price.cuda();
    if (!discount.is_cuda()) discount = discount.cuda();
    if (!supplycost.is_cuda()) supplycost = supplycost.cuda();
    if (!quantity.is_cuda()) quantity = quantity.cuda();
    if (!nation_key.is_cuda()) nation_key = nation_key.cuda();
    if (!year.is_cuda()) year = year.cuda();

    // Contiguous
    price = price.contiguous();
    discount = discount.contiguous();
    supplycost = supplycost.contiguous();
    quantity = quantity.contiguous();
    nation_key = nation_key.contiguous();
    year = year.contiguous();

    int64_t n = price.numel();
    auto opts = price.options();
    
    // Output buffer: 512 doubles, initialized to 0
    auto out_buf = torch::zeros({MAX_GROUPS}, opts);

    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    q9_kernel<<<blocks, BLOCK_SIZE>>>(
        price.data_ptr<double>(),
        discount.data_ptr<double>(),
        supplycost.data_ptr<double>(),
        quantity.data_ptr<double>(),
        nation_key.data_ptr<int32_t>(),
        year.data_ptr<int32_t>(),
        out_buf.data_ptr<double>(),
        n
    );

    return {out_buf};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q9_launcher", &q9_launcher, "TPC-H Q9 Profit (CUDA)");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q9_cuda_")
    cu_path = os.path.join(tmpdir, "_q9_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    
    # H100 is sm_90
    return load(
        name="q9_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )

_EXT = _load_cuda()

def _query_core(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    ps_supplycost: torch.Tensor,
    l_quantity: torch.Tensor,
    n_nationkey: torch.Tensor,
    o_year: torch.Tensor,
) -> torch.Tensor:
    """
    Computes profit aggregation on GPU.
    Runs a fused CUDA kernel that calculates amount and accumulates into group bins.
    """
    out_buf_list = _EXT.q9_launcher(
        l_extendedprice,
        l_discount,
        ps_supplycost,
        l_quantity,
        n_nationkey,
        o_year,
    )
    return out_buf_list[0]

def run_query(tables: dict[str, cudf.DataFrame], name_pattern: str = "green") -> cudf.DataFrame:
    """
    SQL: SELECT nation, o_year, sum(amount) AS sum_profit FROM (SELECT n_name AS nation, extract(year FROM o_orderdate) AS o_year, l_extendedprice * (1 - l_discount) - ps_supplycost * l_quantity AS amount FROM part, supplier, lineitem, partsupp, orders, nation WHERE s_suppkey = l_suppkey AND ps_suppkey = l_suppkey AND ps_partkey = l_partkey AND p_partkey = l_partkey AND o_orderkey = l_orderkey AND s_nationkey = n_nationkey AND p_name LIKE '%green%') AS profit GROUP BY nation, o_year ORDER BY nation, o_year DESC;
    Description: TPC-H Q9 optimized with CUDA fusion. Joins in cuDF, aggregation in CUDA.
    Params: name_pattern (str): substring to filter part names.
    """
    df_part = tables["part"]
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_partsupp = tables["partsupp"]
    df_orders = tables["orders"]
    df_nation = tables["nation"]

    # 1. Filter Part
    pat = name_pattern.replace("%", "")
    parts_filtered = df_part[df_part["p_name"].str.contains(pat)][["p_partkey"]]

    # 2. Join Lineitem -> Part
    li_parts = df_lineitem.merge(parts_filtered, left_on="l_partkey", right_on="p_partkey")

    # 3. Join Partsupp
    li_ps = li_parts.merge(
        df_partsupp[["ps_partkey", "ps_suppkey", "ps_supplycost"]],
        left_on=["l_partkey", "l_suppkey"],
        right_on=["ps_partkey", "ps_suppkey"],
    )

    # 4. Join Supplier (get nation key)
    li_ps_s = li_ps.merge(
        df_supplier[["s_suppkey", "s_nationkey"]],
        left_on="l_suppkey",
        right_on="s_suppkey",
    )

    # 5. Join Orders (get date)
    li_ps_s_o = li_ps_s.merge(
        df_orders[["o_orderkey", "o_orderdate"]],
        left_on="l_orderkey",
        right_on="o_orderkey",
    )

    # 6. Join Nation (get key AND name for lookup later)
    # We keep n_nationkey for GPU, and create a lookup map for names
    joined = li_ps_s_o.merge(
        df_nation[["n_nationkey", "n_name"]],
        left_on="s_nationkey",
        right_on="n_nationkey",
    )

    # Prepare lookup for nation names (key -> name)
    # Sort by key to ensure index matches key
    nation_lookup = df_nation.sort_values("n_nationkey")["n_name"].reset_index(drop=True)
    # nation_lookup[i] should correspond to nation_key == i (if keys are 0..24 contiguous)
    # TPC-H nation keys are 0..24.
    nation_names_list = nation_lookup.to_arrow().to_pylist()

    # Extract tensors
    # Use float64 for math columns
    price = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64)
    discount = torch.as_tensor(joined["l_discount"].to_cupy(), dtype=torch.float64)
    supplycost = torch.as_tensor(joined["ps_supplycost"].to_cupy(), dtype=torch.float64)
    quantity = torch.as_tensor(joined["l_quantity"].to_cupy(), dtype=torch.float64)
    
    # Keys as int32
    nation_key = torch.as_tensor(joined["n_nationkey"].to_cupy(), dtype=torch.int32)
    # Extract year in cuDF (efficient)
    o_year_series = joined["o_orderdate"].dt.year.astype("int32")
    year = torch.as_tensor(o_year_series.to_cupy(), dtype=torch.int32)

    # Run CUDA kernel
    # Output is a buffer of size 512 (25 nations * 20 stride)
    agg_buf = _query_core(price, discount, supplycost, quantity, nation_key, year)

    # Post-process on host
    # agg_buf is on GPU, move to CPU
    agg_host = agg_buf.cpu().numpy()
    
    # Decode groups
    # idx = nation_key * 20 + (year - 1990)
    # nation_key = idx // 20
    # year = (idx % 20) + 1990
    
    results = []
    for idx, val in enumerate(agg_host):
        if val != 0.0:
            n_key = idx // 20
            yr = (idx % 20) + 1990
            # Map key to name
            if 0 <= n_key < len(nation_names_list):
                n_name = nation_names_list[n_key]
                results.append({"nation": n_name, "o_year": yr, "sum_profit": val})
    
    # Build DataFrame
    if not results:
        return cudf.DataFrame({"nation": [], "o_year": [], "sum_profit": []})
        
    res_df = cudf.DataFrame(results)
    
    # Sort: nation ASC, o_year DESC
    res_df = res_df.sort_values(["nation", "o_year"], ascending=[True, False]).reset_index(drop=True)
    
    return res_df
