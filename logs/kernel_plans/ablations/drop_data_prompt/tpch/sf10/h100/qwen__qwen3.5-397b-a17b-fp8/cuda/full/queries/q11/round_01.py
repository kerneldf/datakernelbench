import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <thrust/device_ptr.h>
#include <thrust/sort.h>
#include <thrust/reduce.h>
#include <thrust/transform.h>
#include <thrust/copy.h>
#include <thrust/functional.h>
#include <thrust/execution_policy.h>
#include <vector>

// Functor for multiplying supplycost * availqty
struct MultiplyFunctor {
    const double* cost_ptr;
    const double* qty_ptr;
    __host__ __device__
    double operator()(const int i) const {
        return cost_ptr[i] * qty_ptr[i];
    }
};

// Functor for filtering sums > threshold
struct FilterFunctor {
    const double* sums_ptr;
    double threshold;
    __host__ __device__
    bool operator()(const int i) const {
        return sums_ptr[i] > threshold;
    }
};

// Functor for sorting sums DESC (keys are partkey, values are sums)
// thrust::sort_by_key sorts keys ASC. To sort sums DESC, we can sort by negative sums or use a custom comparator.
// Easier: sort keys ASC, then reverse? No, we want sums DESC.
// We can use a custom comparator for the values, but sort_by_key compares keys.
// Trick: We want to sort by 'sums'. So 'sums' should be the key for sorting.
// But we need to carry 'partkey' along.
// So sort_by_key(sums, partkey, greater<double>()).

std::vector<torch::Tensor> q11_launcher(
    torch::Tensor partkey,
    torch::Tensor supplycost,
    torch::Tensor availqty,
    double threshold_fraction
) {
    // Ensure inputs are on CUDA and contiguous
    if (!partkey.is_cuda()) partkey = partkey.cuda();
    if (!supplycost.is_cuda()) supplycost = supplycost.cuda();
    if (!availqty.is_cuda()) availqty = availqty.cuda();
    
    partkey = partkey.contiguous();
    supplycost = supplycost.contiguous();
    availqty = availqty.contiguous();

    TORCH_CHECK(partkey.scalar_type() == torch::kInt64, "partkey must be int64");
    TORCH_CHECK(supplycost.scalar_type() == torch::kFloat64, "supplycost must be float64");
    TORCH_CHECK(availqty.scalar_type() == torch::kFloat64, "availqty must be float64");

    int64_t n = partkey.numel();
    if (n == 0) {
        return {torch::empty({0}, partkey.options()), torch::empty({0}, supplycost.options())};
    }

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    auto exec_policy = thrust::cuda::par.on(stream);

    // 1. Compute values = supplycost * availqty
    torch::Tensor values = torch::empty({n}, supplycost.options());
    MultiplyFunctor mult_fn{supplycost.data_ptr<double>(), availqty.data_ptr<double>()};
    thrust::transform(exec_policy,
                      thrust::make_counting_iterator<int64_t>(0),
                      thrust::make_counting_iterator<int64_t>(n),
                      thrust::device_pointer_cast(values.data_ptr<double>()),
                      mult_fn);

    // 2. Sort by partkey (keys), carrying values
    torch::Tensor sorted_keys = partkey.clone();
    torch::Tensor sorted_values = values.clone();
    
    thrust::sort_by_key(exec_policy,
                        thrust::device_pointer_cast(sorted_keys.data_ptr<int64_t>()),
                        thrust::device_pointer_cast(sorted_keys.data_ptr<int64_t>()) + n,
                        thrust::device_pointer_cast(sorted_values.data_ptr<double>()));

    // 3. Reduce by key (sum values per partkey)
    // Output buffers (max size N)
    torch::Tensor unique_keys = torch::empty({n}, sorted_keys.options());
    torch::Tensor sums = torch::empty({n}, sorted_values.options());

    auto keys_begin = thrust::device_pointer_cast(sorted_keys.data_ptr<int64_t>());
    auto vals_begin = thrust::device_pointer_cast(sorted_values.data_ptr<double>());
    auto out_keys_begin = thrust::device_pointer_cast(unique_keys.data_ptr<int64_t>());
    auto out_sums_begin = thrust::device_pointer_cast(sums.data_ptr<double>());

    auto end_pair = thrust::reduce_by_key(exec_policy,
                                          keys_begin, keys_begin + n,
                                          vals_begin,
                                          out_keys_begin,
                                          out_sums_begin);
    
    int64_t m = end_pair.first - out_keys_begin; // Number of unique keys

    // Resize tensors to actual unique count
    unique_keys = unique_keys.narrow(0, 0, m);
    sums = sums.narrow(0, 0, m);

    // 4. Compute global total sum
    double total_sum = thrust::reduce(exec_policy,
                                      thrust::device_pointer_cast(sums.data_ptr<double>()),
                                      thrust::device_pointer_cast(sums.data_ptr<double>()) + m,
                                      0.0);
    
    double threshold = total_sum * threshold_fraction;

    if (m == 0 || total_sum == 0.0) {
        return {torch::empty({0}, unique_keys.options()), torch::empty({0}, sums.options())};
    }

    // 5. Filter sums > threshold
    // We need to copy keys and sums that satisfy the condition.
    // Allocate max size m
    torch::Tensor filt_keys = torch::empty({m}, unique_keys.options());
    torch::Tensor filt_sums = torch::empty({m}, sums.options());

    FilterFunctor filter_fn{sums.data_ptr<double>(), threshold};
    
    // copy_if with counting iterator for indices
    auto idx_begin = thrust::make_counting_iterator<int64_t>(0);
    auto out_filt_keys = thrust::device_pointer_cast(filt_keys.data_ptr<int64_t>());
    auto out_filt_sums = thrust::device_pointer_cast(filt_sums.data_ptr<double>());

    // We need a stencil iterator for the predicate (sums)
    // thrust::copy_if(input_range, stencil_range, output_range, pred)
    // But we have two outputs (keys, sums).
    // Easier: Create a struct {key, sum} and copy_if that?
    // Or use two copy_if calls with the same predicate logic?
    // Thrust copy_if with counting_iterator allows capturing index i, then accessing sums[i].
    
    // Let's use a transform_iterator or just a lambda that captures sums pointer.
    // Actually, thrust::copy_if with counting_iterator works well for gathering.
    
    auto gather_pred = [sums_ptr = sums.data_ptr<double>(), thresh = threshold] __host__ __device__ (int64_t i) {
        return sums_ptr[i] > thresh;
    };

    // Copy keys
    auto out_k_end = thrust::copy_if(exec_policy,
                                     idx_begin, idx_begin + m,
                                     out_filt_keys,
                                     gather_pred);
    int64_t k = out_k_end - out_filt_keys;

    // Copy sums (using same predicate)
    auto gather_sum = [sums_ptr = sums.data_ptr<double>()] __host__ __device__ (int64_t i) {
        return sums_ptr[i];
    };
    
    // We need to copy the actual sum values.
    // copy_if with transform_iterator for output?
    // Or just copy_if from sums array using the same predicate?
    // thrust::copy_if(stencil_begin, stencil_end, keys_begin, out_begin, pred) -> copies keys.
    // We want to copy sums too.
    // Let's just do a second copy_if for sums, it's cheap.
    auto out_s_end = thrust::copy_if(exec_policy,
                                     sums.data_ptr<double>(), sums.data_ptr<double>() + m,
                                     out_filt_sums,
                                     [sums_ptr = sums.data_ptr<double>(), thresh = threshold] __host__ __device__ (double val) {
                                         return val > thresh;
                                     });
    
    // Resize to k
    filt_keys = filt_keys.narrow(0, 0, k);
    filt_sums = filt_sums.narrow(0, 0, k);

    if (k == 0) {
        return {filt_keys, filt_sums};
    }

    // 6. Sort by sums DESC
    // sort_by_key(sums, keys, greater<double>())
    thrust::sort_by_key(exec_policy,
                        thrust::device_pointer_cast(filt_sums.data_ptr<double>()),
                        thrust::device_pointer_cast(filt_sums.data_ptr<double>()) + k,
                        thrust::device_pointer_cast(filt_keys.data_ptr<int64_t>()),
                        thrust::greater<double>());

    return {filt_keys, filt_sums};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q11_launcher", &q11_launcher, "TPC-H Q11 CUDA Optimized");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q11_cuda_")
    cu_path = os.path.join(tmpdir, "_q11_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    
    # H100 is sm_90
    return load(
        name="q11_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()

def run_query(
    tables: dict[str, cudf.DataFrame],
    nation_name: str = "GERMANY",
    threshold_fraction: float = 0.0001,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT ps_partkey, sum(ps_supplycost * ps_availqty) AS value
        FROM partsupp, supplier, nation
        WHERE ps_suppkey = s_suppkey AND s_nationkey = n_nationkey AND n_name = 'GERMANY'
        GROUP BY ps_partkey
        HAVING sum(ps_supplycost * ps_availqty) > (
            SELECT sum(ps_supplycost * ps_availqty) * 0.0001
            FROM partsupp, supplier, nation
            WHERE ps_suppkey = s_suppkey AND s_nationkey = n_nationkey AND n_name = 'GERMANY'
        )
        ORDER BY value DESC;
    Description: TPC-H Q11 - Identifies parts contributing significantly to the total
                 supply cost value for suppliers in a given nation.
                 Optimized using fused CUDA kernel (Thrust) for sort, reduce, filter, and sort.
                 Reduces memory passes and kernel launch overhead compared to eager PyTorch.
    Params:
        tables (dict[str, cudf.DataFrame]): Input tables (partsupp, supplier, nation).
        nation_name (str): nation name filter literal.
        threshold_fraction (float): fractional threshold used in HAVING clause.
    """
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]

    # Filter nation (cuDF optimized for string ops)
    filtered_nation = df_nation[df_nation["n_name"] == nation_name]

    # Join supplier <-> nation
    sup_nat = df_supplier.merge(
        filtered_nation, left_on="s_nationkey", right_on="n_nationkey"
    )

    # Join partsupp <-> (supplier <-> nation)
    joined = df_partsupp.merge(sup_nat, left_on="ps_suppkey", right_on="s_suppkey")

    # Extract tensors to CUDA
    # Use float64 for value computation to match reference precision
    ps_partkey_t = torch.as_tensor(joined["ps_partkey"].to_cupy(), dtype=torch.int64, device='cuda')
    ps_supplycost_t = torch.as_tensor(joined["ps_supplycost"].to_cupy(), dtype=torch.float64, device='cuda')
    ps_availqty_t = torch.as_tensor(joined["ps_availqty"].to_cupy(), dtype=torch.float64, device='cuda')

    # Call fused CUDA kernel
    keys_t, values_t = _EXT.q11_launcher(
        ps_partkey_t,
        ps_supplycost_t,
        ps_availqty_t,
        threshold_fraction
    )

    # Construct result DataFrame
    # keys_t is int64, values_t is float64
    return cudf.DataFrame({
        "ps_partkey": keys_t,
        "value": values_t,
    })
