import os
import tempfile
import torch
import cudf
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <thrust/device_ptr.h>
#include <thrust/sort.h>
#include <thrust/reduce.h>
#include <thrust/transform.h>
#include <thrust/copy.h>
#include <thrust/functional.h>
#include <thrust/iterator/zip_iterator.h>
#include <tuple>

std::tuple<torch::Tensor, torch::Tensor> q11_launcher(
    torch::Tensor keys,
    torch::Tensor costs,
    torch::Tensor qtys,
    double threshold_fraction
) {
    auto n = keys.size(0);
    if (n == 0) {
        return std::make_tuple(
            torch::empty({0}, keys.options()),
            torch::empty({0}, costs.options())
        );
    }

    // Ensure contiguous and on CUDA
    keys = keys.contiguous().cuda();
    costs = costs.contiguous().cuda();
    qtys = qtys.contiguous().cuda();

    auto keys_ptr = thrust::device_ptr<int64_t>(keys.data_ptr<int64_t>());
    auto costs_ptr = thrust::device_ptr<double>(costs.data_ptr<double>());
    auto qtys_ptr = thrust::device_ptr<double>(qtys.data_ptr<double>());

    // Allocate values tensor: value = cost * qty
    torch::Tensor values = torch::empty({n}, costs.options());
    auto values_ptr = thrust::device_ptr<double>(values.data_ptr<double>());

    // Compute values = costs * qtys (Memory-bound transform)
    thrust::transform(
        costs_ptr, costs_ptr + n,
        qtys_ptr,
        values_ptr,
        thrust::multiplies<double>()
    );

    // Sort by keys (partkey) to prepare for reduction
    thrust::sort_by_key(keys_ptr, keys_ptr + n, values_ptr);

    // Prepare output buffers for unique keys and sums (worst case size n)
    torch::Tensor out_keys = torch::empty({n}, keys.options());
    torch::Tensor out_values = torch::empty({n}, costs.options());
    
    auto out_keys_ptr = thrust::device_ptr<int64_t>(out_keys.data_ptr<int64_t>());
    auto out_values_ptr = thrust::device_ptr<double>(out_values.data_ptr<double>());

    // Reduce by key (sum values for each partkey)
    auto new_end = thrust::reduce_by_key(
        keys_ptr, keys_ptr + n,
        values_ptr,
        out_keys_ptr,
        out_values_ptr
    );

    int64_t num_unique = new_end.first - out_keys_ptr;
    if (num_unique == 0) {
        return std::make_tuple(
            torch::empty({0}, keys.options()),
            torch::empty({0}, costs.options())
        );
    }

    // Compute global sum for threshold
    double total_sum = thrust::reduce(out_values_ptr, out_values_ptr + num_unique);
    double threshold = total_sum * threshold_fraction;

    // Filter: keep rows where value > threshold
    // Use zip iterator to filter keys and values together in place
    auto zip_in = thrust::make_zip_iterator(thrust::make_tuple(out_keys_ptr, out_values_ptr));
    auto zip_out = thrust::make_zip_iterator(thrust::make_tuple(out_keys_ptr, out_values_ptr));
    
    // Lambda for predicate (captures threshold)
    auto pred = [threshold] __device__ (const thrust::tuple<int64_t, double>& t) {
        return thrust::get<1>(t) > threshold;
    };

    auto new_end_zip = thrust::copy_if(
        zip_in, zip_in + num_unique,
        zip_out,
        pred
    );
    
    int64_t num_filtered = new_end_zip - zip_out;
    if (num_filtered == 0) {
        return std::make_tuple(
            torch::empty({0}, keys.options()),
            torch::empty({0}, costs.options())
        );
    }

    // Sort by value DESC
    // We sort the filtered range [0, num_filtered)
    // sort_by_key sorts the first range (values) and permutes the second (keys)
    auto filt_keys_ptr = out_keys_ptr;
    auto filt_vals_ptr = out_values_ptr;

    thrust::sort_by_key(
        filt_vals_ptr, filt_vals_ptr + num_filtered,
        filt_keys_ptr,
        thrust::greater<double>()
    );

    // Slice tensors to the filtered size
    // slice returns a view, storage is still allocated for 'n', but numel is num_filtered
    out_keys = out_keys.slice(0, 0, num_filtered);
    out_values = out_values.slice(0, 0, num_filtered);

    return std::make_tuple(out_keys, out_values);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q11_launcher", &q11_launcher, "TPC-H Q11 Aggregation (CUDA Thrust)");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q11_cuda_")
    cu_path = os.path.join(tmpdir, "_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    
    return load(
        name="q11_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=["-O3", "-arch=sm_90", "-std=c++17", "--extended-lambda"],
        with_cuda=True,
        build_directory=build_dir,
    )

# Compile and load CUDA extension at module import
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
                 Optimized using CUDA Thrust primitives for GroupBy and Sort.
                 cuDF handles joins (small dimensions), CUDA handles aggregation on large fact table.
    Params:
        tables (dict[str, cudf.DataFrame]): Input tables.
        nation_name (str): Nation name filter literal.
        threshold_fraction (float): Fractional threshold for HAVING clause.
    """
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]

    # Filter nation
    filtered_nation = df_nation[df_nation["n_name"] == nation_name]

    # Join supplier <-> nation
    sup_nat = df_supplier.merge(
        filtered_nation, left_on="s_nationkey", right_on="n_nationkey"
    )

    # Join partsupp <-> (supplier <-> nation)
    joined = df_partsupp.merge(sup_nat, left_on="ps_suppkey", right_on="s_suppkey")

    # Extract tensors (zero-copy from cupy)
    ps_partkey_t = torch.as_tensor(joined["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_supplycost_t = torch.as_tensor(joined["ps_supplycost"].to_cupy(), dtype=torch.float64)
    ps_availqty_t = torch.as_tensor(joined["ps_availqty"].to_cupy(), dtype=torch.float64)

    # Call CUDA kernel for fused aggregation, filtering, and sorting
    keys_t, values_t = _EXT.q11_launcher(
        ps_partkey_t, ps_supplycost_t, ps_availqty_t, threshold_fraction
    )

    return cudf.DataFrame({
        "ps_partkey": keys_t,
        "value": values_t,
    })
