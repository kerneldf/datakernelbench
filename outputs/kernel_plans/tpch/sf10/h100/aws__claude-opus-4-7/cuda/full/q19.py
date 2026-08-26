import os
import tempfile
import torch
import cudf
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 512

__global__ void q19_kernel(
    const double*  __restrict__ quantity_ptr,
    const double*  __restrict__ price_ptr,
    const double*  __restrict__ discount_ptr,
    const int32_t* __restrict__ brand_ptr,
    const int32_t* __restrict__ cont_ptr,
    const int64_t* __restrict__ size_ptr,
    double* __restrict__ out_ptr,
    int64_t n_elements
) {
    __shared__ double sdata[BLOCK_SIZE];
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    double my_rev = 0.0;

    if (idx < n_elements) {
        int32_t brand = brand_ptr[idx];
        int32_t cont  = cont_ptr[idx];
        int64_t sz    = size_ptr[idx];
        double  qty   = quantity_ptr[idx];

        // size is always >= 1 in TPC-H, but enforce per spec
        bool size_ok = (sz >= 1);

        bool c1 = (brand == 12) && (cont == 1) && (qty >= 1.0)  && (qty <= 11.0) && size_ok && (sz <= 5);
        bool c2 = (brand == 23) && (cont == 2) && (qty >= 10.0) && (qty <= 20.0) && size_ok && (sz <= 10);
        bool c3 = (brand == 34) && (cont == 3) && (qty >= 20.0) && (qty <= 30.0) && size_ok && (sz <= 15);

        bool keep = c1 || c2 || c3;
        if (keep) {
            double price = price_ptr[idx];
            double disc  = discount_ptr[idx];
            my_rev = price * (1.0 - disc);
        }
    }

    sdata[threadIdx.x] = my_rev;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sdata[threadIdx.x] += sdata[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(out_ptr, sdata[0]);
    }
}

double q19_launcher(
    torch::Tensor quantity,
    torch::Tensor price,
    torch::Tensor discount,
    torch::Tensor brand,
    torch::Tensor cont,
    torch::Tensor size
) {
    TORCH_CHECK(quantity.scalar_type() == torch::kFloat64, "quantity must be float64");
    TORCH_CHECK(price.scalar_type() == torch::kFloat64, "price must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(brand.scalar_type() == torch::kInt32, "brand must be int32");
    TORCH_CHECK(cont.scalar_type() == torch::kInt32, "cont must be int32");
    TORCH_CHECK(size.scalar_type() == torch::kInt64, "size must be int64");

    quantity = quantity.contiguous();
    price = price.contiguous();
    discount = discount.contiguous();
    brand = brand.contiguous();
    cont = cont.contiguous();
    size = size.contiguous();

    int64_t n = quantity.numel();
    auto out = torch::zeros({1}, price.options());

    if (n == 0) return 0.0;

    int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    q19_kernel<<<blocks, BLOCK_SIZE>>>(
        quantity.data_ptr<double>(),
        price.data_ptr<double>(),
        discount.data_ptr<double>(),
        brand.data_ptr<int32_t>(),
        cont.data_ptr<int32_t>(),
        size.data_ptr<int64_t>(),
        out.data_ptr<double>(),
        n
    );
    return out.item<double>();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q19_launcher", &q19_launcher, "TPC-H Q19 fused filter+revenue (CUDA)");
}
'''


def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q19_cuda_")
    cu_path = os.path.join(tmpdir, "_q19_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q19_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90", "--use_fast_math"],
        with_cuda=True,
        build_directory=build_dir,
    )


_EXT = _load_cuda()


def run_query(
    tables: dict[str, cudf.DataFrame],
    brand1: str = "Brand#12",
    brand2: str = "Brand#23",
    brand3: str = "Brand#34",
    shipinstruct: str = "DELIVER IN PERSON",
) -> float:
    """
    SQL: TPC-H Q19 - SELECT sum(l_extendedprice * (1 - l_discount)) AS revenue
         FROM lineitem, part WHERE three OR'd brand/container/qty/size predicates
         joined on p_partkey=l_partkey, with l_shipmode IN ('AIR','AIR REG')
         AND l_shipinstruct = 'DELIVER IN PERSON'.

    Description:
        - cuDF: pre-filter lineitem on shipmode/shipinstruct; pre-filter part on the
          three brands; encode brand and container into compact int32 group ids; join.
        - CUDA (fused): single __global__ pass that evaluates the three disjuncts in
          registers, conditionally projects revenue = price*(1-discount), then does a
          shared-memory block reduction with one atomicAdd per block. Memory-bound
          path: one HBM scan over the joined columns instead of multiple cuDF passes
          and torch boolean temporaries.

    Params:
        brand1, brand2, brand3 (str): brand literals.
        shipinstruct (str): ship instruction literal.
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    # --- cuDF prep: narrow lineitem ---
    li_mask = (
        ((df_lineitem["l_shipmode"] == "AIR") | (df_lineitem["l_shipmode"] == "AIR REG"))
        & (df_lineitem["l_shipinstruct"] == shipinstruct)
    )
    li = df_lineitem[li_mask][["l_partkey", "l_quantity", "l_extendedprice", "l_discount"]]

    # --- cuDF prep: narrow part to the three brands and encode brand/container ---
    pt_mask = (
        (df_part["p_brand"] == brand1)
        | (df_part["p_brand"] == brand2)
        | (df_part["p_brand"] == brand3)
    )
    pt = df_part[pt_mask][["p_partkey", "p_brand", "p_container", "p_size"]]

    p_brand_col = pt["p_brand"]
    brand_encoded = (
        (p_brand_col == brand1).astype("int32") * 12
        + (p_brand_col == brand2).astype("int32") * 23
        + (p_brand_col == brand3).astype("int32") * 34
    )

    cont = pt["p_container"]
    sm = ((cont == "SM CASE") | (cont == "SM BOX") | (cont == "SM PACK") | (cont == "SM PKG")).astype("int32")
    md = ((cont == "MED BAG") | (cont == "MED BOX") | (cont == "MED PKG") | (cont == "MED PACK")).astype("int32")
    lg = ((cont == "LG CASE") | (cont == "LG BOX") | (cont == "LG PACK") | (cont == "LG PKG")).astype("int32")
    container_grp = sm * 1 + md * 2 + lg * 3

    pt2 = cudf.DataFrame(
        {
            "p_partkey": pt["p_partkey"].reset_index(drop=True),
            "p_brand_id": brand_encoded.reset_index(drop=True),
            "p_container_grp": container_grp.reset_index(drop=True),
            "p_size": pt["p_size"].reset_index(drop=True),
        }
    )

    # Drop rows where container is not in any of the three groups; they can never match.
    pt2 = pt2[pt2["p_container_grp"] != 0]

    if len(pt2) == 0 or len(li) == 0:
        return 0.0

    joined = li.merge(pt2, left_on="l_partkey", right_on="p_partkey")

    if len(joined) == 0:
        return 0.0

    # --- Tensorize ---
    quantity_t = torch.as_tensor(joined["l_quantity"].to_cupy(), dtype=torch.float64)
    price_t = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64)
    discount_t = torch.as_tensor(joined["l_discount"].to_cupy(), dtype=torch.float64)
    brand_t = torch.as_tensor(joined["p_brand_id"].to_cupy(), dtype=torch.int32)
    cont_t = torch.as_tensor(joined["p_container_grp"].to_cupy(), dtype=torch.int32)
    size_t = torch.as_tensor(joined["p_size"].to_cupy(), dtype=torch.int64)

    rev = _EXT.q19_launcher(quantity_t, price_t, discount_t, brand_t, cont_t, size_t)
    return float(rev)
