/*
 * TPC-H Q6: SUM(price * discount) with date/discount/quantity filters.
 * Generic over float32/float64 (like Triton).
 */

#include <torch/extension.h>

#define BLOCK_SIZE 1024

template<typename scalar_t>
__global__ void tpch_q6_kernel(
    const scalar_t* __restrict__ price_ptr,
    const scalar_t* __restrict__ discount_ptr,
    const scalar_t* __restrict__ quantity_ptr,
    const int64_t* __restrict__ shipdate_ptr,
    int64_t date_lo,
    int64_t date_hi,
    double disc_lo,
    double disc_hi,
    double qty_hi,
    scalar_t* __restrict__ out_ptr,
    int64_t n_elements
) {
    __shared__ scalar_t block_revenue[BLOCK_SIZE];
    scalar_t disc_lo_s = static_cast<scalar_t>(disc_lo);
    scalar_t disc_hi_s = static_cast<scalar_t>(disc_hi);
    scalar_t qty_hi_s = static_cast<scalar_t>(qty_hi);

    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    scalar_t my_rev = scalar_t(0);
    if (idx < n_elements) {
        int64_t sd = shipdate_ptr[idx];
        scalar_t disc = discount_ptr[idx];
        scalar_t qty = quantity_ptr[idx];
        bool keep = (sd >= date_lo) && (sd < date_hi)
                 && (disc >= disc_lo_s) && (disc <= disc_hi_s)
                 && (qty < qty_hi_s);
        if (keep) {
            scalar_t p = price_ptr[idx];
            my_rev = p * disc;
        }
    }
    block_revenue[threadIdx.x] = my_rev;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s)
            block_revenue[threadIdx.x] += block_revenue[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0)
        atomicAdd(out_ptr, block_revenue[0]);
}

double tpch_q6(
    torch::Tensor price,
    torch::Tensor discount,
    torch::Tensor quantity,
    torch::Tensor shipdate,
    int64_t date_lo,
    int64_t date_hi,
    double disc_lo,
    double disc_hi,
    double qty_hi
) {
    TORCH_CHECK(price.sizes() == discount.sizes() && price.sizes() == quantity.sizes());
    TORCH_CHECK(price.scalar_type() == torch::kFloat32 || price.scalar_type() == torch::kFloat64);
    TORCH_CHECK(discount.scalar_type() == price.scalar_type() && quantity.scalar_type() == price.scalar_type());

    if (!price.is_cuda()) price = price.to(torch::Device(torch::kCUDA, 0));
    if (!discount.is_cuda()) discount = discount.to(torch::Device(torch::kCUDA, 0));
    if (!quantity.is_cuda()) quantity = quantity.to(torch::Device(torch::kCUDA, 0));
    if (!shipdate.is_cuda()) shipdate = shipdate.to(torch::Device(torch::kCUDA, 0));
    price = price.contiguous();
    discount = discount.contiguous();
    quantity = quantity.contiguous();
    shipdate = shipdate.contiguous();

    int64_t n = price.numel();
    auto out = torch::zeros({1}, price.options());
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;

    if (price.scalar_type() == torch::kFloat64) {
        tpch_q6_kernel<double><<<blocks, BLOCK_SIZE>>>(
            price.data_ptr<double>(),
            discount.data_ptr<double>(),
            quantity.data_ptr<double>(),
            shipdate.data_ptr<int64_t>(),
            date_lo, date_hi,
            disc_lo, disc_hi, qty_hi,
            out.data_ptr<double>(),
            n
        );
        return out.item<double>();
    } else {
        tpch_q6_kernel<float><<<blocks, BLOCK_SIZE>>>(
            price.data_ptr<float>(),
            discount.data_ptr<float>(),
            quantity.data_ptr<float>(),
            shipdate.data_ptr<int64_t>(),
            date_lo, date_hi,
            disc_lo, disc_hi, qty_hi,
            out.data_ptr<float>(),
            n
        );
        return static_cast<double>(out.item<float>());
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("tpch_q6", &tpch_q6, "TPC-H Q6 revenue (CUDA)");
}
