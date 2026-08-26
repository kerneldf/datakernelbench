/*
 * Weighted sum: out[i] = a[i]*w1 + b[i]*w2
 * Generic over float32 and float64 (like Triton); dispatches in C++.
 */

#include <torch/extension.h>

#define BLOCK_SIZE 1024

template<typename scalar_t>
__global__ void weighted_sum_kernel(
    const scalar_t* __restrict__ a_ptr,
    const scalar_t* __restrict__ b_ptr,
    scalar_t* __restrict__ out_ptr,
    double w1,
    double w2,
    int64_t n_elements
) {
    scalar_t w1_s = static_cast<scalar_t>(w1);
    scalar_t w2_s = static_cast<scalar_t>(w2);
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elements) {
        out_ptr[idx] = a_ptr[idx] * w1_s + b_ptr[idx] * w2_s;
    }
}

torch::Tensor weighted_sum(
    torch::Tensor a,
    torch::Tensor b,
    double w1,
    double w2
) {
    TORCH_CHECK(a.sizes() == b.sizes());
    TORCH_CHECK(a.scalar_type() == b.scalar_type(),
                "weighted_sum: a and b must have the same dtype");
    TORCH_CHECK(a.scalar_type() == torch::kFloat32 || a.scalar_type() == torch::kFloat64,
                "weighted_sum: only float32 and float64 are supported");

    // Move to CUDA if needed (generic device)
    if (!a.is_cuda()) a = a.to(torch::Device(torch::kCUDA, 0));
    if (!b.is_cuda()) b = b.to(torch::Device(torch::kCUDA, 0));
    a = a.contiguous();
    b = b.contiguous();

    auto out = torch::empty_like(a);
    int64_t n = a.numel();
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;

    if (a.scalar_type() == torch::kFloat64) {
        weighted_sum_kernel<double><<<blocks, BLOCK_SIZE>>>(
            a.data_ptr<double>(),
            b.data_ptr<double>(),
            out.data_ptr<double>(),
            w1, w2, n
        );
    } else {
        weighted_sum_kernel<float><<<blocks, BLOCK_SIZE>>>(
            a.data_ptr<float>(),
            b.data_ptr<float>(),
            out.data_ptr<float>(),
            w1, w2, n
        );
    }

    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("weighted_sum", &weighted_sum, "Weighted sum out = a*w1 + b*w2 (CUDA)");
}
