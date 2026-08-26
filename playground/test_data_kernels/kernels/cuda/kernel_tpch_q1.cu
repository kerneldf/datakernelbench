/*
 * TPC-H Q1: Filter (shipdate <= cutoff), group by (returnflag, linestatus),
 * 6-group aggregates. Generic over float32/float64 (like Triton).
 */

#include <torch/extension.h>
#include <vector>

#define BLOCK_SIZE 1024
#define NUM_GROUPS 6
#define SH_SIZE (NUM_GROUPS * 6)

template<typename scalar_t>
__global__ void tpch_q1_kernel(
    const scalar_t* __restrict__ qty_ptr,
    const scalar_t* __restrict__ price_ptr,
    const scalar_t* __restrict__ disc_ptr,
    const scalar_t* __restrict__ tax_ptr,
    const int64_t* __restrict__ shipdate_ptr,
    const int32_t* __restrict__ gid_ptr,
    int64_t cutoff_raw,
    scalar_t* __restrict__ s_qty_ptr,
    scalar_t* __restrict__ s_bprice_ptr,
    scalar_t* __restrict__ s_dprice_ptr,
    scalar_t* __restrict__ s_charge_ptr,
    scalar_t* __restrict__ s_disc_ptr,
    scalar_t* __restrict__ s_count_ptr,
    int64_t n_elements
) {
    __shared__ scalar_t block_sums[SH_SIZE];

    if (threadIdx.x < SH_SIZE)
        block_sums[threadIdx.x] = scalar_t(0);
    __syncthreads();

    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elements) {
        int64_t sd = shipdate_ptr[idx];
        if (sd <= cutoff_raw) {
            int32_t g = gid_ptr[idx];
            if (g >= 0 && g < NUM_GROUPS) {
                scalar_t q = qty_ptr[idx];
                scalar_t p = price_ptr[idx];
                scalar_t d = disc_ptr[idx];
                scalar_t t = tax_ptr[idx];
                scalar_t disc_price = p * (scalar_t(1) - d);
                scalar_t charge = disc_price * (scalar_t(1) + t);
                int base = g * 6;
                atomicAdd(&block_sums[base + 0], q);
                atomicAdd(&block_sums[base + 1], p);
                atomicAdd(&block_sums[base + 2], disc_price);
                atomicAdd(&block_sums[base + 3], charge);
                atomicAdd(&block_sums[base + 4], d);
                atomicAdd(&block_sums[base + 5], scalar_t(1));
            }
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        for (int g = 0; g < NUM_GROUPS; g++) {
            int base = g * 6;
            atomicAdd(s_qty_ptr + g, block_sums[base + 0]);
            atomicAdd(s_bprice_ptr + g, block_sums[base + 1]);
            atomicAdd(s_dprice_ptr + g, block_sums[base + 2]);
            atomicAdd(s_charge_ptr + g, block_sums[base + 3]);
            atomicAdd(s_disc_ptr + g, block_sums[base + 4]);
            atomicAdd(s_count_ptr + g, block_sums[base + 5]);
        }
    }
}

std::vector<torch::Tensor> tpch_q1(
    torch::Tensor qty,
    torch::Tensor price,
    torch::Tensor disc,
    torch::Tensor tax,
    torch::Tensor shipdate,
    torch::Tensor gid,
    int64_t cutoff_raw
) {
    TORCH_CHECK(qty.sizes() == price.sizes() && qty.sizes() == disc.sizes() && qty.sizes() == tax.sizes());
    TORCH_CHECK(qty.scalar_type() == torch::kFloat32 || qty.scalar_type() == torch::kFloat64);
    TORCH_CHECK(price.scalar_type() == qty.scalar_type() && disc.scalar_type() == qty.scalar_type() && tax.scalar_type() == qty.scalar_type());

    if (!qty.is_cuda()) qty = qty.to(torch::Device(torch::kCUDA, 0));
    if (!price.is_cuda()) price = price.to(torch::Device(torch::kCUDA, 0));
    if (!disc.is_cuda()) disc = disc.to(torch::Device(torch::kCUDA, 0));
    if (!tax.is_cuda()) tax = tax.to(torch::Device(torch::kCUDA, 0));
    if (!shipdate.is_cuda()) shipdate = shipdate.to(torch::Device(torch::kCUDA, 0));
    if (!gid.is_cuda()) gid = gid.to(torch::Device(torch::kCUDA, 0));
    qty = qty.contiguous();
    price = price.contiguous();
    disc = disc.contiguous();
    tax = tax.contiguous();
    shipdate = shipdate.contiguous();
    gid = gid.contiguous();

    int64_t n = qty.numel();
    auto opts = qty.options();
    auto s_qty    = torch::zeros({NUM_GROUPS}, opts);
    auto s_bprice = torch::zeros({NUM_GROUPS}, opts);
    auto s_dprice = torch::zeros({NUM_GROUPS}, opts);
    auto s_charge = torch::zeros({NUM_GROUPS}, opts);
    auto s_disc   = torch::zeros({NUM_GROUPS}, opts);
    auto s_count  = torch::zeros({NUM_GROUPS}, opts);

    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    if (qty.scalar_type() == torch::kFloat64) {
        tpch_q1_kernel<double><<<blocks, BLOCK_SIZE>>>(
            qty.data_ptr<double>(),
            price.data_ptr<double>(),
            disc.data_ptr<double>(),
            tax.data_ptr<double>(),
            shipdate.data_ptr<int64_t>(),
            gid.data_ptr<int32_t>(),
            cutoff_raw,
            s_qty.data_ptr<double>(),
            s_bprice.data_ptr<double>(),
            s_dprice.data_ptr<double>(),
            s_charge.data_ptr<double>(),
            s_disc.data_ptr<double>(),
            s_count.data_ptr<double>(),
            n
        );
    } else {
        tpch_q1_kernel<float><<<blocks, BLOCK_SIZE>>>(
            qty.data_ptr<float>(),
            price.data_ptr<float>(),
            disc.data_ptr<float>(),
            tax.data_ptr<float>(),
            shipdate.data_ptr<int64_t>(),
            gid.data_ptr<int32_t>(),
            cutoff_raw,
            s_qty.data_ptr<float>(),
            s_bprice.data_ptr<float>(),
            s_dprice.data_ptr<float>(),
            s_charge.data_ptr<float>(),
            s_disc.data_ptr<float>(),
            s_count.data_ptr<float>(),
            n
        );
    }

    return {s_qty, s_bprice, s_dprice, s_charge, s_disc, s_count};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("tpch_q1", &tpch_q1, "TPC-H Q1 per-group aggregates (CUDA)");
}
