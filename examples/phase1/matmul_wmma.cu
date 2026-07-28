#include "cuda_example_utils.cuh"

#include <cuda_dl/core/cuda_error.cuh>
#include <cuda_dl/core/device_buffer.cuh>
#include <cuda_dl/ops/wmma_gemm.cuh>
#include <cuda_dl/ops/linear.cuh>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace {

void compute_cpu_reference(
    const std::vector<float>& a,
    const std::vector<float>& b,
    std::vector<float>& c,
    const int rows_a,
    const int columns_b,
    const int shared_dimension)
{
    for (int row = 0; row < rows_a; ++row) {
        for (int column = 0; column < columns_b; ++column) {
            float sum = 0.0F;
            for (int k = 0; k < shared_dimension; ++k) {
                sum += a[(row * shared_dimension) + k] * b[(k * columns_b) + column];
            }
            c[(row * columns_b) + column] = sum;
        }
    }
}

} // namespace

int main()
{
    try {
        namespace example = cuda_dl::examples;
        namespace ops = cuda_dl::ops;

        constexpr int rows_a = 128;
        constexpr int shared_dimension = 64;
        constexpr int columns_b = 256;
        constexpr int elements_a = rows_a * shared_dimension;
        constexpr int elements_b = shared_dimension * columns_b;
        constexpr int elements_c = rows_a * columns_b;
        constexpr float tolerance = 1.0e-2F; // FP16 precision tolerance

        std::vector<float> host_a(elements_a);
        std::vector<float> host_b(elements_b);
        std::vector<float> host_c(elements_c, 0.0F);
        std::vector<float> reference_c(elements_c, 0.0F);

        for (int i = 0; i < elements_a; ++i) {
            host_a[static_cast<std::size_t>(i)] =
                static_cast<float>((i % 17) - 8) * 0.125F;
        }

        for (int i = 0; i < elements_b; ++i) {
            host_b[static_cast<std::size_t>(i)] =
                static_cast<float>((i % 13) - 6) * 0.0625F;
        }

        compute_cpu_reference(
            host_a,
            host_b,
            reference_c,
            rows_a,
            columns_b,
            shared_dimension);

        example::DeviceBuffer<float> device_a(host_a.size());
        example::DeviceBuffer<float> device_b(host_b.size());
        example::DeviceBuffer<float> device_c(host_c.size());

        device_a.copy_from_host(host_a.data(), host_a.size());
        device_b.copy_from_host(host_b.data(), host_b.size());

        std::cout << "Launching nvcuda::wmma Tensor Core GEMM for C[" << rows_a << ", "
                  << columns_b << "] = A[" << rows_a << ", "
                  << shared_dimension << "] * B[" << shared_dimension << ", "
                  << columns_b << "] with FP16 inputs and FP32 accumulation.\n";

        ops::detail::launch_wmma_gemm<false, false>(
            device_a.get(),
            device_b.get(),
            device_c.get(),
            rows_a,
            shared_dimension,
            columns_b);

        CUDADL_CUDA_CHECK_LAST_KERNEL("launch_wmma_gemm launch");
        CUDADL_CUDA_SYNCHRONIZE("launch_wmma_gemm execution");

        device_c.copy_to_host(host_c.data(), host_c.size());

        float max_absolute_error = 0.0F;
        int mismatch_count = 0;
        std::size_t first_mismatch = host_c.size();

        for (std::size_t i = 0; i < host_c.size(); ++i) {
            const float absolute_error = std::fabs(host_c[i] - reference_c[i]);
            max_absolute_error = std::max(max_absolute_error, absolute_error);

            if (absolute_error > tolerance) {
                if (mismatch_count == 0) {
                    first_mismatch = i;
                }
                ++mismatch_count;
            }
        }

        if (mismatch_count != 0) {
            const int row =
                static_cast<int>(first_mismatch / static_cast<std::size_t>(columns_b));
            const int column =
                static_cast<int>(first_mismatch % static_cast<std::size_t>(columns_b));

            std::cerr << "WMMA Verification failed with " << mismatch_count
                      << " mismatches. First mismatch at (" << row << ", "
                      << column << "): expected " << reference_c[first_mismatch]
                      << ", got " << host_c[first_mismatch] << '\n';
            return EXIT_FAILURE;
        }

        const std::size_t sample_index =
            (42U * static_cast<std::size_t>(columns_b)) + 17U;
        std::cout << "Verified Tensor Core WMMA matrix multiplication. Max absolute error: "
                  << max_absolute_error << '\n';
        std::cout << "Sample: c[0,0]=" << host_c[0]
                  << ", c[42,17]=" << host_c[sample_index]
                  << ", c[last,last]=" << host_c.back() << '\n';

        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
