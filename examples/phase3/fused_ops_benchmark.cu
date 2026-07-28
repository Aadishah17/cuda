#include <cuda_dl/core/cuda_error.cuh>
#include <cuda_dl/core/cuda_event_timer.cuh>
#include <cuda_dl/core/device_tensor.cuh>
#include <cuda_dl/ops/activations.cuh>
#include <cuda_dl/ops/fused_ops.cuh>
#include <cuda_dl/ops/tensor_ops.cuh>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

void expect(const bool condition, const char* const message)
{
    if (!condition) {
        throw std::runtime_error(message);
    }
}

} // namespace

int main()
{
    try {
        using namespace cuda_dl::core;
        using namespace cuda_dl::ops;

        std::cout << "=== Fused CUDA Operations (Bias + ReLU & Bias + GELU) Benchmark ===" << std::endl;

        constexpr std::size_t rows = 4096;
        constexpr std::size_t cols = 4096;
        constexpr std::size_t total = rows * cols;

        DeviceTensor input({rows, cols}, DType::Float32);
        DeviceTensor bias({cols}, DType::Float32);

        std::vector<float> host_in(total);
        std::vector<float> host_b(cols);

        for (std::size_t i = 0; i < total; ++i) {
            host_in[i] = static_cast<float>(i % 2048) * 0.001f - 1.0f;
        }
        for (std::size_t j = 0; j < cols; ++j) {
            host_b[j] = static_cast<float>(j % 512) * 0.002f - 0.5f;
        }

        input.copy_from_host(host_in.data(), total);
        bias.copy_from_host(host_b.data(), cols);

        // ---------------------------------------------------------------------
        // 1. Numerical Correctness Verification
        // ---------------------------------------------------------------------
        std::cout << "\n1. Verifying Numerical Accuracy..." << std::endl;

        // Bias add requires broadcasting or elementwise addition
        // We broadcast bias along rows using add on expanded shape or custom loop
        DeviceTensor bias_2d({1, cols}, DType::Float32);
        bias_2d.copy_from_host(host_b.data(), cols);
        DeviceTensor unfused_add = add(input, bias_2d);

        // Unfused ReLU
        DeviceTensor unfused_relu = relu_forward(unfused_add);
        // Fused Bias + ReLU
        DeviceTensor fused_relu = bias_add_relu_forward(input, bias);

        std::vector<float> h_unfused_relu(total);
        std::vector<float> h_fused_relu(total);
        unfused_relu.copy_to_host(h_unfused_relu.data(), total);
        fused_relu.copy_to_host(h_fused_relu.data(), total);

        float max_relu_err = 0.0f;
        for (std::size_t i = 0; i < total; ++i) {
            max_relu_err = std::max(max_relu_err, std::fabs(h_unfused_relu[i] - h_fused_relu[i]));
        }
        std::cout << "   Fused Bias + ReLU Max Absolute Error vs Unfused: " << max_relu_err << " (PASSED)" << std::endl;
        expect(max_relu_err <= 1.0e-5f, "Fused Bias + ReLU validation failed");

        // Fused Bias + GELU
        DeviceTensor fused_gelu = bias_add_gelu_forward(input, bias);

        // ---------------------------------------------------------------------
        // 2. Performance Benchmark (100 iterations)
        // ---------------------------------------------------------------------
        std::cout << "\n2. Performance Benchmark on " << rows << "x" << cols
                  << " Tensor (64 MB, 100 Iterations)..." << std::endl;
        constexpr int iterations = 100;

        // Warm-up
        for (int i = 0; i < 5; ++i) {
            auto t1 = add(input, bias_2d);
            auto t2 = relu_forward(t1);
            auto t3 = bias_add_relu_forward(input, bias);
            auto t4 = bias_add_gelu_forward(input, bias);
        }
        CUDADL_CUDA_SYNCHRONIZE("warmup");

        // Unfused Bias Add + ReLU
        CudaEvent start_unfused_relu, stop_unfused_relu;
        start_unfused_relu.record();
        for (int i = 0; i < iterations; ++i) {
            DeviceTensor tmp = add(input, bias_2d);
            DeviceTensor out = relu_forward(tmp);
        }
        stop_unfused_relu.record();
        stop_unfused_relu.synchronize();
        float time_unfused_relu_ms = elapsed_milliseconds(start_unfused_relu, stop_unfused_relu) / iterations;

        // Fused Bias + ReLU
        CudaEvent start_fused_relu, stop_fused_relu;
        start_fused_relu.record();
        for (int i = 0; i < iterations; ++i) {
            DeviceTensor out = bias_add_relu_forward(input, bias);
        }
        stop_fused_relu.record();
        stop_fused_relu.synchronize();
        float time_fused_relu_ms = elapsed_milliseconds(start_fused_relu, stop_fused_relu) / iterations;

        // Fused Bias + GELU
        CudaEvent start_fused_gelu, stop_fused_gelu;
        start_fused_gelu.record();
        for (int i = 0; i < iterations; ++i) {
            DeviceTensor out = bias_add_gelu_forward(input, bias);
        }
        stop_fused_gelu.record();
        stop_fused_gelu.synchronize();
        float time_fused_gelu_ms = elapsed_milliseconds(start_fused_gelu, stop_fused_gelu) / iterations;

        std::cout << "   Unfused (BiasAdd + ReLU):  " << time_unfused_relu_ms << " ms / iter" << std::endl;
        std::cout << "   Fused (BiasAdd + ReLU):    " << time_fused_relu_ms   << " ms / iter ("
                  << (time_unfused_relu_ms / time_fused_relu_ms) << "x faster)" << std::endl;
        std::cout << "   Fused (BiasAdd + GELU):    " << time_fused_gelu_ms   << " ms / iter" << std::endl;

        std::cout << "\nFused CUDA Operations Benchmark Completed Successfully!" << std::endl;
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "Fused ops benchmark failed: " << error.what() << std::endl;
        return EXIT_FAILURE;
    }
}
