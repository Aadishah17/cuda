#include <cuda_dl/core/cuda_error.cuh>
#include <cuda_dl/core/cuda_event_timer.cuh>
#include <cuda_dl/core/device_tensor.cuh>
#include <cuda_dl/core/launch_config.cuh>
#include <cuda_dl/ops/activations.cuh>

#include <chrono>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <vector>

namespace {

__global__ void heavy_math_kernel(
    const float* const input,
    float* const output,
    const std::size_t count)
{
    const std::size_t index = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (index < count) {
        float x = input[index];
        for (int i = 0; i < 20; ++i) {
            x = sinf(x) * cosf(x) + x * 0.99f;
        }
        output[index] = x;
    }
}

} // namespace

int main()
{
    try {
        using namespace cuda_dl::core;

        std::cout << "=== Automatic CUDA Launch Configuration & Occupancy API Demo ===" << std::endl;

        constexpr std::size_t count = 16 * 1024 * 1024; // 16M elements (64 MB)
        DeviceTensor input({count}, DType::Float32);
        DeviceTensor output({count}, DType::Float32);
        input.zero();

        // 1. Query Occupancy Statistics
        std::cout << "\n1. Querying Kernel Occupancy Statistics via CUDA Occupancy API..." << std::endl;
        OccupancyStats stats_default = get_kernel_occupancy_stats(heavy_math_kernel);

        std::cout << "   Optimal Block Size (Threads/Block): " << stats_default.opt_block_size << std::endl;
        std::cout << "   Minimum Grid Size (Blocks for Full GPU Saturation): " << stats_default.min_grid_size << std::endl;
        std::cout << "   Active Blocks per SM: " << stats_default.active_blocks_per_sm << std::endl;
        std::cout << "   Theoretical SM Occupancy: " << std::fixed << std::setprecision(1)
                  << stats_default.occupancy_percentage << "%" << std::endl;

        // 2. Compare Block Size Performance
        std::cout << "\n2. Performance Comparison Across Thread Block Sizes (16M elements, 50 iterations)..." << std::endl;
        const std::vector<int> block_sizes = {32, 64, 128, 256, 512, 1024};
        constexpr int iterations = 50;

        for (const int bs : block_sizes) {
            LaunchConfig1D config = make_1d_launch_config(count, bs);
            OccupancyStats s = get_kernel_occupancy_stats(heavy_math_kernel, bs);

            // Warm-up
            heavy_math_kernel<<<config.blocks_per_grid, config.threads_per_block>>>(
                input.data(), output.data(), count);
            CUDADL_CUDA_SYNCHRONIZE("warmup");

            CudaEvent start, stop;
            start.record();
            for (int i = 0; i < iterations; ++i) {
                heavy_math_kernel<<<config.blocks_per_grid, config.threads_per_block>>>(
                    input.data(), output.data(), count);
            }
            stop.record();
            stop.synchronize();

            float avg_ms = elapsed_milliseconds(start, stop) / iterations;
            bool is_opt = (bs == stats_default.opt_block_size);

            std::cout << "   Block Size: " << std::setw(4) << bs << " threads | Grid: "
                      << std::setw(6) << config.blocks_per_grid << " blocks | SM Occupancy: "
                      << std::setw(5) << std::setprecision(1) << s.occupancy_percentage << "% | Latency: "
                      << std::setw(7) << std::setprecision(3) << avg_ms << " ms"
                      << (is_opt ? " <--- (Occupancy API Recommended)" : "") << std::endl;
        }

        // 3. Optimal Launch Helper Demo
        std::cout << "\n3. Testing make_optimal_1d_launch_config..." << std::endl;
        LaunchConfig1D opt_config = make_optimal_1d_launch_config(heavy_math_kernel, count);
        std::cout << "   Auto Configured Grid: " << opt_config.blocks_per_grid
                  << " blocks x " << opt_config.threads_per_block << " threads" << std::endl;

        heavy_math_kernel<<<opt_config.blocks_per_grid, opt_config.threads_per_block>>>(
            input.data(), output.data(), count);
        CUDADL_CUDA_SYNCHRONIZE("optimal kernel launch");
        std::cout << "   Kernel executed successfully with automatic occupancy-based configuration! (PASSED)" << std::endl;

        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "Occupancy launch demo failed: " << error.what() << std::endl;
        return EXIT_FAILURE;
    }
}
