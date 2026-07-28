#pragma once

#include <cuda_dl/core/cuda_error.cuh>

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace cuda_dl::core {

struct LaunchConfig1D {
    int blocks_per_grid{0};
    int threads_per_block{0};
};

struct LaunchConfig2D {
    int blocks_x{0};
    int blocks_y{0};
    int threads_x{0};
    int threads_y{0};
};

struct OccupancyStats {
    int opt_block_size{0};
    int min_grid_size{0};
    int active_blocks_per_sm{0};
    float occupancy_percentage{0.0f};
};

inline LaunchConfig1D make_1d_launch_config(
    const std::size_t element_count,
    const int threads_per_block = 256)
{
    if (threads_per_block <= 0) {
        throw std::invalid_argument("threads_per_block must be positive");
    }

    const std::size_t threads = static_cast<std::size_t>(threads_per_block);
    const std::size_t blocks = element_count == 0 ? 0 : 1 + ((element_count - 1) / threads);

    if (blocks > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::overflow_error("1D CUDA launch requires too many blocks");
    }

    return LaunchConfig1D{static_cast<int>(blocks), threads_per_block};
}

inline LaunchConfig2D make_2d_launch_config(
    const std::size_t rows,
    const std::size_t columns,
    const int threads_x = 16,
    const int threads_y = 16)
{
    if (threads_x <= 0 || threads_y <= 0) {
        throw std::invalid_argument("2D launch thread dimensions must be positive");
    }

    const std::size_t block_columns = static_cast<std::size_t>(threads_x);
    const std::size_t block_rows = static_cast<std::size_t>(threads_y);
    const std::size_t blocks_x = columns == 0 ? 0 : 1 + ((columns - 1) / block_columns);
    const std::size_t blocks_y = rows == 0 ? 0 : 1 + ((rows - 1) / block_rows);

    if (blocks_x > static_cast<std::size_t>(std::numeric_limits<int>::max())
        || blocks_y > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::overflow_error("2D CUDA launch requires too many blocks");
    }

    return LaunchConfig2D{
        static_cast<int>(blocks_x),
        static_cast<int>(blocks_y),
        threads_x,
        threads_y};
}

// --- Occupancy API Launch Configuration Helpers ---

template <typename KernelFunc>
inline OccupancyStats get_kernel_occupancy_stats(
    KernelFunc kernel,
    const int target_block_size = 0,
    const std::size_t dynamic_smem_bytes = 0,
    const int device_id = 0)
{
    OccupancyStats stats;

    CUDADL_CUDA_CHECK(cudaOccupancyMaxPotentialBlockSize(
        &stats.min_grid_size,
        &stats.opt_block_size,
        kernel,
        dynamic_smem_bytes,
        0));

    const int test_block_size = (target_block_size > 0) ? target_block_size : stats.opt_block_size;

    CUDADL_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &stats.active_blocks_per_sm,
        kernel,
        test_block_size,
        dynamic_smem_bytes));

    int max_threads_per_sm = 0;
    CUDADL_CUDA_CHECK(cudaDeviceGetAttribute(
        &max_threads_per_sm,
        cudaDevAttrMaxThreadsPerMultiProcessor,
        device_id));

    if (max_threads_per_sm > 0) {
        stats.occupancy_percentage = (static_cast<float>(stats.active_blocks_per_sm * test_block_size) /
                                      static_cast<float>(max_threads_per_sm)) * 100.0f;
    }

    return stats;
}

template <typename KernelFunc>
inline LaunchConfig1D make_optimal_1d_launch_config(
    KernelFunc kernel,
    const std::size_t element_count,
    const std::size_t dynamic_smem_bytes = 0)
{
    int min_grid_size = 0;
    int opt_block_size = 0;

    CUDADL_CUDA_CHECK(cudaOccupancyMaxPotentialBlockSize(
        &min_grid_size,
        &opt_block_size,
        kernel,
        dynamic_smem_bytes,
        0));

    return make_1d_launch_config(element_count, opt_block_size);
}

template <typename KernelFunc>
inline LaunchConfig2D make_optimal_2d_launch_config(
    KernelFunc kernel,
    const std::size_t rows,
    const std::size_t columns,
    const std::size_t dynamic_smem_bytes = 0)
{
    int min_grid_size = 0;
    int opt_block_size = 0;

    CUDADL_CUDA_CHECK(cudaOccupancyMaxPotentialBlockSize(
        &min_grid_size,
        &opt_block_size,
        kernel,
        dynamic_smem_bytes,
        0));

    int threads_x = 32;
    int threads_y = opt_block_size / threads_x;
    if (threads_y <= 0) {
        threads_y = 1;
    }

    return make_2d_launch_config(rows, columns, threads_x, threads_y);
}

} // namespace cuda_dl::core
