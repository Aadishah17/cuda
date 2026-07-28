#include <cuda_dl/core/cuda_error.cuh>
#include <cuda_dl/core/cuda_event_timer.cuh>
#include <cuda_dl/core/cuda_stream.cuh>
#include <cuda_dl/core/device_buffer.cuh>
#include <cuda_dl/core/gpu_memory_pool.cuh>

#include <chrono>
#include <cstddef>
#include <iostream>
#include <vector>

namespace {

void print_bytes(const std::size_t bytes)
{
    if (bytes >= 1024 * 1024) {
        std::cout << (bytes / (1024.0 * 1024.0)) << " MB";
    } else if (bytes >= 1024) {
        std::cout << (bytes / 1024.0) << " KB";
    } else {
        std::cout << bytes << " B";
    }
}

} // namespace

int main()
{
    try {
        using namespace cuda_dl::core;

        std::cout << "=== Reusable GPU Memory Pool (cudaMallocAsync) Benchmark ===" << std::endl;

        CudaStream stream;
        constexpr int iterations = 1000;
        const std::vector<std::size_t> element_counts = {
            256 * 1024,      // 1 MB
            4 * 1024 * 1024, // 16 MB
            16 * 1024 * 1024 // 64 MB
        };

        for (const std::size_t count : element_counts) {
            const std::size_t buffer_bytes = count * sizeof(float);
            std::cout << "\n--------------------------------------------------" << std::endl;
            std::cout << "Buffer Size: ";
            print_bytes(buffer_bytes);
            std::cout << " (" << iterations << " iterations)" << std::endl;

            // 1. Synchronous cudaMalloc + cudaFree
            CudaEvent start_sync, stop_sync;
            start_sync.record();
            for (int i = 0; i < iterations; ++i) {
                DeviceBuffer<float> buf(count);
                // Touch pointer to ensure driver mapping
                buf.zero();
            }
            stop_sync.record();
            stop_sync.synchronize();
            float time_sync_ms = elapsed_milliseconds(start_sync, stop_sync);
            float us_per_alloc_sync = (time_sync_ms * 1000.0f) / static_cast<float>(iterations);

            // 2. Pooled cudaMallocAsync + cudaFreeAsync
            GpuMemoryPool::instance().reset_stats();
            CudaEvent start_pooled, stop_pooled;
            start_pooled.record(stream);
            for (int i = 0; i < iterations; ++i) {
                DeviceBuffer<float> buf(count, stream, true);
                buf.zero();
            }
            stop_pooled.record(stream);
            stream.synchronize();
            float time_pooled_ms = elapsed_milliseconds(start_pooled, stop_pooled);
            float us_per_alloc_pooled = (time_pooled_ms * 1000.0f) / static_cast<float>(iterations);

            float speedup = time_sync_ms / time_pooled_ms;

            std::cout << "  1. Standard cudaMalloc/cudaFree: " << time_sync_ms << " ms ("
                      << us_per_alloc_sync << " us/alloc)" << std::endl;
            std::cout << "  2. Pooled cudaMallocAsync:       " << time_pooled_ms << " ms ("
                      << us_per_alloc_pooled << " us/alloc)" << std::endl;
            std::cout << "  Allocation Overhead Reduction:   " << speedup << "x faster" << std::endl;

            MemoryPoolStats stats = GpuMemoryPool::instance().get_stats();
            std::cout << "  Pool Statistics:" << std::endl;
            std::cout << "    Active Bytes:    "; print_bytes(stats.active_bytes); std::cout << std::endl;
            std::cout << "    Peak Bytes:      "; print_bytes(stats.peak_bytes); std::cout << std::endl;
            std::cout << "    Reserved Bytes:  "; print_bytes(stats.reserved_bytes); std::cout << std::endl;
            std::cout << "    Total Allocates: " << stats.num_allocations << std::endl;
            std::cout << "    Total Frees:     " << stats.num_frees << std::endl;
        }

        std::cout << "\nMemory Pool Benchmark Completed Successfully!" << std::endl;
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "Memory pool benchmark failed: " << error.what() << std::endl;
        return EXIT_FAILURE;
    }
}
