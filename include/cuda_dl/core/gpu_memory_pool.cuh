#pragma once

#include <cuda_dl/core/cuda_error.cuh>

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace cuda_dl::core {

struct MemoryPoolStats {
    std::size_t active_bytes{0};
    std::size_t peak_bytes{0};
    std::size_t reserved_bytes{0};
    std::size_t num_allocations{0};
    std::size_t num_frees{0};
};

class GpuMemoryPool {
public:
    explicit GpuMemoryPool(const int device_id = 0)
        : device_id_(device_id)
    {
        int supported = 0;
        CUDADL_CUDA_CHECK(cudaDeviceGetAttribute(&supported, cudaDevAttrMemoryPoolsSupported, device_id_));
        if (!supported) {
            throw std::runtime_error("CUDA Memory Pools (cudaMallocAsync) are not supported on this GPU device");
        }

        CUDADL_CUDA_CHECK(cudaDeviceGetDefaultMemPool(&pool_, device_id_));

        // Set memory release threshold to UINT64_MAX so memory stays cached in the pool for fast reuse
        std::uint64_t threshold = UINT64_MAX;
        CUDADL_CUDA_CHECK(cudaMemPoolSetAttribute(pool_, cudaMemPoolAttrReleaseThreshold, &threshold));
    }

    ~GpuMemoryPool() noexcept = default;

    GpuMemoryPool(const GpuMemoryPool&) = delete;
    GpuMemoryPool& operator=(const GpuMemoryPool&) = delete;
    GpuMemoryPool(GpuMemoryPool&&) = delete;
    GpuMemoryPool& operator=(GpuMemoryPool&&) = delete;

    static GpuMemoryPool& instance()
    {
        static GpuMemoryPool pool_instance(0);
        return pool_instance;
    }

    void* allocate(const std::size_t bytes, const cudaStream_t stream = nullptr)
    {
        if (bytes == 0) {
            return nullptr;
        }

        void* ptr = nullptr;
        CUDADL_CUDA_CHECK(cudaMallocAsync(&ptr, bytes, stream));

        {
            std::lock_guard<std::mutex> lock(mutex_);
            active_bytes_ += bytes;
            num_allocations_++;
            if (active_bytes_ > peak_bytes_) {
                peak_bytes_ = active_bytes_;
            }
        }

        return ptr;
    }

    void deallocate(void* ptr, const std::size_t bytes, const cudaStream_t stream = nullptr)
    {
        if (ptr == nullptr) {
            return;
        }

        CUDADL_CUDA_CHECK(cudaFreeAsync(ptr, stream));

        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (active_bytes_ >= bytes) {
                active_bytes_ -= bytes;
            } else {
                active_bytes_ = 0;
            }
            num_frees_++;
        }
    }

    MemoryPoolStats get_stats() const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        MemoryPoolStats stats;
        stats.active_bytes = active_bytes_;
        stats.peak_bytes = peak_bytes_;
        stats.num_allocations = num_allocations_;
        stats.num_frees = num_frees_;

        std::size_t reserved = 0;
        if (cudaMemPoolGetAttribute(pool_, cudaMemPoolAttrReservedMemCurrent, &reserved) == cudaSuccess) {
            stats.reserved_bytes = reserved;
        }

        return stats;
    }

    void reset_stats()
    {
        std::lock_guard<std::mutex> lock(mutex_);
        active_bytes_ = 0;
        peak_bytes_ = 0;
        num_allocations_ = 0;
        num_frees_ = 0;
    }

    void trim(const std::size_t min_bytes_to_keep = 0)
    {
        CUDADL_CUDA_CHECK(cudaMemPoolTrimTo(pool_, min_bytes_to_keep));
    }

    cudaMemPool_t get_mempool() const noexcept
    {
        return pool_;
    }

private:
    int device_id_{0};
    cudaMemPool_t pool_{nullptr};

    mutable std::mutex mutex_;
    std::size_t active_bytes_{0};
    std::size_t peak_bytes_{0};
    std::size_t num_allocations_{0};
    std::size_t num_frees_{0};
};

} // namespace cuda_dl::core
