#pragma once

#include <cuda_dl/core/cuda_error.cuh>
#include <cuda_dl/core/gpu_memory_pool.cuh>
#include <cuda_dl/core/host_pinned_buffer.cuh>

#include <cuda_runtime.h>

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace cuda_dl::core {

template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;

    explicit DeviceBuffer(const std::size_t element_count)
        : element_count_(element_count)
        , size_bytes_(checked_size_bytes(element_count))
    {
        if (size_bytes_ == 0) {
            return;
        }

        void* allocation = nullptr;
        CUDADL_CUDA_CHECK(cudaMalloc(&allocation, size_bytes_));
        data_ = static_cast<T*>(allocation);
    }

    DeviceBuffer(const std::size_t element_count, const cudaStream_t stream, const bool use_pool = true)
        : element_count_(element_count)
        , size_bytes_(checked_size_bytes(element_count))
        , stream_(stream)
        , is_pooled_(use_pool)
    {
        if (size_bytes_ == 0) {
            return;
        }

        if (is_pooled_) {
            data_ = static_cast<T*>(GpuMemoryPool::instance().allocate(size_bytes_, stream_));
        } else {
            void* allocation = nullptr;
            CUDADL_CUDA_CHECK(cudaMalloc(&allocation, size_bytes_));
            data_ = static_cast<T*>(allocation);
        }
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept
        : data_(std::exchange(other.data_, nullptr))
        , element_count_(std::exchange(other.element_count_, 0))
        , size_bytes_(std::exchange(other.size_bytes_, 0))
        , stream_(std::exchange(other.stream_, nullptr))
        , is_pooled_(std::exchange(other.is_pooled_, false))
    {
    }

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept
    {
        if (this != &other) {
            release();
            data_ = std::exchange(other.data_, nullptr);
            element_count_ = std::exchange(other.element_count_, 0);
            size_bytes_ = std::exchange(other.size_bytes_, 0);
            stream_ = std::exchange(other.stream_, nullptr);
            is_pooled_ = std::exchange(other.is_pooled_, false);
        }

        return *this;
    }

    ~DeviceBuffer() noexcept
    {
        release();
    }

    T* get() noexcept
    {
        return data_;
    }

    const T* get() const noexcept
    {
        return data_;
    }

    std::size_t size() const noexcept
    {
        return element_count_;
    }

    std::size_t bytes() const noexcept
    {
        return size_bytes_;
    }

    bool empty() const noexcept
    {
        return element_count_ == 0;
    }

    bool is_pooled() const noexcept
    {
        return is_pooled_;
    }

    cudaStream_t stream() const noexcept
    {
        return stream_;
    }

    DeviceBuffer clone() const
    {
        DeviceBuffer copy(element_count_);
        if (size_bytes_ == 0) {
            return copy;
        }

        CUDADL_CUDA_CHECK(cudaMemcpy(copy.data_, data_, size_bytes_, cudaMemcpyDeviceToDevice));
        return copy;
    }

    void copy_from_host(const T* source, const std::size_t element_count)
    {
        validate_copy(source, element_count, "copy_from_host");
        if (element_count == 0) {
            return;
        }

        CUDADL_CUDA_CHECK(cudaMemcpy(data_, source, checked_size_bytes(element_count), cudaMemcpyHostToDevice));
    }

    void copy_from_host_async(const T* source, const std::size_t element_count, cudaStream_t stream)
    {
        validate_copy(source, element_count, "copy_from_host_async");
        if (element_count == 0) {
            return;
        }

        CUDADL_CUDA_CHECK(cudaMemcpyAsync(data_, source, checked_size_bytes(element_count), cudaMemcpyHostToDevice, stream));
    }

    void copy_from_pinned(const HostPinnedBuffer<T>& source)
    {
        copy_from_host(source.get(), source.size());
    }

    void copy_from_pinned_async(const HostPinnedBuffer<T>& source, cudaStream_t stream)
    {
        copy_from_host_async(source.get(), source.size(), stream);
    }

    void copy_to_host(T* destination, const std::size_t element_count) const
    {
        validate_copy(destination, element_count, "copy_to_host");
        if (element_count == 0) {
            return;
        }

        CUDADL_CUDA_CHECK(cudaMemcpy(destination, data_, checked_size_bytes(element_count), cudaMemcpyDeviceToHost));
    }

    void copy_to_host_async(T* destination, const std::size_t element_count, cudaStream_t stream) const
    {
        validate_copy(destination, element_count, "copy_to_host_async");
        if (element_count == 0) {
            return;
        }

        CUDADL_CUDA_CHECK(cudaMemcpyAsync(destination, data_, checked_size_bytes(element_count), cudaMemcpyDeviceToHost, stream));
    }

    void copy_to_pinned(HostPinnedBuffer<T>& destination) const
    {
        copy_to_host(destination.get(), destination.size());
    }

    void copy_to_pinned_async(HostPinnedBuffer<T>& destination, cudaStream_t stream) const
    {
        copy_to_host_async(destination.get(), destination.size(), stream);
    }

    void zero()
    {
        if (size_bytes_ == 0) {
            return;
        }

        // cudaMemset writes bytes in device global memory. It is correct here
        // for bitwise zero initialization, not for arbitrary typed values.
        CUDADL_CUDA_CHECK(cudaMemset(data_, 0, size_bytes_));
    }

private:
    static std::size_t checked_size_bytes(const std::size_t element_count)
    {
        if (element_count > (std::numeric_limits<std::size_t>::max() / sizeof(T))) {
            throw std::length_error("device allocation size overflow");
        }

        return element_count * sizeof(T);
    }

    template <typename Pointer>
    void validate_copy(Pointer pointer, const std::size_t element_count, const char* operation) const
    {
        if (element_count > element_count_) {
            throw std::length_error(std::string(operation) + " exceeds device buffer size");
        }

        if (element_count > 0 && pointer == nullptr) {
            throw std::invalid_argument(std::string(operation) + " received a null host pointer");
        }
    }

    void release() noexcept
    {
        if (data_ != nullptr) {
            if (is_pooled_) {
                GpuMemoryPool::instance().deallocate(data_, size_bytes_, stream_);
            } else {
                static_cast<void>(cudaFree(data_));
            }
            data_ = nullptr;
        }
    }

    T* data_{nullptr};
    std::size_t element_count_{0};
    std::size_t size_bytes_{0};
    cudaStream_t stream_{nullptr};
    bool is_pooled_{false};
};

} // namespace cuda_dl::core
