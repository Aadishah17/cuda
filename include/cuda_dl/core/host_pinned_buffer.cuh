#pragma once

#include <cuda_dl/core/cuda_error.cuh>

#include <cuda_runtime.h>

#include <cstddef>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace cuda_dl::core {

// HostPinnedBuffer: RAII wrapper around cudaMallocHost and cudaFreeHost
template <typename T>
class HostPinnedBuffer {
public:
    HostPinnedBuffer() = default;

    explicit HostPinnedBuffer(const std::size_t element_count)
        : element_count_(element_count)
        , size_bytes_(checked_size_bytes(element_count))
    {
        if (size_bytes_ == 0) {
            return;
        }

        void* allocation = nullptr;
        CUDADL_CUDA_CHECK(cudaMallocHost(&allocation, size_bytes_));
        data_ = static_cast<T*>(allocation);
    }

    HostPinnedBuffer(const HostPinnedBuffer&) = delete;
    HostPinnedBuffer& operator=(const HostPinnedBuffer&) = delete;

    HostPinnedBuffer(HostPinnedBuffer&& other) noexcept
        : data_(std::exchange(other.data_, nullptr))
        , element_count_(std::exchange(other.element_count_, 0))
        , size_bytes_(std::exchange(other.size_bytes_, 0))
    {
    }

    HostPinnedBuffer& operator=(HostPinnedBuffer&& other) noexcept
    {
        if (this != &other) {
            release();
            data_ = std::exchange(other.data_, nullptr);
            element_count_ = std::exchange(other.element_count_, 0);
            size_bytes_ = std::exchange(other.size_bytes_, 0);
        }
        return *this;
    }

    ~HostPinnedBuffer() noexcept
    {
        release();
    }

    T* get() noexcept { return data_; }
    const T* get() const noexcept { return data_; }
    T* data() noexcept { return data_; }
    const T* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return element_count_; }
    std::size_t bytes() const noexcept { return size_bytes_; }
    bool empty() const noexcept { return element_count_ == 0; }

    void copy_from(const T* source, const std::size_t element_count)
    {
        if (element_count > element_count_) {
            throw std::length_error("copy_from exceeds HostPinnedBuffer capacity");
        }
        if (element_count > 0 && source == nullptr) {
            throw std::invalid_argument("copy_from received a null pointer");
        }
        std::memcpy(data_, source, element_count * sizeof(T));
    }

    void copy_to(T* destination, const std::size_t element_count) const
    {
        if (element_count > element_count_) {
            throw std::length_error("copy_to exceeds HostPinnedBuffer capacity");
        }
        if (element_count > 0 && destination == nullptr) {
            throw std::invalid_argument("copy_to received a null pointer");
        }
        std::memcpy(destination, data_, element_count * sizeof(T));
    }

    void zero()
    {
        if (size_bytes_ > 0 && data_ != nullptr) {
            std::memset(data_, 0, size_bytes_);
        }
    }

private:
    static std::size_t checked_size_bytes(const std::size_t element_count)
    {
        if (element_count > (std::numeric_limits<std::size_t>::max() / sizeof(T))) {
            throw std::length_error("host pinned allocation size overflow");
        }
        return element_count * sizeof(T);
    }

    void release() noexcept
    {
        if (data_ != nullptr) {
            static_cast<void>(cudaFreeHost(data_));
            data_ = nullptr;
        }
    }

    T* data_{nullptr};
    std::size_t element_count_{0};
    std::size_t size_bytes_{0};
};

} // namespace cuda_dl::core
