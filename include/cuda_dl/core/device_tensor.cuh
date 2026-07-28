#pragma once

#include <cuda_dl/core/device_buffer.cuh>
#include <cuda_dl/core/tensor.hpp>

#include <cstddef>
#include <initializer_list>
#include <stdexcept>
#include <utility>

namespace cuda_dl::core {

class DeviceTensor {
public:
    explicit DeviceTensor(Tensor metadata)
        : metadata_(std::move(metadata))
        , storage_(metadata_.bytes())
    {
    }

    DeviceTensor(TensorShape shape, const DType dtype, cudaStream_t stream = nullptr, const bool use_pool = false)
        : metadata_(std::move(shape), dtype)
        , storage_(metadata_.bytes(), stream, use_pool)
    {
    }

    DeviceTensor(std::initializer_list<std::size_t> dimensions, const DType dtype, cudaStream_t stream = nullptr, const bool use_pool = false)
        : DeviceTensor(TensorShape(dimensions), dtype, stream, use_pool)
    {
    }

    DeviceTensor(const DeviceTensor&) = delete;
    DeviceTensor& operator=(const DeviceTensor&) = delete;

    DeviceTensor(DeviceTensor&&) noexcept = default;
    DeviceTensor& operator=(DeviceTensor&&) noexcept = default;

    const Tensor& metadata() const noexcept
    {
        return metadata_;
    }

    const TensorShape& shape() const noexcept
    {
        return metadata_.shape();
    }

    DType dtype() const noexcept
    {
        return metadata_.dtype();
    }

    std::size_t rank() const noexcept
    {
        return metadata_.rank();
    }

    std::size_t element_count() const noexcept
    {
        return metadata_.element_count();
    }

    std::size_t bytes() const noexcept
    {
        return metadata_.bytes();
    }

    template <typename T>
    T* data() noexcept
    {
        return reinterpret_cast<T*>(storage_.get());
    }

    template <typename T>
    const T* data() const noexcept
    {
        return reinterpret_cast<const T*>(storage_.get());
    }

    float* data() noexcept
    {
        return reinterpret_cast<float*>(storage_.get());
    }

    const float* data() const noexcept
    {
        return reinterpret_cast<const float*>(storage_.get());
    }

    template <typename T = float>
    void copy_from_host(const T* source, const std::size_t element_count)
    {
        if (element_count * sizeof(T) > bytes()) {
            throw std::length_error("copy_from_host exceeds DeviceTensor byte capacity");
        }
        if (element_count > 0 && source == nullptr) {
            throw std::invalid_argument("copy_from_host received null host pointer");
        }
        CUDADL_CUDA_CHECK(cudaMemcpy(storage_.get(), source, element_count * sizeof(T), cudaMemcpyHostToDevice));
    }

    template <typename T = float>
    void copy_from_host_async(const T* source, const std::size_t element_count, cudaStream_t stream)
    {
        if (element_count * sizeof(T) > bytes()) {
            throw std::length_error("copy_from_host_async exceeds DeviceTensor byte capacity");
        }
        if (element_count > 0 && source == nullptr) {
            throw std::invalid_argument("copy_from_host_async received null host pointer");
        }
        CUDADL_CUDA_CHECK(cudaMemcpyAsync(storage_.get(), source, element_count * sizeof(T), cudaMemcpyHostToDevice, stream));
    }

    template <typename T = float>
    void copy_to_host(T* destination, const std::size_t element_count) const
    {
        if (element_count * sizeof(T) > bytes()) {
            throw std::length_error("copy_to_host exceeds DeviceTensor byte capacity");
        }
        if (element_count > 0 && destination == nullptr) {
            throw std::invalid_argument("copy_to_host received null host pointer");
        }
        CUDADL_CUDA_CHECK(cudaMemcpy(destination, storage_.get(), element_count * sizeof(T), cudaMemcpyDeviceToHost));
    }

    template <typename T = float>
    void copy_to_host_async(T* destination, const std::size_t element_count, cudaStream_t stream) const
    {
        if (element_count * sizeof(T) > bytes()) {
            throw std::length_error("copy_to_host_async exceeds DeviceTensor byte capacity");
        }
        if (element_count > 0 && destination == nullptr) {
            throw std::invalid_argument("copy_to_host_async received null host pointer");
        }
        CUDADL_CUDA_CHECK(cudaMemcpyAsync(destination, storage_.get(), element_count * sizeof(T), cudaMemcpyDeviceToHost, stream));
    }

    void zero()
    {
        storage_.zero();
    }

    DeviceTensor clone() const
    {
        DeviceTensor copy(metadata_);
        if (bytes() > 0) {
            CUDADL_CUDA_CHECK(cudaMemcpy(copy.data<void>(), data<void>(), bytes(), cudaMemcpyDeviceToDevice));
        }
        return copy;
    }

    void reshape(TensorShape new_shape)
    {
        if (new_shape.element_count() != metadata_.element_count()) {
            throw std::invalid_argument("DeviceTensor::reshape: element count mismatch");
        }
        metadata_ = Tensor(std::move(new_shape), metadata_.dtype());
    }

private:
    Tensor metadata_;
    DeviceBuffer<std::uint8_t> storage_;
};

} // namespace cuda_dl::core
