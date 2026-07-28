#pragma once

#include <cuda_dl/core/cuda_error.cuh>
#include <cuda_dl/core/cuda_event_timer.cuh>

#include <cuda_runtime.h>

#include <utility>

namespace cuda_dl::core {

class CudaStream {
public:
    explicit CudaStream(const unsigned int flags = cudaStreamNonBlocking)
    {
        CUDADL_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, flags));
    }

    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;

    CudaStream(CudaStream&& other) noexcept
        : stream_(std::exchange(other.stream_, nullptr))
    {
    }

    CudaStream& operator=(CudaStream&& other) noexcept
    {
        if (this != &other) {
            release();
            stream_ = std::exchange(other.stream_, nullptr);
        }

        return *this;
    }

    ~CudaStream() noexcept
    {
        release();
    }

    cudaStream_t get() const noexcept
    {
        return stream_;
    }

    operator cudaStream_t() const noexcept
    {
        return stream_;
    }

    void synchronize() const
    {
        CUDADL_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    void wait_event(const CudaEvent& event, const unsigned int flags = 0) const
    {
        CUDADL_CUDA_CHECK(cudaStreamWaitEvent(stream_, event.get(), flags));
    }

    bool query() const noexcept
    {
        const cudaError_t status = cudaStreamQuery(stream_);
        return status == cudaSuccess;
    }

private:
    void release() noexcept
    {
        if (stream_ != nullptr) {
            static_cast<void>(cudaStreamDestroy(stream_));
            stream_ = nullptr;
        }
    }

    cudaStream_t stream_{nullptr};
};

} // namespace cuda_dl::core
