#pragma once

#include <cuda_dl/core/cuda_error.cuh>
#include <cuda_dl/core/device_tensor.cuh>

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

#define CUDADL_CUBLAS_CHECK(call)                                                         \
    do {                                                                                  \
        const cublasStatus_t status = (call);                                             \
        if (status != CUBLAS_STATUS_SUCCESS) {                                            \
            throw std::runtime_error("cuBLAS Error at " __FILE__ ":" +                   \
                                     std::to_string(__LINE__) + " - status code " +       \
                                     std::to_string(static_cast<int>(status)));           \
        }                                                                                 \
    } while (false)

namespace cuda_dl::core {

class CublasHandle {
public:
    CublasHandle()
    {
        CUDADL_CUBLAS_CHECK(cublasCreate(&handle_));
    }

    ~CublasHandle() noexcept
    {
        release();
    }

    CublasHandle(const CublasHandle&) = delete;
    CublasHandle& operator=(const CublasHandle&) = delete;

    CublasHandle(CublasHandle&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr))
    {
    }

    CublasHandle& operator=(CublasHandle&& other) noexcept
    {
        if (this != &other) {
            release();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    cublasHandle_t get() const noexcept
    {
        return handle_;
    }

    operator cublasHandle_t() const noexcept
    {
        return handle_;
    }

    void set_stream(cudaStream_t stream) const
    {
        CUDADL_CUBLAS_CHECK(cublasSetStream(handle_, stream));
    }

private:
    void release() noexcept
    {
        if (handle_ != nullptr) {
            static_cast<void>(cublasDestroy(handle_));
            handle_ = nullptr;
        }
    }

    cublasHandle_t handle_{nullptr};
};

inline DeviceTensor cublas_sgemm(
    const CublasHandle& handle,
    const DeviceTensor& A,
    const DeviceTensor& B,
    cudaStream_t stream = nullptr)
{
    if (A.shape().rank() != 2 || B.shape().rank() != 2) {
        throw std::invalid_argument("cublas_sgemm requires 2D matrix inputs");
    }

    const std::size_t M = A.shape().dimension(0);
    const std::size_t K = A.shape().dimension(1);
    const std::size_t K_B = B.shape().dimension(0);
    const std::size_t N = B.shape().dimension(1);

    if (K != K_B) {
        throw std::invalid_argument("Matrix dimension mismatch in cublas_sgemm");
    }

    if (stream != nullptr) {
        handle.set_stream(stream);
    }

    DeviceTensor C({M, N}, DType::Float32);

    const float alpha = 1.0f;
    const float beta = 0.0f;

    // Row-Major SGEMM via Column-Major cuBLAS: C^T = B^T * A^T
    CUDADL_CUBLAS_CHECK(cublasSgemm(
        handle.get(),
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        static_cast<int>(N),
        static_cast<int>(M),
        static_cast<int>(K),
        &alpha,
        B.data<float>(),
        static_cast<int>(N),
        A.data<float>(),
        static_cast<int>(K),
        &beta,
        C.data<float>(),
        static_cast<int>(N)));

    return C;
}

} // namespace cuda_dl::core
