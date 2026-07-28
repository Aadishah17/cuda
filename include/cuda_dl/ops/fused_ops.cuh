#pragma once

#include <cuda_dl/core/cuda_error.cuh>
#include <cuda_dl/core/device_tensor.cuh>
#include <cuda_dl/core/launch_config.cuh>

#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace cuda_dl::ops {
namespace detail {

// --- Fused Bias + ReLU Kernels ---

static __global__ void bias_add_relu_forward_kernel(
    const float* const input,
    const float* const bias,
    float* const output,
    const std::size_t rows,
    const std::size_t cols)
{
    const std::size_t index = (blockIdx.x * blockDim.x) + threadIdx.x;
    const std::size_t total = rows * cols;
    if (index >= total) {
        return;
    }

    const std::size_t col = index % cols;
    const float val = input[index] + bias[col];
    output[index] = val > 0.0f ? val : 0.0f;
}

static __global__ void bias_add_relu_backward_kernel(
    const float* const input,
    const float* const bias,
    const float* const upstream_grad,
    float* const d_input,
    const std::size_t rows,
    const std::size_t cols)
{
    const std::size_t index = (blockIdx.x * blockDim.x) + threadIdx.x;
    const std::size_t total = rows * cols;
    if (index >= total) {
        return;
    }

    const std::size_t col = index % cols;
    const float val = input[index] + bias[col];
    d_input[index] = val > 0.0f ? upstream_grad[index] : 0.0f;
}

// --- Fused Bias + GELU Kernels ---

static __global__ void bias_add_gelu_forward_kernel(
    const float* const input,
    const float* const bias,
    float* const output,
    const std::size_t rows,
    const std::size_t cols)
{
    const std::size_t index = (blockIdx.x * blockDim.x) + threadIdx.x;
    const std::size_t total = rows * cols;
    if (index >= total) {
        return;
    }

    const std::size_t col = index % cols;
    const float x = input[index] + bias[col];
    constexpr float kSqrt2OverPi = 0.7978845608f;
    const float inner = kSqrt2OverPi * (x + 0.044715f * x * x * x);
    output[index] = 0.5f * x * (1.0f + tanhf(inner));
}

static __global__ void bias_add_gelu_backward_kernel(
    const float* const input,
    const float* const bias,
    const float* const upstream_grad,
    float* const d_input,
    const std::size_t rows,
    const std::size_t cols)
{
    const std::size_t index = (blockIdx.x * blockDim.x) + threadIdx.x;
    const std::size_t total = rows * cols;
    if (index >= total) {
        return;
    }

    const std::size_t col = index % cols;
    const float x = input[index] + bias[col];
    constexpr float kSqrt2OverPi = 0.7978845608f;
    const float cube = x * x * x;
    const float inner = kSqrt2OverPi * (x + 0.044715f * cube);
    const float tanh_val = tanhf(inner);
    const float sech2 = 1.0f - (tanh_val * tanh_val);
    const float d_inner = kSqrt2OverPi * (1.0f + 3.0f * 0.044715f * x * x);
    const float d_gelu = 0.5f * (1.0f + tanh_val) + 0.5f * x * sech2 * d_inner;

    d_input[index] = upstream_grad[index] * d_gelu;
}

} // namespace detail

// --- High-level Wrapper Functions ---

inline cuda_dl::core::DeviceTensor bias_add_relu_forward(
    const cuda_dl::core::DeviceTensor& input,
    const cuda_dl::core::DeviceTensor& bias,
    cudaStream_t stream = nullptr)
{
    if (input.shape().rank() != 2) {
        throw std::invalid_argument("bias_add_relu_forward requires a 2D input tensor [rows, cols]");
    }
    const std::size_t rows = input.shape().dimension(0);
    const std::size_t cols = input.shape().dimension(1);

    if (bias.element_count() != cols) {
        throw std::invalid_argument("bias length must match columns of input tensor");
    }

    cuda_dl::core::DeviceTensor output(input.shape(), input.dtype(), stream, true);
    const std::size_t total = rows * cols;
    if (total == 0) {
        return output;
    }

    const cuda_dl::core::LaunchConfig1D launch = cuda_dl::core::make_1d_launch_config(total);
    detail::bias_add_relu_forward_kernel<<<launch.blocks_per_grid, launch.threads_per_block, 0, stream>>>(
        input.data(),
        bias.data(),
        output.data(),
        rows,
        cols);

    CUDADL_CUDA_CHECK_LAST_KERNEL("bias_add_relu_forward_kernel");
    return output;
}

inline cuda_dl::core::DeviceTensor bias_add_relu_backward(
    const cuda_dl::core::DeviceTensor& input,
    const cuda_dl::core::DeviceTensor& bias,
    const cuda_dl::core::DeviceTensor& upstream_grad,
    cudaStream_t stream = nullptr)
{
    if (input.shape().rank() != 2) {
        throw std::invalid_argument("bias_add_relu_backward requires a 2D input tensor [rows, cols]");
    }
    const std::size_t rows = input.shape().dimension(0);
    const std::size_t cols = input.shape().dimension(1);

    cuda_dl::core::DeviceTensor d_input(input.shape(), input.dtype(), stream, true);
    const std::size_t total = rows * cols;
    if (total == 0) {
        return d_input;
    }

    const cuda_dl::core::LaunchConfig1D launch = cuda_dl::core::make_1d_launch_config(total);
    detail::bias_add_relu_backward_kernel<<<launch.blocks_per_grid, launch.threads_per_block, 0, stream>>>(
        input.data(),
        bias.data(),
        upstream_grad.data(),
        d_input.data(),
        rows,
        cols);

    CUDADL_CUDA_CHECK_LAST_KERNEL("bias_add_relu_backward_kernel");
    return d_input;
}

inline cuda_dl::core::DeviceTensor bias_add_gelu_forward(
    const cuda_dl::core::DeviceTensor& input,
    const cuda_dl::core::DeviceTensor& bias,
    cudaStream_t stream = nullptr)
{
    if (input.shape().rank() != 2) {
        throw std::invalid_argument("bias_add_gelu_forward requires a 2D input tensor [rows, cols]");
    }
    const std::size_t rows = input.shape().dimension(0);
    const std::size_t cols = input.shape().dimension(1);

    if (bias.element_count() != cols) {
        throw std::invalid_argument("bias length must match columns of input tensor");
    }

    cuda_dl::core::DeviceTensor output(input.shape(), input.dtype(), stream, true);
    const std::size_t total = rows * cols;
    if (total == 0) {
        return output;
    }

    const cuda_dl::core::LaunchConfig1D launch = cuda_dl::core::make_1d_launch_config(total);
    detail::bias_add_gelu_forward_kernel<<<launch.blocks_per_grid, launch.threads_per_block, 0, stream>>>(
        input.data(),
        bias.data(),
        output.data(),
        rows,
        cols);

    CUDADL_CUDA_CHECK_LAST_KERNEL("bias_add_gelu_forward_kernel");
    return output;
}

inline cuda_dl::core::DeviceTensor bias_add_gelu_backward(
    const cuda_dl::core::DeviceTensor& input,
    const cuda_dl::core::DeviceTensor& bias,
    const cuda_dl::core::DeviceTensor& upstream_grad,
    cudaStream_t stream = nullptr)
{
    if (input.shape().rank() != 2) {
        throw std::invalid_argument("bias_add_gelu_backward requires a 2D input tensor [rows, cols]");
    }
    const std::size_t rows = input.shape().dimension(0);
    const std::size_t cols = input.shape().dimension(1);

    cuda_dl::core::DeviceTensor d_input(input.shape(), input.dtype(), stream, true);
    const std::size_t total = rows * cols;
    if (total == 0) {
        return d_input;
    }

    const cuda_dl::core::LaunchConfig1D launch = cuda_dl::core::make_1d_launch_config(total);
    detail::bias_add_gelu_backward_kernel<<<launch.blocks_per_grid, launch.threads_per_block, 0, stream>>>(
        input.data(),
        bias.data(),
        upstream_grad.data(),
        d_input.data(),
        rows,
        cols);

    CUDADL_CUDA_CHECK_LAST_KERNEL("bias_add_gelu_backward_kernel");
    return d_input;
}

} // namespace cuda_dl::ops
