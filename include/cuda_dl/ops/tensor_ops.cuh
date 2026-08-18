#pragma once

#include <cuda_dl/core/cuda_error.cuh>
#include <cuda_dl/core/device_tensor.cuh>
#include <cuda_dl/core/launch_config.cuh>
#include <cuda_dl/ops/cast_ops.cuh>
#include <cuda_dl/ops/linear.cuh>
#include <cuda_dl/ops/wmma_gemm.cuh>

#include <cstddef>
#include <stdexcept>

namespace cuda_dl::ops {
namespace detail {

constexpr std::size_t kMaxBroadcastRank = 8;

struct BroadcastOperand {
    std::size_t dimensions[kMaxBroadcastRank]{};
    std::size_t strides[kMaxBroadcastRank]{};
};

struct BroadcastConfig {
    std::size_t rank{0};
    std::size_t output_dimensions[kMaxBroadcastRank]{};
    BroadcastOperand lhs{};
    BroadcastOperand rhs{};
};

enum class BinaryOp {
    Add,
    Subtract,
    Multiply,
};

inline BroadcastOperand make_broadcast_operand(
    const cuda_dl::core::TensorShape& input_shape,
    const cuda_dl::core::TensorShape& output_shape)
{
    if (output_shape.rank() > kMaxBroadcastRank) {
        throw std::invalid_argument("broadcast rank exceeds supported maximum");
    }

    BroadcastOperand operand{};
    const std::size_t output_rank = output_shape.rank();
    const std::size_t input_rank = input_shape.rank();

    for (std::size_t output_axis = 0; output_axis < output_rank; ++output_axis) {
        const std::size_t axes_from_end = output_rank - 1 - output_axis;

        if (input_rank <= axes_from_end) {
            operand.dimensions[output_axis] = 1;
            operand.strides[output_axis] = 0;
            continue;
        }

        const std::size_t input_axis = input_rank - 1 - axes_from_end;
        const std::size_t input_dimension = input_shape.dimension(input_axis);
        operand.dimensions[output_axis] = input_dimension;
        operand.strides[output_axis] = input_dimension == 1 ? 0 : input_shape.stride(input_axis);
    }

    return operand;
}

inline BroadcastConfig make_broadcast_config(
    const cuda_dl::core::TensorShape& lhs_shape,
    const cuda_dl::core::TensorShape& rhs_shape,
    const cuda_dl::core::TensorShape& output_shape)
{
    if (output_shape.rank() > kMaxBroadcastRank) {
        throw std::invalid_argument("broadcast rank exceeds supported maximum");
    }

    BroadcastConfig config{};
    config.rank = output_shape.rank();
    for (std::size_t axis = 0; axis < output_shape.rank(); ++axis) {
        config.output_dimensions[axis] = output_shape.dimension(axis);
    }

    config.lhs = make_broadcast_operand(lhs_shape, output_shape);
    config.rhs = make_broadcast_operand(rhs_shape, output_shape);

    return config;
}

__device__ std::size_t broadcast_offset(
    std::size_t output_index,
    const BroadcastOperand& operand,
    const BroadcastConfig& config)
{
    std::size_t offset = 0;

    for (std::size_t axis_from_end = 0; axis_from_end < config.rank; ++axis_from_end) {
        const std::size_t axis = config.rank - 1 - axis_from_end;
        const std::size_t coordinate = output_index % config.output_dimensions[axis];
        output_index /= config.output_dimensions[axis];

        if (operand.dimensions[axis] != 1) {
            offset += coordinate * operand.strides[axis];
        }
    }

    return offset;
}

// Fast-path non-broadcasting elementwise kernel for identical-shaped tensors.
// Avoids costly GPU thread integer division and modulo in coordinate mapping.
template <BinaryOp Operation>
static __global__ void binary_elementwise_kernel(
    const float* lhs,
    const float* rhs,
    float* output,
    const std::size_t element_count)
{
    const std::size_t index = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (index >= element_count) {
        return;
    }

    if constexpr (Operation == BinaryOp::Add) {
        output[index] = lhs[index] + rhs[index];
    } else if constexpr (Operation == BinaryOp::Subtract) {
        output[index] = lhs[index] - rhs[index];
    } else {
        output[index] = lhs[index] * rhs[index];
    }
}

template <BinaryOp Operation>
static __global__ void binary_broadcast_kernel(
    const float* lhs,
    const float* rhs,
    float* output,
    const std::size_t element_count,
    const BroadcastConfig config)
{
    const std::size_t index = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (index >= element_count) {
        return;
    }

    const std::size_t lhs_index = broadcast_offset(index, config.lhs, config);
    const std::size_t rhs_index = broadcast_offset(index, config.rhs, config);

    if constexpr (Operation == BinaryOp::Add) {
        output[index] = lhs[lhs_index] + rhs[rhs_index];
    } else if constexpr (Operation == BinaryOp::Subtract) {
        output[index] = lhs[lhs_index] - rhs[rhs_index];
    } else {
        output[index] = lhs[lhs_index] * rhs[rhs_index];
    }
}

} // namespace detail

template <detail::BinaryOp Operation>
inline cuda_dl::core::DeviceTensor binary_elementwise(
    const cuda_dl::core::DeviceTensor& lhs,
    const cuda_dl::core::DeviceTensor& rhs,
    const char* const kernel_name,
    cudaStream_t stream = nullptr)
{
    using cuda_dl::core::DType;
    if (lhs.dtype() != rhs.dtype()) {
        const DType compute_dtype = cuda_dl::core::promote_dtypes(lhs.dtype(), rhs.dtype());
        const cuda_dl::core::DeviceTensor cast_lhs = cast_tensor(lhs, compute_dtype, stream);
        const cuda_dl::core::DeviceTensor cast_rhs = cast_tensor(rhs, compute_dtype, stream);
        return binary_elementwise<Operation>(cast_lhs, cast_rhs, kernel_name, stream);
    }

    const bool is_same_shape = (lhs.shape().dimensions() == rhs.shape().dimensions());
    const cuda_dl::core::TensorShape output_shape = is_same_shape
        ? lhs.shape()
        : cuda_dl::core::broadcast_shapes(lhs.shape(), rhs.shape());
    const DType dtype = lhs.dtype();

    if (dtype == DType::Float32) {
        cuda_dl::core::DeviceTensor output(output_shape, dtype, stream, true);
        if (output.element_count() == 0) {
            return output;
        }

        const cuda_dl::core::LaunchConfig1D launch = cuda_dl::core::make_1d_launch_config(output.element_count());

        if (is_same_shape) {
            // Fast-path for non-broadcasting elementwise operations on identical shapes:
            // Direct 1D index mapping bypasses host shape broadcasting metadata calculations
            // and GPU thread integer division/modulo.
            detail::binary_elementwise_kernel<Operation><<<launch.blocks_per_grid, launch.threads_per_block, 0, stream>>>(
                lhs.data<float>(),
                rhs.data<float>(),
                output.data<float>(),
                output.element_count());
        } else {
            const detail::BroadcastConfig broadcast = detail::make_broadcast_config(
                lhs.shape(),
                rhs.shape(),
                output.shape());

            detail::binary_broadcast_kernel<Operation><<<launch.blocks_per_grid, launch.threads_per_block, 0, stream>>>(
                lhs.data<float>(),
                rhs.data<float>(),
                output.data<float>(),
                output.element_count(),
                broadcast);
        }

        CUDADL_CUDA_CHECK_LAST_KERNEL(kernel_name);
        return output;
    }

    // For FP16 or BF16 binary elementwise, compute in FP32 and cast to output dtype
    const cuda_dl::core::DeviceTensor fp32_lhs = cast_tensor(lhs, DType::Float32, stream);
    const cuda_dl::core::DeviceTensor fp32_rhs = cast_tensor(rhs, DType::Float32, stream);
    const cuda_dl::core::DeviceTensor fp32_out = binary_elementwise<Operation>(fp32_lhs, fp32_rhs, kernel_name, stream);
    return cast_tensor(fp32_out, dtype, stream);
}

inline cuda_dl::core::DeviceTensor add(
    const cuda_dl::core::DeviceTensor& lhs,
    const cuda_dl::core::DeviceTensor& rhs,
    cudaStream_t stream = nullptr)
{
    return binary_elementwise<detail::BinaryOp::Add>(lhs, rhs, "add_broadcast_kernel", stream);
}

inline cuda_dl::core::DeviceTensor subtract(
    const cuda_dl::core::DeviceTensor& lhs,
    const cuda_dl::core::DeviceTensor& rhs,
    cudaStream_t stream = nullptr)
{
    return binary_elementwise<detail::BinaryOp::Subtract>(lhs, rhs, "subtract_broadcast_kernel", stream);
}

inline cuda_dl::core::DeviceTensor multiply(
    const cuda_dl::core::DeviceTensor& lhs,
    const cuda_dl::core::DeviceTensor& rhs,
    cudaStream_t stream = nullptr)
{
    return binary_elementwise<detail::BinaryOp::Multiply>(lhs, rhs, "multiply_broadcast_kernel", stream);
}

namespace detail {

static __global__ void matmul_naive_kernel(
    const float* lhs,
    const float* rhs,
    float* output,
    const std::size_t rows,
    const std::size_t shared,
    const std::size_t columns)
{
    const std::size_t column = (blockIdx.x * blockDim.x) + threadIdx.x;
    const std::size_t row = (blockIdx.y * blockDim.y) + threadIdx.y;

    if (row >= rows || column >= columns) {
        return;
    }

    float sum = 0.0F;
    for (std::size_t k = 0; k < shared; ++k) {
        sum += lhs[(row * shared) + k] * rhs[(k * columns) + column];
    }

    output[(row * columns) + column] = sum;
}

} // namespace detail

inline cuda_dl::core::DeviceTensor matmul(
    const cuda_dl::core::DeviceTensor& lhs,
    const cuda_dl::core::DeviceTensor& rhs,
    const MatMulImpl impl,
    cudaStream_t stream = nullptr)
{
    return gemm<false, false>(lhs, rhs, impl, stream);
}

inline cuda_dl::core::DeviceTensor matmul(
    const cuda_dl::core::DeviceTensor& lhs,
    const cuda_dl::core::DeviceTensor& rhs,
    cudaStream_t stream = nullptr)
{
    const MatMulImpl default_impl = (lhs.dtype() == cuda_dl::core::DType::Float16 || lhs.dtype() == cuda_dl::core::DType::BFloat16)
        ? MatMulImpl::WMMA
        : MatMulImpl::SharedMemory;
    return matmul(lhs, rhs, default_impl, stream);
}

} // namespace cuda_dl::ops
