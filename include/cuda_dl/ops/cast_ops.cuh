#pragma once

#include <cuda_dl/core/cuda_error.cuh>
#include <cuda_dl/core/device_tensor.cuh>
#include <cuda_dl/core/launch_config.cuh>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstddef>
#include <stdexcept>
#include <type_traits>

namespace cuda_dl::ops {
namespace detail {

template <typename DstT, typename SrcT>
__device__ __forceinline__ DstT cast_element(SrcT val)
{
    if constexpr (std::is_same_v<SrcT, DstT>) {
        return val;
    } else if constexpr (std::is_same_v<SrcT, float> && std::is_same_v<DstT, __half>) {
        return __float2half(val);
    } else if constexpr (std::is_same_v<SrcT, __half> && std::is_same_v<DstT, float>) {
        return __half2float(val);
    } else if constexpr (std::is_same_v<SrcT, float> && std::is_same_v<DstT, __nv_bfloat16>) {
        return __float2bfloat16(val);
    } else if constexpr (std::is_same_v<SrcT, __nv_bfloat16> && std::is_same_v<DstT, float>) {
        return __bfloat162float(val);
    } else if constexpr (std::is_same_v<SrcT, __half> && std::is_same_v<DstT, __nv_bfloat16>) {
        return __float2bfloat16(__half2float(val));
    } else if constexpr (std::is_same_v<SrcT, __nv_bfloat16> && std::is_same_v<DstT, __half>) {
        return __float2half(__bfloat162float(val));
    } else {
        return static_cast<DstT>(val);
    }
}

template <typename SrcT, typename DstT>
static __global__ void cast_kernel(
    const SrcT* const input,
    DstT* const output,
    const std::size_t element_count)
{
    const std::size_t idx = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (idx < element_count) {
        output[idx] = cast_element<DstT>(input[idx]);
    }
}

template <typename SrcT, typename DstT>
inline void launch_cast_kernel(
    const SrcT* input,
    DstT* output,
    const std::size_t element_count,
    cudaStream_t stream = nullptr)
{
    const cuda_dl::core::LaunchConfig1D launch = cuda_dl::core::make_1d_launch_config(element_count);
    cast_kernel<SrcT, DstT><<<launch.blocks_per_grid, launch.threads_per_block, 0, stream>>>(
        input, output, element_count);
    CUDADL_CUDA_CHECK_LAST_KERNEL("cast_kernel");
}

} // namespace detail

inline cuda_dl::core::DeviceTensor cast_tensor(
    const cuda_dl::core::DeviceTensor& input,
    const cuda_dl::core::DType target_dtype,
    cudaStream_t stream = nullptr)
{
    using cuda_dl::core::DType;
    if (input.dtype() == target_dtype) {
        return input.clone();
    }

    cuda_dl::core::DeviceTensor output(input.shape(), target_dtype);
    if (output.element_count() == 0) {
        return output;
    }

    const std::size_t n = input.element_count();

    if (input.dtype() == DType::Float32 && target_dtype == DType::Float16) {
        detail::launch_cast_kernel<float, __half>(input.data<float>(), output.data<__half>(), n, stream);
    } else if (input.dtype() == DType::Float32 && target_dtype == DType::BFloat16) {
        detail::launch_cast_kernel<float, __nv_bfloat16>(input.data<float>(), output.data<__nv_bfloat16>(), n, stream);
    } else if (input.dtype() == DType::Float16 && target_dtype == DType::Float32) {
        detail::launch_cast_kernel<__half, float>(input.data<__half>(), output.data<float>(), n, stream);
    } else if (input.dtype() == DType::Float16 && target_dtype == DType::BFloat16) {
        detail::launch_cast_kernel<__half, __nv_bfloat16>(input.data<__half>(), output.data<__nv_bfloat16>(), n, stream);
    } else if (input.dtype() == DType::BFloat16 && target_dtype == DType::Float32) {
        detail::launch_cast_kernel<__nv_bfloat16, float>(input.data<__nv_bfloat16>(), output.data<float>(), n, stream);
    } else if (input.dtype() == DType::BFloat16 && target_dtype == DType::Float16) {
        detail::launch_cast_kernel<__nv_bfloat16, __half>(input.data<__nv_bfloat16>(), output.data<__half>(), n, stream);
    } else {
        throw std::invalid_argument("unsupported tensor casting types");
    }

    return output;
}

} // namespace cuda_dl::ops
