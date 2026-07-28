#pragma once

#include <cuda_dl/core/cuda_error.cuh>
#include <cuda_dl/core/device_tensor.cuh>
#include <cuda_dl/core/launch_config.cuh>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <mma.h>

#include <cstddef>
#include <stdexcept>
#include <type_traits>

namespace cuda_dl::ops {

enum class MatMulImpl {
    Naive,
    SharedMemory,
    WMMA
};

namespace detail {

// WMMA fragment dimensions
constexpr int WMMA_M = 16;
constexpr int WMMA_N = 16;
constexpr int WMMA_K = 16;

// Block layout for WMMA GEMM: 4 warps along M, 4 warps along N -> 16 warps total (512 threads)
constexpr int WARPS_M = 4;
constexpr int WARPS_N = 4;
constexpr int BLOCK_M = WARPS_M * WMMA_M; // 64
constexpr int BLOCK_N = WARPS_N * WMMA_N; // 64
constexpr int CHUNK_K = WMMA_K;            // 16

template <typename WmmaT, typename InputT>
__device__ __forceinline__ WmmaT convert_to_wmma(InputT val)
{
    if constexpr (std::is_same_v<InputT, WmmaT>) {
        return val;
    } else if constexpr (std::is_same_v<InputT, float> && std::is_same_v<WmmaT, __half>) {
        return __float2half(val);
    } else if constexpr (std::is_same_v<InputT, float> && std::is_same_v<WmmaT, __nv_bfloat16>) {
        return __float2bfloat16(val);
    } else if constexpr (std::is_same_v<InputT, __half> && std::is_same_v<WmmaT, __nv_bfloat16>) {
        return __float2bfloat16(__half2float(val));
    } else if constexpr (std::is_same_v<InputT, __nv_bfloat16> && std::is_same_v<WmmaT, __half>) {
        return __float2half(__bfloat162float(val));
    } else {
        return static_cast<WmmaT>(val);
    }
}

template <typename OutputT>
__device__ __forceinline__ OutputT convert_from_float(float val)
{
    if constexpr (std::is_same_v<OutputT, float>) {
        return val;
    } else if constexpr (std::is_same_v<OutputT, __half>) {
        return __float2half(val);
    } else if constexpr (std::is_same_v<OutputT, __nv_bfloat16>) {
        return __float2bfloat16(val);
    } else {
        return static_cast<OutputT>(val);
    }
}

// Production-grade Tensor Core WMMA GEMM kernel supporting FP16 and BF16 fragments with FP32 accumulation.
template <bool TransLHS, bool TransRHS, typename WmmaT, typename InputT, typename OutputT>
static __global__ void wmma_gemm_kernel(
    const InputT* const __restrict__ lhs,
    const InputT* const __restrict__ rhs,
    OutputT* const __restrict__ output,
    const std::size_t M,
    const std::size_t K,
    const std::size_t N)
{
    using namespace nvcuda;

    // Shared memory tiles for cooperative loading and zero padding
    __shared__ WmmaT sh_a[BLOCK_M][CHUNK_K + 8]; // padded to prevent bank conflicts
    __shared__ WmmaT sh_b[CHUNK_K][BLOCK_N + 8];
    __shared__ float sh_c[BLOCK_M][BLOCK_N];

    const int tid = (threadIdx.y * blockDim.x) + threadIdx.x;
    const int total_threads = blockDim.x * blockDim.y;

    const int warp_id = tid / 32;
    const int warp_row = warp_id / WARPS_N;
    const int warp_col = warp_id % WARPS_N;

    const std::size_t block_row = blockIdx.y * BLOCK_M;
    const std::size_t block_col = blockIdx.x * BLOCK_N;

    // Initialize accumulator fragment
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    for (std::size_t k_start = 0; k_start < K; k_start += CHUNK_K) {
        // Cooperatively load LHS tile into sh_a
        for (int i = tid; i < BLOCK_M * CHUNK_K; i += total_threads) {
            const int r = i / CHUNK_K;
            const int c = i % CHUNK_K;
            const std::size_t global_r = block_row + r;
            const std::size_t global_c = k_start + c;

            if (global_r < M && global_c < K) {
                const std::size_t lhs_idx = TransLHS ? ((global_c * M) + global_r) : ((global_r * K) + global_c);
                sh_a[r][c] = convert_to_wmma<WmmaT>(lhs[lhs_idx]);
            } else {
                sh_a[r][c] = convert_to_wmma<WmmaT>(0.0f);
            }
        }

        // Cooperatively load RHS tile into sh_b
        for (int i = tid; i < CHUNK_K * BLOCK_N; i += total_threads) {
            const int r = i / BLOCK_N;
            const int c = i % BLOCK_N;
            const std::size_t global_r = k_start + r;
            const std::size_t global_c = block_col + c;

            if (global_r < K && global_c < N) {
                const std::size_t rhs_idx = TransRHS ? ((global_c * K) + global_r) : ((global_r * N) + global_c);
                sh_b[r][c] = convert_to_wmma<WmmaT>(rhs[rhs_idx]);
            } else {
                sh_b[r][c] = convert_to_wmma<WmmaT>(0.0f);
            }
        }

        __syncthreads();

        // Load fragments from shared memory and run WMMA MMA instruction
        wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, WmmaT, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, WmmaT, wmma::row_major> b_frag;

        wmma::load_matrix_sync(a_frag, &sh_a[warp_row * WMMA_M][0], CHUNK_K + 8);
        wmma::load_matrix_sync(b_frag, &sh_b[0][warp_col * WMMA_N], BLOCK_N + 8);

        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);

        __syncthreads();
    }

    // Store accumulator fragment into sh_c
    wmma::store_matrix_sync(&sh_c[warp_row * WMMA_M][warp_col * WMMA_N], c_frag, BLOCK_N, wmma::mem_row_major);

    __syncthreads();

    // Cooperatively write sh_c to global output matrix with boundary checks
    for (int i = tid; i < BLOCK_M * BLOCK_N; i += total_threads) {
        const int r = i / BLOCK_N;
        const int c = i % BLOCK_N;
        const std::size_t global_r = block_row + r;
        const std::size_t global_c = block_col + c;

        if (global_r < M && global_c < N) {
            output[(global_r * N) + global_c] = convert_from_float<OutputT>(sh_c[r][c]);
        }
    }
}

template <bool TransLHS, bool TransRHS, typename WmmaT = __half, typename InputT, typename OutputT>
inline void launch_wmma_gemm(
    const InputT* lhs,
    const InputT* rhs,
    OutputT* output,
    const std::size_t M,
    const std::size_t K,
    const std::size_t N,
    cudaStream_t stream = nullptr)
{
    const dim3 threads(32, WARPS_M * WARPS_N);
    const dim3 blocks(
        static_cast<unsigned int>((N + BLOCK_N - 1) / BLOCK_N),
        static_cast<unsigned int>((M + BLOCK_M - 1) / BLOCK_M)
    );

    wmma_gemm_kernel<TransLHS, TransRHS, WmmaT, InputT, OutputT><<<blocks, threads, 0, stream>>>(
        lhs, rhs, output, M, K, N);
}

} // namespace detail
} // namespace cuda_dl::ops
