#include <cuda_dl/core/cublas_wrapper.cuh>
#include <cuda_dl/core/cuda_error.cuh>
#include <cuda_dl/core/cuda_event_timer.cuh>
#include <cuda_dl/core/cuda_stream.cuh>
#include <cuda_dl/core/device_tensor.cuh>
#include <cuda_dl/ops/linear.cuh>
#include <cuda_dl/ops/tensor_ops.cuh>

#include <chrono>
#include <iomanip>
#include <iostream>
#include <vector>

namespace {

void run_gemm_benchmark()
{
    std::cout << "=== GEMM Performance & cuBLAS Comparison Benchmark ===" << std::endl;
    using cuda_dl::core::CublasHandle;
    using cuda_dl::core::CudaEvent;
    using cuda_dl::core::DeviceTensor;
    using cuda_dl::core::DType;
    using cuda_dl::core::elapsed_milliseconds;
    using cuda_dl::ops::MatMulImpl;

    CublasHandle cublas_handle;
    const std::vector<std::size_t> sizes = {512, 1024, 2048, 4096};

    for (const std::size_t dim : sizes) {
        const std::size_t M = dim;
        const std::size_t K = dim;
        const std::size_t N = dim;

        std::cout << "\n--------------------------------------------------" << std::endl;
        std::cout << "Matrix Dimensions: A[" << M << "x" << K << "] * B[" << K << "x" << N << "]" << std::endl;

        DeviceTensor A({M, K}, DType::Float32);
        DeviceTensor B({K, N}, DType::Float32);
        A.zero();
        B.zero();

        // Warm-up
        for (int i = 0; i < 3; ++i) {
            if (dim <= 2048) {
                auto temp1 = cuda_dl::ops::gemm<false, false>(A, B, MatMulImpl::Naive);
            }
            auto temp2 = cuda_dl::ops::gemm<false, false>(A, B, MatMulImpl::SharedMemory);
            auto temp3 = cuda_dl::ops::gemm<false, false>(A, B, MatMulImpl::WMMA);
            auto temp4 = cuda_dl::core::cublas_sgemm(cublas_handle, A, B);
        }
        CUDADL_CUDA_SYNCHRONIZE("warmup completion");

        constexpr int iterations = 10;
        const double ops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
        const double bytes_accessed = static_cast<double>((M * K + K * N + M * N) * sizeof(float));

        // 1. cuBLAS SGEMM (Baseline)
        CudaEvent start_cublas, stop_cublas;
        start_cublas.record();
        for (int i = 0; i < iterations; ++i) {
            auto out = cuda_dl::core::cublas_sgemm(cublas_handle, A, B);
        }
        stop_cublas.record();
        stop_cublas.synchronize();
        float time_cublas_ms = elapsed_milliseconds(start_cublas, stop_cublas) / static_cast<float>(iterations);
        double gflops_cublas = (ops / (time_cublas_ms * 1.0e-3)) / 1.0e9;
        double bw_cublas_gbs = (bytes_accessed / (time_cublas_ms * 1.0e-3)) / 1.0e9;

        // 2. Tensor Core WMMA GEMM
        CudaEvent start_wmma, stop_wmma;
        start_wmma.record();
        for (int i = 0; i < iterations; ++i) {
            auto out = cuda_dl::ops::gemm<false, false>(A, B, MatMulImpl::WMMA);
        }
        stop_wmma.record();
        stop_wmma.synchronize();
        float time_wmma_ms = elapsed_milliseconds(start_wmma, stop_wmma) / static_cast<float>(iterations);
        double gflops_wmma = (ops / (time_wmma_ms * 1.0e-3)) / 1.0e9;
        double bw_wmma_gbs = (bytes_accessed / (time_wmma_ms * 1.0e-3)) / 1.0e9;

        // 3. Shared Memory Tiled GEMM
        CudaEvent start_tiled, stop_tiled;
        start_tiled.record();
        for (int i = 0; i < iterations; ++i) {
            auto out = cuda_dl::ops::gemm<false, false>(A, B, MatMulImpl::SharedMemory);
        }
        stop_tiled.record();
        stop_tiled.synchronize();
        float time_tiled_ms = elapsed_milliseconds(start_tiled, stop_tiled) / static_cast<float>(iterations);
        double gflops_tiled = (ops / (time_tiled_ms * 1.0e-3)) / 1.0e9;
        double bw_tiled_gbs = (bytes_accessed / (time_tiled_ms * 1.0e-3)) / 1.0e9;

        // 4. Naive GEMM (Run for sizes <= 2048)
        float time_naive_ms = 0.0f;
        double gflops_naive = 0.0;
        double bw_naive_gbs = 0.0;

        if (dim <= 2048) {
            CudaEvent start_naive, stop_naive;
            start_naive.record();
            for (int i = 0; i < iterations; ++i) {
                auto out = cuda_dl::ops::gemm<false, false>(A, B, MatMulImpl::Naive);
            }
            stop_naive.record();
            stop_naive.synchronize();
            time_naive_ms = elapsed_milliseconds(start_naive, stop_naive) / static_cast<float>(iterations);
            gflops_naive = (ops / (time_naive_ms * 1.0e-3)) / 1.0e9;
            bw_naive_gbs = (bytes_accessed / (time_naive_ms * 1.0e-3)) / 1.0e9;
        }

        std::cout << std::fixed << std::setprecision(2);
        std::cout << "  1. Vendor cuBLAS SGEMM:  " << std::setw(8) << time_cublas_ms << " ms | "
                  << std::setw(9) << gflops_cublas << " GFLOPS | "
                  << std::setw(7) << bw_cublas_gbs << " GB/s | Baseline (100.0%)" << std::endl;

        std::cout << "  2. Tensor Core WMMA:     " << std::setw(8) << time_wmma_ms << " ms | "
                  << std::setw(9) << gflops_wmma << " GFLOPS | "
                  << std::setw(7) << bw_wmma_gbs << " GB/s | Efficiency: "
                  << std::setw(6) << (gflops_wmma / gflops_cublas * 100.0) << "%" << std::endl;

        std::cout << "  3. Shared Memory Tiled:  " << std::setw(8) << time_tiled_ms << " ms | "
                  << std::setw(9) << gflops_tiled << " GFLOPS | "
                  << std::setw(7) << bw_tiled_gbs << " GB/s | Efficiency: "
                  << std::setw(6) << (gflops_tiled / gflops_cublas * 100.0) << "%" << std::endl;

        if (dim <= 2048) {
            std::cout << "  4. Naive GEMM:           " << std::setw(8) << time_naive_ms << " ms | "
                      << std::setw(9) << gflops_naive << " GFLOPS | "
                      << std::setw(7) << bw_naive_gbs << " GB/s | Efficiency: "
                      << std::setw(6) << (gflops_naive / gflops_cublas * 100.0) << "%" << std::endl;
        }
    }
}

void run_stream_benchmark()
{
    std::cout << "\n=== Stream Concurrency Benchmark ===" << std::endl;
    using cuda_dl::core::DeviceTensor;
    using cuda_dl::core::DType;
    using cuda_dl::core::CudaEvent;
    using cuda_dl::core::CudaStream;
    using cuda_dl::core::elapsed_milliseconds;

    constexpr std::size_t M = 256;
    constexpr std::size_t K = 256;
    constexpr std::size_t N = 256;
    DeviceTensor A({M, K}, DType::Float32);
    DeviceTensor B({K, N}, DType::Float32);
    A.zero();
    B.zero();

    // Create RAII custom streams
    CudaStream stream1;
    CudaStream stream2;

    // Warm-up
    for (int i = 0; i < 5; ++i) {
        auto temp = cuda_dl::ops::gemm<false, false>(A, B, stream1);
    }
    stream1.synchronize();

    // 1. Sequential Execution on Default Stream
    CudaEvent start_seq, stop_seq;
    start_seq.record();
    for (int i = 0; i < 20; ++i) {
        auto res1 = cuda_dl::ops::gemm<false, false>(A, B, nullptr);
        auto res2 = cuda_dl::ops::gemm<false, false>(A, B, nullptr);
    }
    stop_seq.record();
    stop_seq.synchronize();
    float time_seq_ms = elapsed_milliseconds(start_seq, stop_seq);

    // 2. Concurrent Asynchronous Execution on Separate Streams
    CudaEvent start_con, stop_con;
    start_con.record();
    for (int i = 0; i < 20; ++i) {
        auto res1 = cuda_dl::ops::gemm<false, false>(A, B, stream1);
        auto res2 = cuda_dl::ops::gemm<false, false>(A, B, stream2);
    }
    stop_con.record();
    stop_con.synchronize();
    float time_con_ms = elapsed_milliseconds(start_con, stop_con);

    std::cout << "  Sequential (default stream):   " << time_seq_ms << " ms" << std::endl;
    std::cout << "  Concurrent (separate streams): " << time_con_ms << " ms" << std::endl;
    std::cout << "  Overlap Efficiency:            " << (time_seq_ms / time_con_ms) << "x" << std::endl;
}

} // namespace

int main()
{
    try {
        run_gemm_benchmark();
        run_stream_benchmark();
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "Benchmark failed: " << error.what() << std::endl;
        return EXIT_FAILURE;
    }
}

