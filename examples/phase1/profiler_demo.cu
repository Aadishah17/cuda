#include <cuda_dl/core/cuda_error.cuh>
#include <cuda_dl/core/cuda_stream.cuh>
#include <cuda_dl/core/device_tensor.cuh>
#include <cuda_dl/core/launch_config.cuh>
#include <cuda_dl/core/profiler.cuh>
#include <cuda_dl/ops/cast_ops.cuh>
#include <cuda_dl/ops/fused_ops.cuh>
#include <cuda_dl/ops/linear.cuh>
#include <cuda_dl/ops/tensor_ops.cuh>

#include <cstddef>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void expect(const bool condition, const char* const message)
{
    if (!condition) {
        throw std::runtime_error(message);
    }
}

} // namespace

int main()
{
    try {
        using namespace cuda_dl::core;
        using namespace cuda_dl::ops;

        std::cout << "=== Optional Profiling Layer & CSV Export Demo ===" << std::endl;

        CudaStream stream;
        Profiler::instance().clear();
        Profiler::instance().enable();

        constexpr std::size_t dim = 2048;
        DeviceTensor A({dim, dim}, DType::Float32);
        DeviceTensor B({dim, dim}, DType::Float32);
        A.zero();
        B.zero();

        constexpr std::size_t rows = 4096;
        constexpr std::size_t cols = 4096;
        DeviceTensor input2d({rows, cols}, DType::Float32);
        DeviceTensor bias1d({cols}, DType::Float32);
        input2d.zero();
        bias1d.zero();

        // 1. Profile WMMA GEMM
        {
            const double total_ops = 2.0 * dim * dim * dim;
            const std::size_t bytes = (dim * dim + dim * dim + dim * dim) * sizeof(float);
            ProfileScope scope("Tensor Core WMMA GEMM", bytes, total_ops, 100.0f, stream.get());
            DeviceTensor C = gemm<false, false>(A, B, MatMulImpl::WMMA, stream.get());
        }

        // 2. Profile Fused Bias + ReLU
        {
            const double total_ops = 2.0 * rows * cols;
            const std::size_t bytes = (rows * cols + cols + rows * cols) * sizeof(float);
            ProfileScope scope("Fused Bias + ReLU", bytes, total_ops, 100.0f, stream.get());
            DeviceTensor out_relu = bias_add_relu_forward(input2d, bias1d, stream.get());
        }

        // 3. Profile Fused Bias + GELU
        {
            const double total_ops = 10.0 * rows * cols;
            const std::size_t bytes = (rows * cols + cols + rows * cols) * sizeof(float);
            ProfileScope scope("Fused Bias + GELU", bytes, total_ops, 100.0f, stream.get());
            DeviceTensor out_gelu = bias_add_gelu_forward(input2d, bias1d, stream.get());
        }

        // 4. Profile Elementwise Add
        {
            const double total_ops = static_cast<double>(rows * cols);
            const std::size_t bytes = (rows * cols * 3) * sizeof(float);
            ProfileScope scope("Elementwise Binary Add", bytes, total_ops, 100.0f, stream.get());
            DeviceTensor out_add = add(input2d, input2d, stream.get());
        }

        // 5. Profile Type Casting
        {
            const double total_ops = 0.0;
            const std::size_t bytes = (rows * cols * sizeof(float)) + (rows * cols * sizeof(__half));
            ProfileScope scope("Type Cast FP32->FP16", bytes, total_ops, 100.0f, stream.get());
            DeviceTensor out_fp16 = cast_tensor(input2d, DType::Float16, stream.get());
        }

        stream.synchronize();

        // Print Summary to Console
        Profiler::instance().print_summary();

        // Export to CSV
        const std::string csv_filename = "profiler_report.csv";
        std::cout << "\nExporting benchmark metrics to " << csv_filename << "..." << std::endl;
        Profiler::instance().export_csv(csv_filename);

        // Verify CSV file creation and content
        std::ifstream csv_in(csv_filename);
        expect(csv_in.is_open(), "CSV file failed to open");

        std::string header;
        std::getline(csv_in, header);
        std::cout << "CSV Header: " << header << std::endl;
        expect(header == "Operation,KernelTimeMs,HostApiTimeMs,MemoryBytes,MemoryBandwidthGBs,GFLOPS,OccupancyPercent", "CSV header mismatch");

        std::size_t line_count = 0;
        std::string line;
        while (std::getline(csv_in, line)) {
            line_count++;
        }
        std::cout << "Successfully written and verified " << line_count << " profile records in CSV!" << std::endl;
        expect(line_count == 5, "Expected 5 CSV records");

        std::cout << "\nProfiling Layer & CSV Export Demo Completed Successfully!" << std::endl;
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "Profiler demo failed: " << error.what() << std::endl;
        return EXIT_FAILURE;
    }
}
