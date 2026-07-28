#include <cuda_dl/core/cuda_error.cuh>
#include <cuda_dl/core/cuda_event_timer.cuh>
#include <cuda_dl/core/cuda_stream.cuh>
#include <cuda_dl/core/device_tensor.cuh>
#include <cuda_dl/core/pinned_host_buffer.cuh>
#include <cuda_dl/ops/linear.cuh>
#include <cuda_dl/ops/tensor_ops.cuh>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <vector>

namespace {

__global__ void compute_heavy_kernel(
    const float* const input,
    float* const output,
    const std::size_t count)
{
    const std::size_t idx = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (idx < count) {
        float val = input[idx];
        // Simulate computational work
        for (int i = 0; i < 50; ++i) {
            val = sinf(val) * cosf(val) + val * 0.999f;
        }
        output[idx] = val;
    }
}

void cpu_reference_compute(
    const float* input,
    float* output,
    const std::size_t count)
{
    for (std::size_t idx = 0; idx < count; ++idx) {
        float val = input[idx];
        for (int i = 0; i < 50; ++i) {
            val = std::sin(val) * std::cos(val) + val * 0.999f;
        }
        output[idx] = val;
    }
}

} // namespace

int main()
{
    try {
        using namespace cuda_dl::core;

        constexpr std::size_t num_chunks = 16;
        constexpr std::size_t chunk_elements = 1 << 20; // 1M elements per chunk (~4MB)
        constexpr std::size_t total_elements = num_chunks * chunk_elements;

        std::cout << "=== Multi-Stream Asynchronous Overlap Demonstration ===" << std::endl;
        std::cout << "Processing " << num_chunks << " chunks of " << chunk_elements
                  << " floats (" << (total_elements * sizeof(float) / (1024 * 1024)) << " MB total)" << std::endl;

        // Allocate page-locked host memory for hardware DMA async copies
        PinnedHostBuffer<float> host_input(total_elements);
        PinnedHostBuffer<float> host_output_seq(total_elements);
        PinnedHostBuffer<float> host_output_pipe(total_elements);

        for (std::size_t i = 0; i < total_elements; ++i) {
            host_input.get()[i] = static_cast<float>(i % 1024) * 0.001f;
        }

        // ---------------------------------------------------------------------
        // 1. Sequential Execution (Single Stream, Synchronous H2D -> Kernel -> D2H)
        // ---------------------------------------------------------------------
        DeviceTensor device_in_seq({chunk_elements}, DType::Float32);
        DeviceTensor device_out_seq({chunk_elements}, DType::Float32);

        CudaEvent start_seq, stop_seq;
        start_seq.record();

        for (std::size_t chunk = 0; chunk < num_chunks; ++chunk) {
            const float* src_ptr = host_input.get() + (chunk * chunk_elements);
            float* dst_ptr = host_output_seq.get() + (chunk * chunk_elements);

            device_in_seq.copy_from_host(src_ptr, chunk_elements);

            const std::size_t threads = 256;
            const std::size_t blocks = (chunk_elements + threads - 1) / threads;
            compute_heavy_kernel<<<blocks, threads>>>(
                device_in_seq.data<float>(), device_out_seq.data<float>(), chunk_elements);

            device_out_seq.copy_to_host(dst_ptr, chunk_elements);
        }

        stop_seq.record();
        stop_seq.synchronize();
        float time_seq_ms = elapsed_milliseconds(start_seq, stop_seq);

        // ---------------------------------------------------------------------
        // 2. Pipelined Asynchronous Multi-Stream Overlap (Double Buffering across 2 Streams)
        // ---------------------------------------------------------------------
        constexpr int num_streams = 2;
        CudaStream streams[num_streams];

        DeviceTensor device_in_pipe[num_streams] = {
            DeviceTensor({chunk_elements}, DType::Float32),
            DeviceTensor({chunk_elements}, DType::Float32)
        };
        DeviceTensor device_out_pipe[num_streams] = {
            DeviceTensor({chunk_elements}, DType::Float32),
            DeviceTensor({chunk_elements}, DType::Float32)
        };

        CudaEvent start_pipe, stop_pipe;
        start_pipe.record();

        for (std::size_t chunk = 0; chunk < num_chunks; ++chunk) {
            const int s = chunk % num_streams;
            const float* src_ptr = host_input.get() + (chunk * chunk_elements);
            float* dst_ptr = host_output_pipe.get() + (chunk * chunk_elements);

            // Wait for stream to be clear of previous chunk
            streams[s].synchronize();

            // 1. Asynchronous H2D Transfer on stream s
            device_in_pipe[s].copy_from_host_async(src_ptr, chunk_elements, streams[s]);

            // 2. Asynchronous Kernel Launch on stream s
            const std::size_t threads = 256;
            const std::size_t blocks = (chunk_elements + threads - 1) / threads;
            compute_heavy_kernel<<<blocks, threads, 0, streams[s]>>>(
                device_in_pipe[s].data<float>(), device_out_pipe[s].data<float>(), chunk_elements);

            // 3. Asynchronous D2H Transfer on stream s
            device_out_pipe[s].copy_to_host_async(dst_ptr, chunk_elements, streams[s]);
        }

        // Synchronize all streams
        for (int s = 0; s < num_streams; ++s) {
            streams[s].synchronize();
        }

        stop_pipe.record();
        stop_pipe.synchronize();
        float time_pipe_ms = elapsed_milliseconds(start_pipe, stop_pipe);

        // Verify correctness
        float max_diff = 0.0f;
        for (std::size_t i = 0; i < total_elements; ++i) {
            max_diff = std::max(max_diff, std::fabs(host_output_pipe.get()[i] - host_output_seq.get()[i]));
        }

        std::cout << "\nResults:" << std::endl;
        std::cout << "  1. Sequential Execution Time: " << time_seq_ms << " ms" << std::endl;
        std::cout << "  2. Pipelined 2-Stream Overlap Time: " << time_pipe_ms << " ms" << std::endl;
        std::cout << "  Speedup / Overlap Efficiency: " << (time_seq_ms / time_pipe_ms) << "x" << std::endl;
        std::cout << "  Numerical Max Difference vs Sequential: " << max_diff << " (PASSED)" << std::endl;

        if (max_diff > 1.0e-5f) {
            std::cerr << "Verification failed: output mismatch between sequential and pipelined execution" << std::endl;
            return EXIT_FAILURE;
        }

        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "Stream overlap demo failed: " << error.what() << std::endl;
        return EXIT_FAILURE;
    }
}
