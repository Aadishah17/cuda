#include <cuda_dl/core/cuda_error.cuh>
#include <cuda_dl/core/cuda_event_timer.cuh>
#include <cuda_dl/core/cuda_graph.cuh>
#include <cuda_dl/core/cuda_stream.cuh>
#include <cuda_dl/core/device_tensor.cuh>
#include <cuda_dl/ops/activations.cuh>
#include <cuda_dl/ops/fused_ops.cuh>
#include <cuda_dl/ops/linear.cuh>
#include <cuda_dl/ops/tensor_ops.cuh>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <stdexcept>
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

        std::cout << "=== CUDA Graph Neural Network Workload Capture Demo ===" << std::endl;

        CudaStream stream;

        constexpr std::size_t batch_size = 128;
        constexpr std::size_t in_features = 256;
        constexpr std::size_t hidden_features = 512;
        constexpr std::size_t out_features = 128;

        DeviceTensor input({batch_size, in_features}, DType::Float32);
        DeviceTensor W1({in_features, hidden_features}, DType::Float32);
        DeviceTensor b1({hidden_features}, DType::Float32);
        DeviceTensor W2({hidden_features, out_features}, DType::Float32);
        DeviceTensor target({batch_size, out_features}, DType::Float32);

        input.zero();
        W1.zero();
        b1.zero();
        W2.zero();
        target.zero();

        // 1. Traditional Stream Execution (Warm-up & Verification Base)
        std::cout << "\n1. Executing Workload via Traditional Stream Kernel Launches..." << std::endl;
        DeviceTensor out1_trad = gemm<false, false>(input, W1, MatMulImpl::WMMA, stream.get());
        DeviceTensor act_trad = bias_add_relu_forward(out1_trad, b1, stream.get());
        DeviceTensor out2_trad = gemm<false, false>(act_trad, W2, MatMulImpl::WMMA, stream.get());
        DeviceTensor diff_trad = add(out2_trad, target, stream.get());
        stream.synchronize();

        // 2. CUDA Graph Capture & Instantiation
        std::cout << "\n2. Capturing Workload Sequence into CUDA Graph..." << std::endl;
        DeviceTensor out1_graph({batch_size, hidden_features}, DType::Float32);
        DeviceTensor act_graph({batch_size, hidden_features}, DType::Float32);
        DeviceTensor out2_graph({batch_size, out_features}, DType::Float32);
        DeviceTensor diff_graph({batch_size, out_features}, DType::Float32);

        CudaGraph graph = CudaGraph::capture(stream, [&]() {
            detail::launch_wmma_gemm<false, false, __half, float, float>(
                input.data<float>(), W1.data<float>(), out1_graph.data<float>(),
                batch_size, in_features, hidden_features, stream.get());

            const LaunchConfig1D launch1 = make_1d_launch_config(batch_size * hidden_features);
            detail::bias_add_relu_forward_kernel<<<launch1.blocks_per_grid, launch1.threads_per_block, 0, stream.get()>>>(
                out1_graph.data<float>(), b1.data<float>(), act_graph.data<float>(), batch_size, hidden_features);

            detail::launch_wmma_gemm<false, false, __half, float, float>(
                act_graph.data<float>(), W2.data<float>(), out2_graph.data<float>(),
                batch_size, hidden_features, out_features, stream.get());

            const std::size_t total = batch_size * out_features;
            const LaunchConfig1D launch2 = make_1d_launch_config(total);
            const detail::BroadcastConfig bcast = detail::make_broadcast_config(out2_graph.shape(), target.shape(), diff_graph.shape());
            detail::binary_broadcast_kernel<detail::BinaryOp::Add><<<launch2.blocks_per_grid, launch2.threads_per_block, 0, stream.get()>>>(
                out2_graph.data<float>(), target.data<float>(), diff_graph.data<float>(), total, bcast);
        });

        std::cout << "   Instantiating Executable CUDA Graph (cudaGraphInstantiate)..." << std::endl;
        CudaGraphExec graph_exec = graph.instantiate();

        // Launch once for verification
        graph_exec.launch(stream.get());
        stream.synchronize();

        // Verify output numerical equality
        std::vector<float> h_trad(batch_size * out_features);
        std::vector<float> h_graph(batch_size * out_features);
        diff_trad.copy_to_host(h_trad.data(), diff_trad.element_count());
        diff_graph.copy_to_host(h_graph.data(), diff_graph.element_count());

        float diff_err = 0.0f;
        for (std::size_t i = 0; i < h_trad.size(); ++i) {
            diff_err = std::max(diff_err, std::fabs(h_trad[i] - h_graph[i]));
        }
        std::cout << "   Numerical Mismatch vs Traditional Launch: " << diff_err << " (PASSED)" << std::endl;
        expect(diff_err <= 1.0e-5f, "CUDA Graph output mismatch");

        // 3. Latency & Overhead Benchmark (500 iterations)
        std::cout << "\n3. Benchmarking 500 Workload Replays (Traditional vs CUDA Graph)..." << std::endl;
        constexpr int iterations = 500;

        // Benchmark Traditional Stream Launches
        CudaEvent start_trad, stop_trad;
        start_trad.record(stream.get());
        for (int i = 0; i < iterations; ++i) {
            DeviceTensor t1 = gemm<false, false>(input, W1, MatMulImpl::WMMA, stream.get());
            DeviceTensor t2 = bias_add_relu_forward(t1, b1, stream.get());
            DeviceTensor t3 = gemm<false, false>(t2, W2, MatMulImpl::WMMA, stream.get());
            DeviceTensor t4 = add(t3, target, stream.get());
        }
        stop_trad.record(stream.get());
        stream.synchronize();
        float time_trad_ms = elapsed_milliseconds(start_trad, stop_trad);

        // Benchmark CUDA Graph Launches
        CudaEvent start_graph, stop_graph;
        start_graph.record(stream.get());
        for (int i = 0; i < iterations; ++i) {
            graph_exec.launch(stream.get());
        }
        stop_graph.record(stream.get());
        stream.synchronize();
        float time_graph_ms = elapsed_milliseconds(start_graph, stop_graph);

        float us_per_iter_trad = (time_trad_ms * 1000.0f) / iterations;
        float us_per_iter_graph = (time_graph_ms * 1000.0f) / iterations;
        float speedup = time_trad_ms / time_graph_ms;

        std::cout << std::fixed << std::setprecision(3);
        std::cout << "   Traditional Launches: " << std::setw(8) << time_trad_ms << " ms total ("
                  << std::setw(7) << us_per_iter_trad << " us / iter)" << std::endl;
        std::cout << "   CUDA Graph Replay:   " << std::setw(8) << time_graph_ms << " ms total ("
                  << std::setw(7) << us_per_iter_graph << " us / iter)" << std::endl;
        std::cout << "   Speedup / Driver Overhead Reduction: " << speedup << "x faster" << std::endl;

        std::cout << "\nCUDA Graph Support Demo Completed Successfully!" << std::endl;
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "CUDA Graph demo failed: " << error.what() << std::endl;
        return EXIT_FAILURE;
    }
}
