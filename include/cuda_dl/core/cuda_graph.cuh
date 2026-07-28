#pragma once

#include <cuda_dl/core/cuda_error.cuh>
#include <cuda_dl/core/cuda_stream.cuh>

#include <cuda_runtime.h>

#include <functional>
#include <stdexcept>
#include <utility>

namespace cuda_dl::core {

class CudaGraphExec {
public:
    CudaGraphExec() = default;

    explicit CudaGraphExec(cudaGraphExec_t graph_exec)
        : graph_exec_(graph_exec)
    {
    }

    ~CudaGraphExec() noexcept
    {
        release();
    }

    CudaGraphExec(const CudaGraphExec&) = delete;
    CudaGraphExec& operator=(const CudaGraphExec&) = delete;

    CudaGraphExec(CudaGraphExec&& other) noexcept
        : graph_exec_(std::exchange(other.graph_exec_, nullptr))
    {
    }

    CudaGraphExec& operator=(CudaGraphExec&& other) noexcept
    {
        if (this != &other) {
            release();
            graph_exec_ = std::exchange(other.graph_exec_, nullptr);
        }
        return *this;
    }

    void launch(cudaStream_t stream = nullptr) const
    {
        if (graph_exec_ == nullptr) {
            throw std::runtime_error("Cannot launch uninitialized CudaGraphExec");
        }
        CUDADL_CUDA_CHECK(cudaGraphLaunch(graph_exec_, stream));
    }

    cudaGraphExec_t get() const noexcept
    {
        return graph_exec_;
    }

private:
    void release() noexcept
    {
        if (graph_exec_ != nullptr) {
            static_cast<void>(cudaGraphExecDestroy(graph_exec_));
            graph_exec_ = nullptr;
        }
    }

    cudaGraphExec_t graph_exec_{nullptr};
};

class CudaGraph {
public:
    CudaGraph() = default;

    explicit CudaGraph(cudaGraph_t graph)
        : graph_(graph)
    {
    }

    ~CudaGraph() noexcept
    {
        release();
    }

    CudaGraph(const CudaGraph&) = delete;
    CudaGraph& operator=(const CudaGraph&) = delete;

    CudaGraph(CudaGraph&& other) noexcept
        : graph_(std::exchange(other.graph_, nullptr))
    {
    }

    CudaGraph& operator=(CudaGraph&& other) noexcept
    {
        if (this != &other) {
            release();
            graph_ = std::exchange(other.graph_, nullptr);
        }
        return *this;
    }

    CudaGraphExec instantiate() const
    {
        if (graph_ == nullptr) {
            throw std::runtime_error("Cannot instantiate empty CudaGraph");
        }

        cudaGraphExec_t exec = nullptr;
        CUDADL_CUDA_CHECK(cudaGraphInstantiate(&exec, graph_, nullptr, nullptr, 0));
        return CudaGraphExec(exec);
    }

    template <typename Func>
    static CudaGraph capture(
        const CudaStream& stream,
        Func&& workload,
        const cudaStreamCaptureMode mode = cudaStreamCaptureModeGlobal)
    {
        CUDADL_CUDA_CHECK(cudaStreamBeginCapture(stream.get(), mode));
        try {
            workload();
        } catch (...) {
            cudaGraph_t dummy = nullptr;
            cudaStreamEndCapture(stream.get(), &dummy);
            if (dummy != nullptr) {
                static_cast<void>(cudaGraphDestroy(dummy));
            }
            throw;
        }

        cudaGraph_t graph = nullptr;
        CUDADL_CUDA_CHECK(cudaStreamEndCapture(stream.get(), &graph));
        return CudaGraph(graph);
    }

    cudaGraph_t get() const noexcept
    {
        return graph_;
    }

private:
    void release() noexcept
    {
        if (graph_ != nullptr) {
            static_cast<void>(cudaGraphDestroy(graph_));
            graph_ = nullptr;
        }
    }

    cudaGraph_t graph_{nullptr};
};

} // namespace cuda_dl::core
