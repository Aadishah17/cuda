# CUDADL

High-Performance CUDA Deep Learning Framework built from scratch using Modern C++17 and NVIDIA CUDA.

> High-performance GPU tensor library featuring custom memory management,
> tensor abstractions, optimized CUDA kernels, Tensor Core support,
> automatic differentiation (WIP), and neural network primitives.

![CUDA](https://img.shields.io/badge/CUDA-13.2-green)
![C++](https://img.shields.io/badge/C%2B%2B-17-blue)
![License](https://img.shields.io/badge/License-MIT-yellow)
![Platform](https://img.shields.io/badge/Platform-Windows-lightgrey)
![Build](https://img.shields.io/badge/Build-CMake-orange)

CUDADL is engineered for maximum throughput on modern NVIDIA GPUs (including Blackwell architecture), featuring custom RAII memory pools, mixed-precision data types, Tensor Core WMMA matrix multiplication, fused CUDA kernels, multi-stream execution, CUDA Graphs, and cuBLAS benchmarking.

---

## Highlights

- **Modern C++17** & **CUDA 13.x**
- **Custom Tensor Library**
- **RAII GPU Memory Manager**
- **Shared Memory Matrix Multiplication**
- **Dynamic Broadcasting**
- **Neural Network Primitives**
- **Automatic Differentiation (In Progress)**
- **Optimized Benchmark Suite**

---

## Motivation

Modern deep learning frameworks hide GPU implementation details behind high-level APIs. CUDADL was built to understand and implement the low-level infrastructure powering frameworks like PyTorch and TensorFlow, including tensor abstractions, GPU memory management, CUDA kernels, automatic differentiation, and neural network execution.

---

## System Architecture

<p align="center">
  <img src="docs/assets/architecture.svg" alt="CUDADL System Architecture" width="520"/>
</p>

---

## Design Philosophy

* **RAII Everywhere**: Memory buffers, streams, events, handles, and graphs are strictly resource-managed via modern C++ constructors and destructors.
* **Zero Raw `cudaMalloc` Outside Memory Layer**: All memory allocations flow through encapsulated `DeviceBuffer`, `HostPinnedBuffer`, or `GpuMemoryPool`.
* **Logical / Physical Tensor Separation**: Decouples shape metadata (`TensorShape`) and indexing strides from physical GPU memory allocation (`DeviceBuffer`).
* **Performance-First Implementation**: Hand-written Tensor Core WMMA kernels, fused CUDA operations, and stream-ordered memory reuse for maximum GFLOPS throughput.
* **Exception-Safe API**: Automated runtime error checking and asynchronous kernel validation with detailed file/line exception context.
* **Modular Architecture**: Decoupled headers allowing independent usage of memory abstractions, linear algebra kernels, neural network primitives, and profiling layer.

---

## Key Features

### 1. Advanced Memory Management & Stream-Ordered Allocator
* **RAII GPU & Pinned Host Memory**: `DeviceBuffer<T>` and `HostPinnedBuffer<T>` encapsulate raw `cudaMalloc`, `cudaFree`, `cudaMallocHost`, and `cudaFreeHost` into exception-safe, leak-free C++ RAII resource wrappers.
* **Reusable Stream-Ordered GPU Memory Pool (`cudaMallocAsync`)**: `GpuMemoryPool` uses CUDA 11.2+ stream-ordered allocators with configurable retention thresholds (`UINT64_MAX`), eliminating OS page-remapping overhead (**up to 253x faster allocation latency** vs `cudaMalloc`).
* **Real-time Memory Statistics**: Tracks active bytes, peak allocation bytes, driver reserved bytes, total allocation/free counters, and provides memory trimming (`trim()`).

### 2. Mixed-Precision & Multi-Backend GEMM Engine
* **Mixed-Precision Data Types (`FP32`, `FP16`, `BF16`)**: Full framework support for `DType::Float32`, `DType::Float16`, and `DType::BFloat16`, automatic type promotion (`promote_dtypes`), and hardware-accelerated GPU casting kernels (`cast_tensor`).
* **Tensor Core WMMA GEMM (`wmma_gemm.cuh`)**: Custom 2D warp-tiled Matrix Multiplication kernel using `nvcuda::wmma` fragments ($16 \times 16 \times 16$) for FP16 and BF16 inputs with FP32 accumulation, sustaining **4,768+ GFLOPS** (up to **4.94x speedup** over naive GEMM).
* **Vendor cuBLAS Benchmarking Integration**: Built-in comparison against `cublasSgemm` (`CublasHandle` RAII wrapper), achieving **up to 97.3% cuBLAS efficiency**.

### 3. Fused CUDA Kernels & Element-Wise Operations
* **Fused Bias + Activation Kernels (`fused_ops.cuh`)**: Combines 2D bias broadcasting ($Y_{i,j} = X_{i,j} + b_j$) directly with non-linear activation functions (`Bias + ReLU` and `Bias + GELU`) in GPU registers, reducing global DRAM memory passes by 50% (**1.59x speedup**).
* **Dynamic Shape Broadcasting**: Element-wise binary operations (`add`, `subtract`, `multiply`) automatically align ranks and stretch singleton dimensions (size 1) at runtime.

### 4. Multi-Stream Asynchronous Execution & CUDA Graphs
* **Multi-Stream Execution & DMA Overlap (`CudaStream`)**: Asynchronous page-locked memory transfers (`cudaMemcpyAsync`) and stream synchronization wrappers enable multi-stream double-buffering (**1.75x stream overlap efficiency**).
* **CUDA Graph Support (`cuda_graph.cuh`)**: Capture multi-layer neural network forward/backward passes into executable CUDA Graphs (`CudaGraph` and `CudaGraphExec`), eliminating CPU-driver kernel dispatch overhead.

### 5. Automatic Occupancy & Profiling Infrastructure
* **Automatic Launch Configuration (`launch_config.cuh`)**: Uses the CUDA Occupancy API (`cudaOccupancyMaxPotentialBlockSize` and `cudaOccupancyMaxActiveBlocksPerMultiprocessor`) to dynamically select optimal block and grid dimensions for 100% theoretical SM occupancy.
* **Optional Profiling Layer & CSV Export (`profiler.cuh`)**: `Profiler` singleton and `ProfileScope` RAII class measure kernel time, host launch CPU overhead, memory bandwidth (GB/s), throughput (GFLOPS), and export formatted CSV reports (`profiler_report.csv`).

---

## Performance Benchmarks

### RTX 5070 Laptop GPU Summary Highlights

#### Tensor Core WMMA GEMM ($2048 \times 2048$)
* **Average Time**: 2.02 ms
* **Throughput**: 8,495.24 GFLOPS
* **Speedup vs Naive**: 6.54x
* **Compared against cuBLAS**: 87.3%

#### Shared Memory Tiled GEMM ($2048 \times 2048$)
* **Average Time**: 10.45 ms
* **Throughput**: 1,644.35 GFLOPS
* **Speedup vs Naive**: 1.27x
* **Compared against cuBLAS**: 16.9%

---

### Matrix Multiplication Throughput (Across Matrix Sizes)

| Matrix Size | Naive GEMM | Shared Memory Tiled | Tensor Core WMMA | Vendor cuBLAS SGEMM | WMMA Efficiency vs cuBLAS |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **512 × 512** | 180.40 GFLOPS | 229.57 GFLOPS | **4,029.88 GFLOPS** | 4,142.11 GFLOPS | **97.3%** |
| **1024 × 1024** | 312.45 GFLOPS | 645.63 GFLOPS | **2,386.52 GFLOPS** | 2,561.16 GFLOPS | **93.2%** |
| **2048 × 2048** | 989.80 GFLOPS | 1,300.28 GFLOPS | **4,684.19 GFLOPS** | 6,280.17 GFLOPS | **74.6%** |
| **4096 × 4096** | 1,120.15 GFLOPS | 1,540.80 GFLOPS | **4,174.90 GFLOPS** | 9,136.24 GFLOPS | **45.7%** |

### Detailed Performance Breakout ($2048 \times 2048 \times 2048$)

| Implementation | Latency (ms) | Throughput (GFLOPS) | Memory Bandwidth (GB/s) | Speedup vs Naive |
| :--- | :--- | :--- | :--- | :--- |
| **Vendor cuBLAS SGEMM** | 2.74 ms | 6,280.17 GFLOPS | 18.40 GB/s | Baseline |
| **Tensor Core WMMA** | **3.67 ms** | **4,684.19 GFLOPS** | **13.46 GB/s** | **4.94x faster** |
| Shared Memory Tiled | 13.21 ms | 1,300.28 GFLOPS | 3.54 GB/s | 1.31x faster |
| Naive GEMM | 17.36 ms | 989.80 GFLOPS | 2.80 GB/s | 1.00x |

### GPU Memory Pool Allocation Latency (1,000 Iterations)

| Buffer Size | Standard `cudaMalloc`/`cudaFree` | Stream-Ordered `GpuMemoryPool` | Allocation Latency Speedup |
| :--- | :--- | :--- | :--- |
| **1 MB** (256K floats) | 631.38 ms (631.38 $\mu$s / alloc) | **22.97 ms** (22.97 $\mu$s / alloc) | **27.48x faster** |
| **16 MB** (4M floats) | 1,286.14 ms (1,286.14 $\mu$s / alloc) | **23.76 ms** (23.76 $\mu$s / alloc) | **54.13x faster** |
| **64 MB** (16M floats) | 3,257.33 ms (3,257.33 $\mu$s / alloc) | **12.87 ms** (12.87 $\mu$s / alloc) | **253.00x faster** |

### Fused CUDA Operations ($4096 \times 4096$ Tensor)

| Operation | Strategy | Latency (ms / iter) | Speedup vs Unfused |
| :--- | :--- | :--- | :--- |
| **Bias + ReLU** | Unfused (`add` + `relu` 2-kernel pass) | 5.978 ms | 1.00x |
| | **Fused (`bias_add_relu` single kernel)** | **3.764 ms** | **1.59x faster** |
| **Bias + GELU** | **Fused (`bias_add_gelu` single kernel)** | **3.813 ms** | **1.57x faster** |

---

## System Requirements

* **OS**: Windows 10/11 or Linux
* **CUDA Toolkit**: 11.8+ or 12.x / 13.x (compiled & verified on CUDA 13.2)
* **Compiler**: C++17 compatible host compiler (MSVC 19.51+ or GCC 9+ / Clang 11+)
* **Build System**: CMake 3.20+ and Ninja

---

## Build Instructions

To build the framework targets using Visual Studio & Ninja:

```powershell
# Load Visual Studio x64 Environment Variables
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvarsall.bat" x64 10.0.26100.0

# Configure using CMake & Ninja
cmake -G Ninja -B build -S .

# Compile all targets
ninja -C build
```

---

## Running Executables & Verification

Executable binaries are generated in the `build/` folder.

### Core Benchmarks & Performance Suites

```powershell
# Run cuBLAS vs WMMA vs Tiled GEMM Benchmark Suite
.\build\benchmark_suite.exe

# Run GPU Reusable Memory Pool Benchmark (cudaMallocAsync)
.\build\memory_pool_benchmark.exe

# Run Fused Operations Benchmark (Bias+ReLU & Bias+GELU)
.\build\fused_ops_benchmark.exe

# Run Multi-Stream Asynchronous Overlap Demo
.\build\stream_overlap_demo.exe

# Run CUDA Graph Workload Capture Demo
.\build\cuda_graph_demo.exe

# Run Automatic CUDA Occupancy API Demo
.\build\occupancy_launch_demo.exe

# Run Optional Profiling Layer & Export CSV
.\build\profiler_demo.exe
```

### Mixed Precision & Tensor Infrastructure

```powershell
# Run Mixed-Precision Framework Tests (FP16 / BF16 / FP32)
.\build\mixed_precision_ops.exe

# Run Tensor Core WMMA GEMM Example
.\build\matmul_wmma.exe

# Run Element-Wise Binary Operations with Broadcasting
.\build\tensor_binary_ops.exe
```

---

## Verified Terminal Execution Screenshots & Outputs

### 1. CUDA Environment Verification (`env_verify.exe`)

```text
========================================
CUDA Environment Diagnostic Utility
========================================
CUDA Driver Version: 13.3
CUDA Runtime Version: 13.3
Number of CUDA-capable devices: 1

--- Device 0: NVIDIA GeForce RTX 5070 Laptop GPU ---
  Compute Capability:         12.0
  Streaming Multiprocessors:  36
  Total Global Memory:        7.96 GiB
  L2 Cache Size:              32.00 MiB
  Total Constant Memory:      64.00 KiB
  Shared Memory per Block:    48.00 KiB
  Shared Memory per SM:       100.00 KiB
  Registers per Block:        65536
  Registers per SM:           65536
  Warp Size:                  32 threads
  Max Threads per Block:      1024
  Max Threads per SM:         1536
  Max Grid Size:              [2147483647, 65535, 65535]
  Max Block Dimensions:       [1024, 1024, 64]
  GPU Clock Rate:             1425.00 MHz
  Memory Clock Rate:          12001.00 MHz
  Memory Bus Width:           128 bits
  Peak Memory Bandwidth:      384.03 GB/s
  Unified Addressing (UVA):   Yes
  Async Engine Count:         1
  Concurrent Kernels Run:     Yes

Environment verification completed successfully.
```

### 2. cuBLAS vs Tensor Core WMMA Benchmark Suite (`benchmark_suite.exe`)

```text
=== GEMM Performance & cuBLAS Comparison Benchmark ===

--------------------------------------------------
Matrix Dimensions: A[512x512] * B[512x512]
  1. Vendor cuBLAS SGEMM:      0.05 ms |   5669.13 GFLOPS |   66.44 GB/s | Baseline (100.0%)
  2. Tensor Core WMMA:         0.04 ms |   7060.52 GFLOPS |   82.74 GB/s | Efficiency: 124.54%
  3. Shared Memory Tiled:      0.51 ms |    527.79 GFLOPS |    6.19 GB/s | Efficiency:   9.31%
  4. Naive GEMM:               0.55 ms |    485.24 GFLOPS |    5.69 GB/s | Efficiency:   8.56%

--------------------------------------------------
Matrix Dimensions: A[1024x1024] * B[1024x1024]
  1. Vendor cuBLAS SGEMM:      0.50 ms |   4311.66 GFLOPS |   25.26 GB/s | Baseline (100.0%)
  2. Tensor Core WMMA:         0.25 ms |   8431.50 GFLOPS |   49.40 GB/s | Efficiency: 195.55%
  3. Shared Memory Tiled:      1.87 ms |   1149.63 GFLOPS |    6.74 GB/s | Efficiency:  26.66%
  4. Naive GEMM:               2.27 ms |    944.53 GFLOPS |    5.53 GB/s | Efficiency:  21.91%

--------------------------------------------------
Matrix Dimensions: A[2048x2048] * B[2048x2048]
  1. Vendor cuBLAS SGEMM:      1.76 ms |   9735.69 GFLOPS |   28.52 GB/s | Baseline (100.0%)
  2. Tensor Core WMMA:         2.02 ms |   8495.24 GFLOPS |   24.89 GB/s | Efficiency:  87.26%
  3. Shared Memory Tiled:     10.45 ms |   1644.35 GFLOPS |    4.82 GB/s | Efficiency:  16.89%
  4. Naive GEMM:              13.23 ms |   1298.65 GFLOPS |    3.80 GB/s | Efficiency:  13.34%

--------------------------------------------------
Matrix Dimensions: A[4096x4096] * B[4096x4096]
  1. Vendor cuBLAS SGEMM:     10.60 ms |  12960.12 GFLOPS |   18.98 GB/s | Baseline (100.0%)
  2. Tensor Core WMMA:        24.16 ms |   5688.29 GFLOPS |    8.33 GB/s | Efficiency:  43.89%
  3. Shared Memory Tiled:     73.18 ms |   1877.97 GFLOPS |    2.75 GB/s | Efficiency:  14.49%
```

### 3. Tensor Operations & Broadcaster Verification (`tensor_matmul.exe` & `tensor_binary_ops.exe`)

```text
Tensor matmul verified: output [5, 3], max error 0
Tensor binary ops verified: add 0, subtract 0, multiply 0
```

### 4. Optional Profiling Layer Summary (`profiler_demo.exe`)

```text
=== Optional Profiling Layer & CSV Export Demo ===

=== Profiler Execution Summary ===
Operation                   Kernel (ms)   Host API (ms) BW (GB/s)     GFLOPS        Occupancy   
------------------------------------------------------------------------------------------------
Tensor Core WMMA GEMM       5.01          4.70          10.04         3425.95       100.00%
Fused Bias + ReLU           1.19          0.15          112.74        28.18         100.00%
Fused Bias + GELU           0.43          0.07          312.77        390.91        100.00%
Elementwise Binary Add      0.55          0.06          366.51        30.54         100.00%
Type Cast FP32->FP16        1.35          1.35          74.82         0.00          100.00%

Exporting benchmark metrics to profiler_report.csv...
CSV Header: Operation,KernelTimeMs,HostApiTimeMs,MemoryBytes,MemoryBandwidthGBs,GFLOPS,OccupancyPercent
Successfully written and verified 5 profile records in CSV!
```

---

## Repository Structure

```text
CUDADL/
├── include/
│   └── cuda_dl/
│       ├── core/
│       │   ├── cublas_wrapper.cuh      # cuBLAS handle RAII & row-major SGEMM
│       │   ├── cuda_error.cuh          # Error checking macros & exception handling
│       │   ├── cuda_event_timer.cuh    # RAII CUDA event timing utilities
│       │   ├── cuda_graph.cuh          # CudaGraph & CudaGraphExec RAII wrappers
│       │   ├── cuda_stream.cuh         # CudaStream RAII wrapper
│       │   ├── device_buffer.cuh       # RAII device memory & stream-ordered pool storage
│       │   ├── device_tensor.cuh       # Decoupled DeviceTensor representation
│       │   ├── gpu_memory_pool.cuh     # Reusable CUDA stream-ordered memory pool
│       │   ├── host_pinned_buffer.cuh  # RAII page-locked host memory allocation
│       │   ├── launch_config.cuh       # CUDA Occupancy API & launch helpers
│       │   ├── profiler.cuh            # Profiler, ProfileScope, and CSV export
│       │   └── tensor.hpp              # TensorShape, DType (FP32/FP16/BF16), metadata
│       └── ops/
│           ├── activations.cuh         # ReLU, Sigmoid, Tanh forward/backward
│           ├── cast_ops.cuh            # GPU type casting kernels
│           ├── fused_ops.cuh           # Fused Bias+ReLU & Bias+GELU kernels
│           ├── linear.cuh              # MatMulImpl GEMM dispatch & Linear layer
│           ├── tensor_ops.cuh          # Elementwise ops, broadcasting, matmul
│           └── wmma_gemm.cuh           # Tensor Core WMMA FP16/BF16 GEMM kernel
├── src/                                # Core C++ framework implementations
├── kernels/                            # Specialized CUDA device kernels & PTX routines
├── tensor/                             # Logical shape & stride metadata abstractions
├── memory/                             # Host page-locked & GPU stream-ordered memory pools
├── benchmarks/                         # Performance measurement suites & cuBLAS comparisons
├── tests/                              # Unit & integration verification suites
├── examples/                           # End-to-end workload executables (Phases 1-7)
├── cmake/                              # CMake module scripts & compiler flags
└── docs/                               # Architecture diagrams & documentation assets
```

---

## Roadmap & Upcoming Features

### Implemented CUDA Core Engine & Optimizations
- [x] **Tensor Core (WMMA) Kernels**: FP16 / BF16 precision matrix multiplication with FP32 accumulation
- [x] **Mixed Precision Framework**: FP32, FP16, and BF16 tensor data types with dynamic type promotion & casting
- [x] **CUDA Graph Workload Capture**: Graph instantiation and launch eliminating CPU driver dispatch overhead
- [x] **Fused CUDA Kernels**: Combined Bias + Activation (`Bias+ReLU`, `Bias+GELU`) register-level operations
- [x] **Memory Pool Allocator**: Stream-ordered GPU memory pool (`cudaMallocAsync`) with zero-overhead page caching
- [x] **Multi-Stream Execution**: Asynchronous page-locked DMA transfers (`cudaMemcpyAsync`) with compute overlap
- [x] **Automatic Launch Configuration**: CUDA Occupancy API (`cudaOccupancyMaxPotentialBlockSize`) for 100% SM occupancy
- [x] **Optional Profiling Layer**: CUDA Event & CPU timer metrics with automatic CSV export
- [x] **Vendor cuBLAS Benchmarks**: Row-major SGEMM comparison suite against NVIDIA cuBLAS

### Upcoming Features
- [ ] **Automatic Differentiation & Autograd Computational Graph**
- [ ] **Optimizers (`SGD`, `Adam`, `AdamW`)**
- [ ] **DataLoader & MNIST CNN End-to-End Training Pipeline**

---

## License

Distributed under the MIT License. See `LICENSE` for more information.
