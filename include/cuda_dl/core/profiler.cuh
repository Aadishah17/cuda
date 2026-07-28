#pragma once

#include <cuda_dl/core/cuda_error.cuh>
#include <cuda_dl/core/cuda_event_timer.cuh>

#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cuda_dl::core {

struct ProfileRecord {
    std::string name;
    float kernel_time_ms{0.0f};
    float host_api_time_ms{0.0f};
    std::size_t memory_bytes{0};
    double memory_bandwidth_gbs{0.0};
    double gflops{0.0};
    float occupancy_percentage{0.0f};
};

class Profiler {
public:
    Profiler() = default;

    static Profiler& instance()
    {
        static Profiler profiler_instance;
        return profiler_instance;
    }

    void enable() noexcept
    {
        enabled_ = true;
    }

    void disable() noexcept
    {
        enabled_ = false;
    }

    bool is_enabled() const noexcept
    {
        return enabled_;
    }

    void record(ProfileRecord rec)
    {
        if (!enabled_) {
            return;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        records_.push_back(std::move(rec));
    }

    void clear()
    {
        std::lock_guard<std::mutex> lock(mutex_);
        records_.clear();
    }

    const std::vector<ProfileRecord>& records() const noexcept
    {
        return records_;
    }

    void export_csv(const std::string& filepath) const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        std::ofstream out(filepath);
        if (!out.is_open()) {
            throw std::runtime_error("Failed to open file for CSV export: " + filepath);
        }

        out << "Operation,KernelTimeMs,HostApiTimeMs,MemoryBytes,MemoryBandwidthGBs,GFLOPS,OccupancyPercent\n";
        out << std::fixed << std::setprecision(4);

        for (const auto& r : records_) {
            out << '"' << r.name << "\","
                << r.kernel_time_ms << ','
                << r.host_api_time_ms << ','
                << r.memory_bytes << ','
                << r.memory_bandwidth_gbs << ','
                << r.gflops << ','
                << r.occupancy_percentage << '\n';
        }
        out.close();
    }

    void print_summary() const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        std::cout << "\n=== Profiler Execution Summary ===" << std::endl;
        std::cout << std::left << std::setw(28) << "Operation"
                  << std::setw(14) << "Kernel (ms)"
                  << std::setw(14) << "Host API (ms)"
                  << std::setw(14) << "BW (GB/s)"
                  << std::setw(14) << "GFLOPS"
                  << std::setw(12) << "Occupancy" << std::endl;
        std::cout << std::string(96, '-') << std::endl;

        std::cout << std::fixed << std::setprecision(2);
        for (const auto& r : records_) {
            std::cout << std::left << std::setw(28) << r.name
                      << std::setw(14) << r.kernel_time_ms
                      << std::setw(14) << r.host_api_time_ms
                      << std::setw(14) << r.memory_bandwidth_gbs
                      << std::setw(14) << r.gflops
                      << r.occupancy_percentage << "%" << std::endl;
        }
    }

private:
    bool enabled_{true};
    mutable std::mutex mutex_;
    std::vector<ProfileRecord> records_;
};

class ProfileScope {
public:
    explicit ProfileScope(
        std::string name,
        const std::size_t memory_bytes = 0,
        const double total_ops = 0.0,
        const float occupancy_pct = 0.0f,
        const cudaStream_t stream = nullptr)
        : name_(std::move(name))
        , memory_bytes_(memory_bytes)
        , total_ops_(total_ops)
        , occupancy_pct_(occupancy_pct)
        , stream_(stream)
    {
        if (Profiler::instance().is_enabled()) {
            host_start_ = std::chrono::high_resolution_clock::now();
            start_event_.record(stream_);
        }
    }

    ~ProfileScope()
    {
        if (Profiler::instance().is_enabled()) {
            stop_event_.record(stream_);
            const auto host_end = std::chrono::high_resolution_clock::now();
            stop_event_.synchronize();

            const float kernel_ms = elapsed_milliseconds(start_event_, stop_event_);
            const float host_ms = std::chrono::duration<float, std::milli>(host_end - host_start_).count();

            double bw_gbs = 0.0;
            if (memory_bytes_ > 0 && kernel_ms > 0.0f) {
                bw_gbs = (static_cast<double>(memory_bytes_) / (kernel_ms * 1.0e-3)) / 1.0e9;
            }

            double gflops = 0.0;
            if (total_ops_ > 0.0 && kernel_ms > 0.0f) {
                gflops = (total_ops_ / (kernel_ms * 1.0e-3)) / 1.0e9;
            }

            ProfileRecord rec;
            rec.name = name_;
            rec.kernel_time_ms = kernel_ms;
            rec.host_api_time_ms = host_ms;
            rec.memory_bytes = memory_bytes_;
            rec.memory_bandwidth_gbs = bw_gbs;
            rec.gflops = gflops;
            rec.occupancy_percentage = occupancy_pct_;

            Profiler::instance().record(std::move(rec));
        }
    }

    ProfileScope(const ProfileScope&) = delete;
    ProfileScope& operator=(const ProfileScope&) = delete;
    ProfileScope(ProfileScope&&) = delete;
    ProfileScope& operator=(ProfileScope&&) = delete;

private:
    std::string name_;
    std::size_t memory_bytes_{0};
    double total_ops_{0.0};
    float occupancy_pct_{0.0f};
    cudaStream_t stream_{nullptr};

    std::chrono::high_resolution_clock::time_point host_start_;
    CudaEvent start_event_;
    CudaEvent stop_event_;
};

} // namespace cuda_dl::core
