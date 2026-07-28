#pragma once

#include <cuda_dl/core/host_pinned_buffer.cuh>

namespace cuda_dl::core {

template <typename T>
using PinnedHostBuffer = HostPinnedBuffer<T>;

} // namespace cuda_dl::core
