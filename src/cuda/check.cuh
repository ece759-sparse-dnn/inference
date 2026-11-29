/**
 * CUDA error checking utilities
 */

#pragma once

#include <cuda_runtime.h>

#include <stdexcept>

namespace sdnn::cuda {

/**
 * Checks the value of a `cudaError_t`, possibly throwing a C++ exception.
 *
 * @param `error`   The CUDA error value to check against
 * @throws `std::runtime_error` if `error` is not `cudaSuccess`
 */
inline auto check(cudaError_t error) -> void {
  if (error != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(error));
  }
}

} // namespace sdnn::cuda
