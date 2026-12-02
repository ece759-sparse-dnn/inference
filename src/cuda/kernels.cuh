#pragma once

#include "device_views.cuh"

#include <cuda/std/span>

#include <cstdint>

namespace sdnn::cuda {

/// Threads per block for every kernel launch
inline constexpr unsigned kBlockSize = 256;

/**
 * Computes activations for a single layer.
 *
 * @param `ymax`    the ReLU ceiling
 * @param `bias`    the added bias for positive pre-activation values
 * @param `layer`   the layer to compute activations for
 * @param `yin`     the input activation values
 * @param `yout`    the buffer to store computed activations into
 */
__global__ auto ell_relu_kernel(float ymax, float bias, EllView layer,
                                ActivationsView yin, ActivationsRef yout)
    -> void;

/**
 * Determines which images are still active.
 *
 * @param `y`       the desired activations matrix
 * @param `active`  the output buffer for whether images are active
 */
__global__ auto active_images_kernel(ActivationsView y,
                                     ::cuda::std::span<std::int32_t> active)
    -> void;

/**
 * @param `src`
 * @param `ids`
 * @param `dst`
 */
__global__ auto gather_rows_kernel(ActivationsView src,
                                   ::cuda::std::span<const std::int32_t> ids,
                                   ActivationsRef dst) -> void;

} // namespace sdnn::cuda
