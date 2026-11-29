#pragma once

#include <cuda/std/span>

#include <cstdint>

namespace sdnn::cuda {

/**
 * A non-owning view into a layer of an on-device `DeviceEllLayers`.
 */
struct EllView {
  std::int32_t rows = 0;
  std::int32_t width = 0;
  ::cuda::std::span<const std::int32_t> indices;
  ::cuda::std::span<const float> values;
};

/**
 * A non-owning immutable view into an on-device activations matrix.
 */
struct ActivationsView {
  std::int32_t rows = 0;
  std::int32_t cols = 0;
  ::cuda::std::span<const float> values;
};

/**
 * A non-owning mutable view into an on-device activations matrix.
 */
struct ActivationsRef {
  std::int32_t rows = 0;
  std::int32_t cols = 0;
  ::cuda::std::span<float> values;
};

} // namespace sdnn::cuda
