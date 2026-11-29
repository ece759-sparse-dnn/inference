/**
 * Double-buffered on-device activations for layer-by-layer inference
 */

#pragma once

#include "device_buffer.cuh"
#include "device_views.cuh"

#include <sdnn/dense.hpp>

#include <cstdint>
#include <stdexcept>
#include <utility>

namespace sdnn::cuda {

/**
 * An input/output pair of on-device activation matrices.
 */
class DeviceActivations {
public:
  /**
   * Allocates both buffers and uploads `images` as the first input.
   *
   * @throws if allocation or upload fails
   */
  explicit DeviceActivations(const Dense &images)
      : in_{images.size()}, out_{images.size()}, capacity_{images.rows},
        rows_{images.rows}, cols_{images.cols} {
    in_.upload(images.values);
  }

  /**
   * @returns a non-owning immutable view of the input activations
   */
  auto in() const -> ActivationsView {
    return {.rows = rows_, .cols = cols_, .values = in_.span()};
  }

  /**
   * @returns a non-owning mutable view of the output activations
   */
  auto out() -> ActivationsRef {
    return {.rows = rows_, .cols = cols_, .values = out_.span()};
  }

  /**
   * @returns the number of rows in use
   */
  auto rows() const -> std::int32_t { return rows_; }

  /**
   * Shrinks the number of rows in use
   *
   * @throws if `rows` is negative or exceeds the allocated rows
   */
  auto set_rows(std::int32_t rows) -> void {
    if (rows < 0 || rows > capacity_) {
      throw std::out_of_range("rows exceed allocated activations");
    }
    rows_ = rows;
  }

  /**
   * Swaps the input and output buffer references.
   */
  auto swap() -> void { std::swap(in_, out_); }

private:
  DeviceBuffer<float> in_;    /**< The input activations buffer */
  DeviceBuffer<float> out_;   /**< The output activations buffer */
  std::int32_t capacity_ = 0; /**< The number of rows allocated */
  std::int32_t rows_ = 0;     /**< The number of rows in use */
  std::int32_t cols_ = 0;     /**< The number of columns (neurons) */
};

} // namespace sdnn::cuda
