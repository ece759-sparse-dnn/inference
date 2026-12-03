/**
 * Double-buffered on-device activations for layer-by-layer inference
 */

#pragma once

#include "device_buffer.cuh"
#include "device_views.cuh"

#include <sdnn/dense.hpp>

#include <cstddef>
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
   * Allocates both buffers for up to `capacity` rows of `cols` values. No rows
   * are in use until `reset` or `load`.
   *
   * @throws if allocation fails
   */
  DeviceActivations(std::int32_t capacity, std::int32_t cols)
      : in_{elements(capacity, cols)}, out_{elements(capacity, cols)},
        capacity_{capacity}, cols_{cols} {}

  /**
   * Allocates both buffers and uploads `images` as the first input.
   *
   * @throws if allocation or upload fails
   */
  explicit DeviceActivations(const Dense &images)
      : DeviceActivations(images.rows, images.cols) {
    load(images);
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
   * @returns the number of rows allocated
   */
  auto capacity() const -> std::int32_t { return capacity_; }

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
   * Starts a new pass with `rows` input rows, for the caller to fill.
   *
   * @returns a mutable view of the input rows
   * @throws if `rows` is negative or exceeds the allocated rows
   */
  auto reset(std::int32_t rows) -> ActivationsRef {
    set_rows(rows);
    return {.rows = rows_,
            .cols = cols_,
            .values = in_.span().first(elements(rows_, cols_))};
  }

  /**
   * Starts a new pass with `images` as the input.
   *
   * @throws if `images` doesn't fit or the upload fails
   */
  auto load(const Dense &images) -> void {
    if (images.cols != cols_) {
      throw std::invalid_argument("image width must match activations");
    }
    reset(images.rows);
    in_.upload_prefix(images.values);
  }

  /**
   * Swaps the input and output buffer references.
   */
  auto swap() -> void { std::swap(in_, out_); }

private:
  static auto elements(std::int32_t rows, std::int32_t cols) -> std::size_t {
    return static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
  }

  DeviceBuffer<float> in_;    /**< The input activations buffer */
  DeviceBuffer<float> out_;   /**< The output activations buffer */
  std::int32_t capacity_ = 0; /**< The number of rows allocated */
  std::int32_t rows_ = 0;     /**< The number of rows in use */
  std::int32_t cols_ = 0;     /**< The number of columns (neurons) */
};

} // namespace sdnn::cuda
