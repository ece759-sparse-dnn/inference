/**
 * RAII-style memory management across device-host boundaries
 */

#pragma once

#include "check.cuh"

#include <cuda/std/span>

#include <cstddef>
#include <span>
#include <stdexcept>
#include <utility>

namespace sdnn::cuda {

/**
 * A generic, RAII-style container to handle memory management across
 * host-device boundary with exclusive ownership semantics.
 */
template <typename T> class DeviceBuffer {
public:
  using value_type = T;

  /**
   * Creates a `DeviceBuffer` that can store `size` elements.
   *
   * @param `size`  The number of elements to allocate for
   * @throws if `cudaMalloc()` fails
   */
  explicit DeviceBuffer(std::size_t size) : size_{size} {
    check(cudaMalloc(&dev_ptr_, sizeof(T) * size_));
  }

  DeviceBuffer(const DeviceBuffer &) = delete;

  auto operator=(const DeviceBuffer &) -> DeviceBuffer & = delete;

  DeviceBuffer(DeviceBuffer &&other) noexcept
      : dev_ptr_{std::exchange(other.dev_ptr_, nullptr)},
        size_{std::exchange(other.size_, 0)} {}

  auto operator=(DeviceBuffer &&other) noexcept -> DeviceBuffer & {
    if (this != &other) {
      cudaFree(dev_ptr_);
      dev_ptr_ = std::exchange(other.dev_ptr_, nullptr);
      size_ = std::exchange(other.size_, 0);
    }
    return *this;
  }

  ~DeviceBuffer() { cudaFree(dev_ptr_); }

  /**
   * Loads element values from host to device.
   *
   * @param `data`  A view of element values to upload
   * @throws if one of the following occur
   * - `data.size()` and buffer size mismatch
   * - `cudaMemcpy` fails to copy data to device
   */
  auto upload(std::span<const T> data) -> void {
    if (data.size() != size_) {
      throw std::invalid_argument("upload size must match buffer size");
    }
    check(cudaMemcpy(dev_ptr_, data.data(), sizeof(T) * size_,
                     cudaMemcpyHostToDevice));
  }

  /**
   * Loads element values from device to host.
   *
   * @param `data`  A mutable view to download values to
   * @throws if one of the following occur
   * - `data.size()` and buffer size mismatch
   * - `cudaMemcpy` fails to copy data to host
   */
  auto download(std::span<T> data) const -> void {
    if (data.size() != size_) {
      throw std::invalid_argument("download size must match buffer size");
    }
    check(cudaMemcpy(data.data(), dev_ptr_, sizeof(T) * size_,
                     cudaMemcpyDeviceToHost));
  }

  /**
   * Loads `data` into the first `data.size()` elements.
   *
   * @throws if `data` is larger than the buffer or the copy fails
   */
  auto upload_prefix(std::span<const T> data) -> void {
    if (data.size() > size_) {
      throw std::invalid_argument("upload larger than buffer");
    }
    if (!data.empty()) {
      check(cudaMemcpy(dev_ptr_, data.data(), sizeof(T) * data.size(),
                       cudaMemcpyHostToDevice));
    }
  }

  /**
   * Copies the first `data.size()` elements to `data`.
   *
   * @throws if `data` is larger than the buffer or the copy fails
   */
  auto download_prefix(std::span<T> data) const -> void {
    if (data.size() > size_) {
      throw std::invalid_argument("download larger than buffer");
    }
    if (!data.empty()) {
      check(cudaMemcpy(data.data(), dev_ptr_, sizeof(T) * data.size(),
                       cudaMemcpyDeviceToHost));
    }
  }

  auto data() -> T * { return dev_ptr_; }
  auto data() const -> const T * { return dev_ptr_; }

  auto size() const -> std::size_t { return size_; }

  /**
   * @returns   A mutable view of on-device elements.
   */
  auto span() -> ::cuda::std::span<T> { return {dev_ptr_, size_}; }

  /**
   * @returns   An immutable view of on-device elements.
   */
  auto span() const -> ::cuda::std::span<const T> { return {dev_ptr_, size_}; }

private:
  T *dev_ptr_ = nullptr; /**< The address where elements are stored on device */
  std::size_t size_ = 0; /**< The number of elements stored on device */
};

} // namespace sdnn::cuda
