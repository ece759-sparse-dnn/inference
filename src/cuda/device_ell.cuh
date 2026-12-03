/**
 *
 */

#pragma once

#include "device_buffer.cuh"
#include "device_views.cuh"

#include <sdnn/ell.hpp>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace sdnn::cuda {

/**
 * A container for storing ELL-formatted neural network layers on device.
 */
struct DeviceEllLayers {
  std::int32_t neurons = 0;    /**< The number of neurons for each layer */
  std::int32_t width = 0;      /**< The maximum number of nonzero in any row */
  std::int32_t num_layers = 0; /**< The number of layers in the network */
  DeviceBuffer<std::int32_t> indices; /**< The on-device buffer for indices */
  DeviceBuffer<float> values; /**< The on-device buffer for network weights */

  /**
   * Creates a `DeviceEllLayers` from a host's `EllLayers`.
   *
   * @param `host`  The Ell-formatted layers stored on host
   * @throws if `upload()` fails to upload index or value data
   */
  explicit DeviceEllLayers(const EllLayers &host)
      : neurons{host.neurons}, width{host.width}, num_layers{host.num_layers},
        indices{host.indices.size()}, values{host.values.size()} {
    indices.upload(host.indices);
    values.upload(host.values);
  }

  /**
   * Allocates `num_layers` layers without filling them.
   *
   * @throws if allocation fails
   */
  DeviceEllLayers(std::int32_t neurons, std::int32_t width,
                  std::int32_t num_layers)
      : neurons{neurons}, width{width}, num_layers{num_layers},
        indices{total(neurons, width, num_layers)},
        values{total(neurons, width, num_layers)} {}

  /**
   * The number of values stored in a single layer.
   */
  auto layer_size() const -> std::size_t {
    return static_cast<std::size_t>(neurons) * static_cast<std::size_t>(width);
  }

  /**
   * Returns a non-owning view of a layer's data.
   *
   * @param `layer_idx` The layer to return a view for
   * @throws if `layer_idx` is out of range
   * @returns an `EllView` referencing the desired layer
   */
  auto layer(std::size_t layer_idx) const -> EllView {
    if (layer_idx >= static_cast<std::size_t>(num_layers)) {
      throw std::out_of_range("layer index out of range");
    }
    const auto offset = layer_size() * layer_idx;
    return {
        .rows = neurons,
        .width = width,
        .indices = indices.span().subspan(offset, layer_size()),
        .values = values.span().subspan(offset, layer_size()),
    };
  }

private:
  static auto total(std::int32_t neurons, std::int32_t width,
                    std::int32_t num_layers) -> std::size_t {
    return static_cast<std::size_t>(neurons) *
           static_cast<std::size_t>(width) *
           static_cast<std::size_t>(num_layers);
  }
};

} // namespace sdnn::cuda
