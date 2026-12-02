/**
 * Getting a dataset onto the device, ready for the first layer
 */

#pragma once

#include "device_activations.cuh"
#include "device_ell.cuh"
#include "phase_timeline.cuh"

#include <sdnn/dataset.hpp>
#include <sdnn/dense.hpp>
#include <sdnn/ell.hpp>

#include <cstddef>
#include <utility>

namespace sdnn::cuda {

/**
 * Network weights and image activations on the device.
 */
struct DeviceInputs {
  DeviceEllLayers weights; /**< ELL of each layer's transpose */
  DeviceActivations acts;  /**< The images as the first layer's input */
};

/**
 * Converts the first `num_layers` layers to ELL and the images to dense on
 * the host, then uploads both. Marks the "convert" and "upload" phases.
 *
 * @throws if conversion, allocation or upload fails
 */
inline auto setup_on_host(const Dataset &d, std::size_t num_layers,
                          PhaseTimeline &timeline) -> DeviceInputs {
  timeline.mark("convert");
  const auto host_weights = ell::from_transpose(d.layers, num_layers);
  timeline.mark("upload");
  DeviceEllLayers weights(host_weights);

  timeline.mark("convert");
  const auto host_images = dense::from_csr(d.images);
  timeline.mark("upload");
  DeviceActivations acts(host_images);

  // Uploads are synchronous, so the host copies can go out of scope here.
  return {std::move(weights), std::move(acts)};
}

} // namespace sdnn::cuda
