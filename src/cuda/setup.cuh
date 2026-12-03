/**
 * Getting a dataset onto the device, ready for the first layer
 *
 * Weights are set up once per inference; images are loaded one row range
 * (batch) at a time into a `DeviceActivations`. Each step runs either on the
 * host (convert there, upload the result) or on the GPU (upload CSR, convert
 * with kernels), per `cuda.setup`.
 */

#pragma once

#include "device_activations.cuh"
#include "device_ell.cuh"
#include "phase_timeline.cuh"

#include <sdnn/config.hpp>
#include <sdnn/csr.hpp>
#include <sdnn/dense.hpp>
#include <sdnn/ell.hpp>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace sdnn::cuda {

/**
 * @returns rows [`first`, `first + count`) of `csr` as a view. Its `indptr`
 * keeps absolute offsets into the full `indices` and `values`.
 * @throws if the range is out of bounds
 */
inline auto csr_rows(const Csr &csr, std::int32_t first, std::int32_t count)
    -> CsrView {
  if (first < 0 || count < 0 || first > csr.rows - count) {
    throw std::out_of_range("image rows out of range");
  }
  return {
      .rows = count,
      .cols = csr.cols,
      .indptr = std::span(csr.indptr)
                    .subspan(static_cast<std::size_t>(first),
                             static_cast<std::size_t>(count) + 1),
      .indices = csr.indices,
      .values = csr.values,
  };
}

/**
 * Builds the transposed ELL of the first `num_layers` layers on the device
 * from uploaded CSR. Produces the same layout, in the same order, as
 * `ell::from_transpose`. Marks the "upload" and "convert" phases.
 *
 * @throws `std::invalid_argument` if a layer is malformed or its columns have
 * different nonzero counts, or if allocation, upload or a launch fails
 */
auto weights_on_gpu(const CsrLayers &layers, std::size_t num_layers,
                    PhaseTimeline &timeline) -> DeviceEllLayers;

/**
 * Uploads the CSR `images` and scatters them into `acts` as its next input.
 * Marks the "upload" and "convert" phases.
 *
 * @throws `std::invalid_argument` if `images` is malformed, or if it doesn't
 * fit, or if allocation, upload or a launch fails
 */
auto load_images_on_gpu(CsrView images, DeviceActivations &acts,
                        PhaseTimeline &timeline) -> void;

/**
 * Converts the first `num_layers` layers to ELL on the host and uploads
 * them. Marks the "convert" and "upload" phases.
 *
 * @throws if conversion, allocation or upload fails
 */
inline auto weights_on_host(const CsrLayers &layers, std::size_t num_layers,
                            PhaseTimeline &timeline) -> DeviceEllLayers {
  timeline.mark("convert");
  const auto host_weights = ell::from_transpose(layers, num_layers);
  timeline.mark("upload");
  // The upload is synchronous, so the host copy can go out of scope here.
  return DeviceEllLayers(host_weights);
}

/**
 * Converts `images` to dense on the host and uploads them into `acts` as its
 * next input. Marks the "convert" and "upload" phases.
 *
 * @throws if conversion fails, `images` doesn't fit, or the upload fails
 */
inline auto load_images_on_host(CsrView images, DeviceActivations &acts,
                                PhaseTimeline &timeline) -> void {
  timeline.mark("convert");
  const auto host_images = dense::from_csr(images);
  timeline.mark("upload");
  acts.load(host_images);
}

/**
 * Sets up the first `num_layers` layers' weights where `where` says.
 */
inline auto setup_weights(Where where, const CsrLayers &layers,
                          std::size_t num_layers, PhaseTimeline &timeline)
    -> DeviceEllLayers {
  return where == Where::gpu ? weights_on_gpu(layers, num_layers, timeline)
                             : weights_on_host(layers, num_layers, timeline);
}

/**
 * Loads `images` into `acts` as its next input where `where` says.
 */
inline auto load_images(Where where, CsrView images, DeviceActivations &acts,
                        PhaseTimeline &timeline) -> void {
  if (where == Where::gpu) {
    load_images_on_gpu(images, acts, timeline);
  } else {
    load_images_on_host(images, acts, timeline);
  }
}

} // namespace sdnn::cuda
