#include "cuda/check.cuh"
#include "cuda/device_activations.cuh"
#include "cuda/device_buffer.cuh"
#include "cuda/device_ell.cuh"
#include "cuda/device_views.cuh"
#include "cuda/kernels.cuh"
#include "sdnn/backend.hpp"
#include "sdnn/dense.hpp"
#include "sdnn/ell.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace sdnn {

namespace {

constexpr unsigned kBlockSize = 256;
constexpr std::int32_t kMaxGridY = 65535;

std::vector<std::int32_t> active_rows(cuda::ActivationsView y) {
  cuda::DeviceBuffer<std::int32_t> flags(y.rows);
  cuda::active_images_kernel<<<y.rows, kBlockSize>>>(y, flags.span());
  cuda::check(cudaGetLastError());
  std::vector<std::int32_t> active(y.rows);
  flags.download(active);
  std::vector<std::int32_t> ids;
  for (std::int32_t i = 0; i < y.rows; ++i) {
    if (active[i]) {
      ids.push_back(i);
    }
  }
  return ids;
}

} // namespace

std::vector<std::int32_t> infer_cuda(const Dataset &d, int layers,
                                     const InferOptions &options) {
  const auto after_layer = options.cuda.compact_after;
  if (after_layer < 0 || (after_layer > 0 && after_layer >= layers)) {
    throw std::invalid_argument("compaction must precede the final layer");
  }
  const auto num_layers = static_cast<std::size_t>(layers);
  const auto neurons = d.layers.neurons;
  const auto rows = d.images.rows;

  if (d.images.cols != neurons) {
    throw std::invalid_argument("image width must match neuron count");
  }
  if (rows > kMaxGridY) {
    throw std::invalid_argument("too many images for a single launch");
  }
  if (rows == 0 || neurons == 0) {
    return {};
  }

  const cuda::DeviceEllLayers weights(
      ell::from_transpose(d.layers, num_layers));

  cuda::DeviceActivations acts(dense::from_csr(d.images));

  const dim3 block(kBlockSize);
  const auto blocks =
      (static_cast<unsigned>(neurons) + kBlockSize - 1) / kBlockSize;
  std::vector<std::int32_t> original_ids;
  cuda::DeviceBuffer<std::int32_t> ids(0);

  for (std::size_t l{}; l < num_layers; ++l) {
    if (after_layer > 0 && l == static_cast<std::size_t>(after_layer)) {
      // Snapshot before set_rows() so the source keeps its full row count.
      const auto src = acts.in();
      original_ids = active_rows(src);
      if (original_ids.empty()) {
        return {};
      }
      if (original_ids.size() < static_cast<std::size_t>(acts.rows())) {
        ids = cuda::DeviceBuffer<std::int32_t>(original_ids.size());
        ids.upload(original_ids);
        acts.set_rows(static_cast<std::int32_t>(original_ids.size()));
        // Pack into the unused output buffer so unread source rows cannot be
        // overwritten.
        cuda::gather_rows_kernel<<<acts.rows(), block>>>(src, ids.span(),
                                                         acts.out());
        cuda::check(cudaGetLastError());
        acts.swap();
      }
    }
    const dim3 grid(blocks, static_cast<unsigned>(acts.rows()));
    cuda::ell_relu_kernel<<<grid, block>>>(d.ymax, d.bias, weights.layer(l),
                                           acts.in(), acts.out());
    cuda::check(cudaGetLastError());
    acts.swap();
  }

  auto result = active_rows(acts.in());
  if (!original_ids.empty()) {
    for (auto &id : result) {
      id = original_ids[id];
    }
  }
  return result;
}

} // namespace sdnn
