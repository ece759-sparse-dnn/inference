#include "cuda/check.cuh"
#include "cuda/compaction.cuh"
#include "cuda/kernels.cuh"
#include "cuda/phase_timeline.cuh"
#include "cuda/setup.cuh"
#include "sdnn/backend.hpp"
#include "sdnn/phases.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace sdnn {

namespace {

constexpr std::int32_t kMaxGridY = 65535;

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

  // The first CUDA call in a process creates the context, which takes 100+
  // ms. Forcing it here gives it its own phase instead of inflating "upload".
  // It is a host-side cost with no events yet, so it uses the host clock.
  const auto init_start = std::chrono::steady_clock::now();
  cuda::check(cudaFree(nullptr));
  const std::chrono::duration<double, std::milli> init =
      std::chrono::steady_clock::now() - init_start;
  record_phase(options, "init", init.count());

  // Phases from here on: convert (CPU: CSR to ELL and to dense), upload
  // (cudaMalloc + host-to-device copies), layers (the layer kernels), compact
  // (row compaction, if enabled) and result (finding the active rows and
  // copying them back).
  cuda::PhaseTimeline timeline(options);
  auto [weights, acts] = cuda::setup_on_host(d, num_layers, timeline);

  timeline.mark("layers");

  const dim3 block(cuda::kBlockSize);
  const auto blocks = (static_cast<unsigned>(neurons) + cuda::kBlockSize - 1) /
                      cuda::kBlockSize;
  cuda::RowCompactor compactor;

  for (std::size_t l{}; l < num_layers; ++l) {
    if (after_layer > 0 && l == static_cast<std::size_t>(after_layer)) {
      timeline.mark("compact");
      if (!compactor.compact(acts)) {
        timeline.finish();
        return {};
      }
      timeline.mark("layers");
    }
    const dim3 grid(blocks, static_cast<unsigned>(acts.rows()));
    cuda::ell_relu_kernel<<<grid, block>>>(d.ymax, d.bias, weights.layer(l),
                                           acts.in(), acts.out());
    cuda::check(cudaGetLastError());
    acts.swap();
  }

  timeline.mark("result");
  auto result = compactor.to_original(cuda::active_rows(acts.in()));
  timeline.finish();
  return result;
}

} // namespace sdnn
