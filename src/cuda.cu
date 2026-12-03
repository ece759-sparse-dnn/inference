#include "cuda/check.cuh"
#include "cuda/compaction.cuh"
#include "cuda/kernels.cuh"
#include "cuda/phase_timeline.cuh"
#include "cuda/setup.cuh"
#include "sdnn/backend.hpp"
#include "sdnn/phases.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace sdnn {

namespace {

constexpr std::int32_t kMaxGridY = 65535;

/**
 * Layers before which rows are compacted or deduplicated.
 */
class RowSchedule {
public:
  RowSchedule(const CudaOptions &cuda, std::size_t layers)
      : after_{static_cast<std::size_t>(cuda.compact_after)},
        every_{static_cast<std::size_t>(cuda.compact_every)},
        dedup_base_{static_cast<std::size_t>(cuda.dedup_every)},
        dedup_interval_{dedup_base_}, backoff_{cuda.dedup_backoff},
        never_{layers}, next_dedup_{dedup_base_ > 0 ? dedup_base_ : layers} {}

  auto compact_at(std::size_t l) const -> bool {
    return after_ > 0 && l >= after_ &&
           (l == after_ || (every_ > 0 && (l - after_) % every_ == 0));
  }

  auto dedup_at(std::size_t l) const -> bool { return l == next_dedup_; }

  /**
   * Schedules the next dedup. With backoff, the interval doubles while dedups
   * merge nothing and dedup stops at one row.
   */
  auto deduped(std::size_t l, std::int32_t before, std::int32_t after) -> void {
    if (backoff_) {
      if (after <= 1) {
        dedup_interval_ = never_;
      } else if (after == before) {
        dedup_interval_ = std::min(2 * dedup_interval_, never_);
      } else {
        dedup_interval_ = dedup_base_;
      }
    }
    next_dedup_ = std::min(l + dedup_interval_, never_);
  }

private:
  std::size_t after_;
  std::size_t every_;
  std::size_t dedup_base_;
  std::size_t dedup_interval_;
  bool backoff_;
  std::size_t never_;
  std::size_t next_dedup_;
};

} // namespace

std::vector<std::int32_t> infer_cuda(const Dataset &d, int layers,
                                     const InferOptions &options) {
  const auto &cuda_options = options.cuda;
  const auto after_layer = cuda_options.compact_after;
  if (after_layer < 0 || (after_layer > 0 && after_layer >= layers)) {
    throw std::invalid_argument("compaction must precede the final layer");
  }
  if (cuda_options.compact_every < 0 ||
      (cuda_options.compact_every > 0 && after_layer == 0)) {
    throw std::invalid_argument("compact_every needs compact_after");
  }
  if (cuda_options.dedup_every < 0) {
    throw std::invalid_argument("dedup_every must not be negative");
  }
  const auto per_thread = cuda_options.images_per_thread;
  if (!cuda::supported_images_per_thread(per_thread)) {
    throw std::invalid_argument("images_per_thread must be 1, 2, 4 or 8");
  }
  const auto num_layers = static_cast<std::size_t>(layers);
  const auto neurons = d.layers.neurons;
  const auto rows = d.images.rows;

  if (d.images.cols != neurons) {
    throw std::invalid_argument("image width must match neuron count");
  }
  if ((rows + per_thread - 1) / per_thread > kMaxGridY) {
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
  // (row compaction, if enabled), dedup (row deduplication, if enabled) and
  // result (finding the active rows and copying them back).
  cuda::PhaseTimeline timeline(options);
  auto [weights, acts] = cuda::setup_on_host(d, num_layers, timeline);
  cuda::RowCompactor compactor(rows, cuda_options.compact_on);

  timeline.mark("layers");

  const auto blocks = (static_cast<unsigned>(neurons) + cuda::kBlockSize - 1) /
                      cuda::kBlockSize;
  RowSchedule schedule(cuda_options, num_layers);
  // What a layer records for the step before layer `next`
  const auto summary_for = [&](std::size_t next) {
    if (schedule.dedup_at(next)) {
      return cuda::RowSummary::hash;
    }
    if (next == num_layers || schedule.compact_at(next)) {
      return cuda::RowSummary::active;
    }
    return cuda::RowSummary::none;
  };

  for (std::size_t l{}; l < num_layers; ++l) {
    // Dedup also drops all-zero rows, so it replaces a compaction at the same
    // layer.
    if (schedule.dedup_at(l)) {
      timeline.mark("dedup");
      const auto before = acts.rows();
      if (!compactor.dedup(acts)) {
        timeline.finish();
        return {};
      }
      schedule.deduped(l, before, acts.rows());
      timeline.mark("layers");
    } else if (schedule.compact_at(l)) {
      timeline.mark("compact");
      if (!compactor.compact(acts)) {
        timeline.finish();
        return {};
      }
      timeline.mark("layers");
    }
    const auto summary = summary_for(l + 1);
    compactor.begin_summary(acts.rows(), summary);
    cuda::launch_ell_relu(per_thread, summary, blocks, d.ymax, d.bias,
                          weights.layer(l), acts.in(),
                          compactor.take_input_rows(), acts.out(),
                          compactor.hashes(), compactor.active());
    acts.swap();
  }

  timeline.mark("result");
  if (num_layers == 0) {
    compactor.summarize_active(acts.in());
  }
  // After dedup several images can share a row.
  auto result =
      cuda_options.dedup_every > 0
          ? compactor.active_images(acts.rows())
          : compactor.to_original(compactor.flagged_rows(acts.rows()));
  timeline.finish();
  return result;
}

} // namespace sdnn
