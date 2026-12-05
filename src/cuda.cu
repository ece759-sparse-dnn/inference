#include "cuda/check.cuh"
#include "cuda/compaction.cuh"
#include "cuda/kernels.cuh"
#include "cuda/phase_timeline.cuh"
#include "cuda/setup.cuh"
#include "cuda/weight_stream.cuh"
#include "sdnn/backend.hpp"
#include "sdnn/config.hpp"
#include "sdnn/csr.hpp"
#include "sdnn/phases.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace sdnn {

namespace {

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

/// The share of free device memory the automatic batch size uses. The rest
/// is left for CUB's fixed-size temporaries, fragmentation and the driver.
constexpr double kUsableMemory = 0.9;

/**
 * @returns the largest number of nonzeros in any batch of `batch` images
 */
auto max_batch_nonzeros(const Csr &images, std::int64_t batch)
    -> std::int64_t {
  std::int64_t most = 0;
  for (std::int64_t first = 0; first < images.rows; first += batch) {
    const auto last = std::min<std::int64_t>(first + batch, images.rows);
    most = std::max<std::int64_t>(most,
                                  images.indptr[static_cast<std::size_t>(last)] -
                                      images.indptr[static_cast<std::size_t>(first)]);
  }
  return most;
}

/**
 * @returns the images per pass through all layers: `cuda.batch` if set,
 * otherwise the most that fit in free device memory once the weights are
 * resident (all images if they fit)
 * @throws `std::invalid_argument` if `cuda.batch` is too large for one
 * launch, `std::runtime_error` if not even one image fits
 */
auto batch_size(const CudaOptions &cuda, const Csr &images, int per_thread)
    -> std::int32_t {
  const auto launch_max = cuda::max_rows_per_launch(per_thread);
  if (cuda.batch > 0) {
    const auto batch = std::min(cuda.batch, images.rows);
    if (batch > launch_max) {
      throw std::invalid_argument("too many images for a single launch");
    }
    return batch;
  }

  std::size_t free = 0;
  std::size_t total = 0;
  cuda::check(cudaMemGetInfo(&free, &total));
  const auto budget =
      static_cast<std::int64_t>(static_cast<double>(free) * kUsableMemory);
  // Two activation rows plus the `RowCompactor` buffers, per image
  const auto per_row = static_cast<std::int64_t>(
      2 * sizeof(float) * static_cast<std::size_t>(images.cols) +
      cuda::RowCompactor::bytes_per_row(cuda.compact_on));
  auto batch = std::min<std::int64_t>(
      {static_cast<std::int64_t>(images.rows), launch_max, budget / per_row});
  // GPU setup also holds a batch's CSR on the device while densifying it.
  const auto csr_bytes = [&](std::int64_t b) {
    return max_batch_nonzeros(images, b) *
               static_cast<std::int64_t>(sizeof(std::int32_t) + sizeof(float)) +
           (b + 1) * static_cast<std::int64_t>(sizeof(std::int32_t));
  };
  while (cuda.setup == Where::gpu && batch > 0 &&
         batch * per_row + csr_bytes(batch) > budget) {
    batch -= std::max<std::int64_t>(1, batch / 8);
  }
  if (batch < 1) {
    throw std::runtime_error("not enough GPU memory for one image");
  }
  return static_cast<std::int32_t>(batch);
}

/**
 * All layers' weights resident on the device, behind the same interface as
 * `cuda::WeightStream`.
 */
struct ResidentWeights {
  const cuda::DeviceEllLayers &weights;

  auto begin() -> void {}
  auto layer(std::size_t l) const -> cuda::EllView { return weights.layer(l); }
  auto done(std::size_t) -> void {}
};

/**
 * @throws `std::runtime_error` if the first `num_layers` layers' ELL weights
 * can't fit in free device memory, suggesting weight streaming
 */
auto require_weights_fit(const CsrLayers &layers, std::size_t num_layers)
    -> void {
  std::size_t free = 0;
  std::size_t total = 0;
  cuda::check(cudaMemGetInfo(&free, &total));
  // ELL stores an index and a value per nonzero
  const auto need = static_cast<double>(num_layers) *
                    static_cast<double>(layers.nnz_per_layer) *
                    (sizeof(std::int32_t) + sizeof(float));
  if (need > static_cast<double>(free) * kUsableMemory) {
    constexpr double kGb = 1e9;
    throw std::runtime_error(
        "weights need " + std::to_string(need / kGb) + " GB but " +
        std::to_string(static_cast<double>(free) / kGb) +
        " GB of GPU memory is free; use --set cuda.stream_weights=1");
  }
}

/**
 * Runs every layer over the images loaded in `acts`, reusing `compactor`'s
 * buffers. `Weights` provides
 * `begin()`, `layer(l)` and `done(l)` (`ResidentWeights` or
 * `cuda::WeightStream`).
 *
 * @returns the active images, ascending, numbered from 0 within the batch
 */
template <typename Weights>
auto infer_batch(const Dataset &d, Weights &weights,
                 cuda::DeviceActivations &acts, cuda::RowCompactor &compactor,
                 std::size_t num_layers, const CudaOptions &cuda_options,
                 cuda::PhaseTimeline &timeline) -> std::vector<std::int32_t> {
  const auto per_thread = cuda_options.images_per_thread;
  compactor.reset(acts.rows());
  // Streamed weights start copying the first layers here.
  timeline.mark("upload");
  weights.begin();

  timeline.mark("layers");

  const auto blocks = cuda::blocks_for(d.layers.neurons);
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
        return {};
      }
      schedule.deduped(l, before, acts.rows());
      timeline.mark("layers");
    } else if (schedule.compact_at(l)) {
      timeline.mark("compact");
      if (!compactor.compact(acts)) {
        return {};
      }
      timeline.mark("layers");
    }
    const auto summary = summary_for(l + 1);
    compactor.begin_summary(acts.rows(), summary);
    // One wait per layer, before either kernel reads the slot
    const auto layer = weights.layer(l);
    if (acts.rows() <= cuda_options.warp_rows) {
      cuda::launch_ell_relu_warp(summary, d.ymax, d.bias, layer, acts.in(),
                                 compactor.take_input_rows(), acts.out(),
                                 compactor.hashes(), compactor.active());
    } else {
      cuda::launch_ell_relu(per_thread, summary, blocks, d.ymax, d.bias, layer,
                            acts.in(), compactor.take_input_rows(), acts.out(),
                            compactor.hashes(), compactor.active());
    }
    weights.done(l);
    acts.swap();
  }

  timeline.mark("result");
  if (num_layers == 0) {
    compactor.summarize_active(acts.in());
  }
  // After dedup several images can share a row.
  return cuda_options.dedup_every > 0
             ? compactor.active_images(acts.rows())
             : compactor.to_original(compactor.flagged_rows(acts.rows()));
}

} // namespace

std::vector<std::int32_t> infer_cuda(const Dataset &d, int layers,
                                     const InferOptions &options) {
  const auto &cuda_options = options.cuda;
  validate(cuda_options, layers);
  const auto per_thread = cuda_options.images_per_thread;
  const auto num_layers = static_cast<std::size_t>(layers);
  const auto neurons = d.layers.neurons;
  const auto rows = d.images.rows;

  if (d.images.cols != neurons) {
    throw std::invalid_argument("image width must match neuron count");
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

  // Phases from here on: convert (CSR to ELL and to dense, on the host or the
  // GPU per cuda.setup), upload (cudaMalloc + host-to-device copies), layers
  // (the layer kernels), compact (row compaction, if enabled), dedup (row
  // deduplication, if enabled) and result (finding the active rows and
  // copying them back). With batching, every phase but the weights' setup
  // repeats per batch and is summed.
  cuda::PhaseTimeline timeline(options);

  // Runs every batch with `weights`. Batches are sized after the weights are
  // set up, so auto batching sees the memory that's left.
  const auto run = [&](auto &weights) {
    const auto batch = batch_size(cuda_options, d.images, per_thread);
    timeline.mark("upload");
    cuda::DeviceActivations acts(batch, neurons);
    cuda::RowCompactor compactor(batch, cuda_options.compact_on);

    std::vector<std::int32_t> result;
    for (std::int32_t first = 0; first < rows; first += batch) {
      const auto count = std::min(batch, rows - first);
      cuda::load_images(cuda_options.setup,
                        cuda::csr_rows(d.images, first, count), acts,
                        timeline);
      for (const auto image : infer_batch(d, weights, acts, compactor,
                                          num_layers, cuda_options, timeline)) {
        result.push_back(first + image);
      }
    }
    return result;
  };

  std::vector<std::int32_t> result;
  if (cuda_options.stream_weights) {
    // Two layers on the device; each batch streams every layer again. Copy
    // waits show up in "layers".
    timeline.mark("upload");
    cuda::WeightStream weights(d.layers, num_layers, cuda_options.setup);
    result = run(weights);
    weights.check_valid();
  } else {
    require_weights_fit(d.layers, num_layers);
    const auto resident = cuda::setup_weights(cuda_options.setup, d.layers,
                                              num_layers, timeline);
    ResidentWeights weights{resident};
    result = run(weights);
  }
  timeline.finish();
  return result;
}

} // namespace sdnn
