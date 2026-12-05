/**
 * Runtime configuration structures for all backends
 */

#pragma once

#include <array>
#include <string_view>

namespace sdnn {

/// Where a step runs
enum class Where { host, gpu };

/// The kernel that computes one layer
enum class CudaKernel {
  ell,   /**< One thread per (neuron, image group), activations from global */
  tiled, /**< A block stages its images' activations in shared memory */
};

/// The `cuda.images_per_thread` values the layer kernel is instantiated for
inline constexpr std::array kImagesPerThread{1, 2, 4, 8};

/**
 * @returns whether the layer kernel is instantiated for `k` images per thread
 */
constexpr auto supported_images_per_thread(int k) -> bool {
  for (const int supported : kImagesPerThread) {
    if (k == supported) {
      return true;
    }
  }
  return false;
}

/// CUDA's limit on `gridDim.y`. Defined here rather than in kernels.cuh so
/// that option validation, which is plain C++, can use it.
inline constexpr int kMaxGridY = 65535;

/// The largest `cuda.warp_rows`: the warp kernel's grid has one y-block per
/// row
inline constexpr int kMaxWarpRows = kMaxGridY;

struct CudaOptions {
  /// Where CSR inputs are converted to dense images and ELL weights
  Where setup = Where::host;

  /// Images processed per pass through all layers,
  /// 0 for the most that fit in free GPU memory (all images if they fit)
  int batch = 0;

  /// Whether layer weights are copied to the GPU while earlier layers run,
  /// instead of all being resident before the first layer
  bool stream_weights = false;

  /// The layer kernel
  CudaKernel kernel = CudaKernel::ell;

  /// With `kernel = tiled`, layers whose tiled grid (one block per
  /// `images_per_thread` rows) would have fewer blocks than this use the ell
  /// kernel instead, which keeps the GPU busy once compaction or dedup leaves
  /// few rows. 0 for one block per SM; 1 to always use the tiled kernel.
  int tiled_min_blocks = 0;

  /// Images each thread computes (thread coarsening)
  int images_per_thread = 1;

  /// Layer after which row compaction occurs,
  /// 0 if disabled
  int compact_after = 0;

  /// Layers between later compactions after the first,
  /// 0 to compact only once
  int compact_every = 0;

  /// Where the compacted row list is built
  Where compact_on = Where::host;

  /// Layers between row deduplications, 0 if disabled
  int dedup_every = 0;

  /// Whether the dedup interval adapts to how many rows are merged
  bool dedup_backoff = false;

  /// Layers with at most this many rows use one warp per neuron,
  /// 0 to always use one thread per neuron
  int warp_rows = 0;
};

struct PhaseTimes; // sdnn/phases.hpp

struct InferOptions {
  /// Runtime configuration for CUDA backends
  CudaOptions cuda;

  /// Output, not configuration: if non-null, the backend records how long
  /// each of its phases took (setup, transfers, kernels). Set by sdnn_run
  /// --phases, never by --set. Backends that record nothing just ignore it.
  PhaseTimes *phases = nullptr;
};

/**
 * Sets the option named by a dotted key, e.g. "cuda.compact_after".
 *
 * @throws `std::invalid_argument` if `key` is unknown or `value` is malformed
 * @throws `sdnn::not_implemented` if `value` asks for behavior that no
 *         backend implements yet
 */
void set_option(InferOptions &options, std::string_view key,
                std::string_view value);

/**
 * Checks `cuda` as a whole for a run of `layers` layers: every value in range,
 * and the options that depend on each other (`compact_every` needs
 * `compact_after`, which must precede the last layer). Presets skip
 * `set_option`, so the CUDA backend calls this before every run.
 *
 * @throws `std::invalid_argument` naming the first violated rule
 */
void validate(const CudaOptions &cuda, int layers);

} // namespace sdnn
