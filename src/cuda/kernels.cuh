#pragma once

#include "device_views.cuh"

#include <sdnn/config.hpp>

#include <cuda/std/span>

#include <cstddef>
#include <cstdint>

namespace sdnn::cuda {

/// Threads per block for every kernel launch
inline constexpr unsigned kBlockSize = 256;

/**
 * @returns the blocks of `kBlockSize` threads that cover `n` elements, one
 * thread each
 */
constexpr auto blocks_for(std::int64_t n) -> unsigned {
  return static_cast<unsigned>((n + kBlockSize - 1) / kBlockSize);
}

/**
 * @returns the most rows one `launch_ell_relu` call can compute with `k`
 * images per thread: its grid has one y-block per `k` rows, and grid y is
 * capped at `kMaxGridY` (config.hpp)
 */
constexpr auto max_rows_per_launch(int k) -> std::int64_t {
  return std::int64_t{kMaxGridY} * k;
}

/**
 * What the layer kernel records about its output rows for the next
 * compaction or dedup.
 */
enum class RowSummary {
  none,
  active, /**< `active[r] = 1` if row r has a nonzero entry */
  hash,   /**< `active`, plus `hashes[r]`, a hash of row r's bits */
};

/**
 * Computes activations for a single layer. Each thread computes one output
 * neuron for `k` consecutive rows, reusing each loaded weight `k` times.
 * Output row r reads input row `in_rows[r]`, or row r if `in_rows` is empty.
 * `active` and `hashes` must be zeroed for `yout.rows` rows beforehand.
 *
 * The kernel template is launched here rather than from cuda.cu, since nvcc's
 * whole-program mode requires a template kernel to be launched from the file
 * that defines it.
 *
 * @param `k`              rows per thread, one of `kImagesPerThread`
 * @param `summary`        what to record about each output row
 * @param `neuron_blocks`  blocks along x: ceil(neurons / `kBlockSize`)
 * @param `ymax`           the ReLU ceiling
 * @param `bias`           the added bias for positive pre-activation values
 * @param `layer`          the layer to compute activations for
 * @param `yin`            the input activation values
 * @param `in_rows`        the input row of each output row, or empty
 * @param `yout`           the buffer to store `yout.rows` computed rows into
 * @param `hashes`         per output row, the row hash
 * @param `active`         per output row, the nonzero flag
 * @throws `std::invalid_argument` if `k` is not in `kImagesPerThread` or
 * `yout.rows` exceeds `max_rows_per_launch(k)`, or if the launch fails
 */
auto launch_ell_relu(int k, RowSummary summary, unsigned neuron_blocks,
                     float ymax, float bias, EllView layer, ActivationsView yin,
                     ::cuda::std::span<const std::int32_t> in_rows,
                     ActivationsRef yout,
                     ::cuda::std::span<std::uint64_t> hashes,
                     ::cuda::std::span<std::int32_t> active) -> void;

/**
 * `launch_ell_relu` for few rows: one warp per neuron and row, its lanes
 * loading the neuron's entries in parallel.
 *
 * @throws `std::invalid_argument` if `yout.rows` exceeds `kMaxWarpRows`
 * (config.hpp), or if the launch fails
 */
auto launch_ell_relu_warp(RowSummary summary, float ymax, float bias,
                          EllView layer, ActivationsView yin,
                          ::cuda::std::span<const std::int32_t> in_rows,
                          ActivationsRef yout,
                          ::cuda::std::span<std::uint64_t> hashes,
                          ::cuda::std::span<std::int32_t> active) -> void;

/// Threads per block in the tiled layer kernel. Its threads stride over all
/// neurons, so a larger block spreads one tile load over more threads.
inline constexpr unsigned kTiledBlockSize = 512;

/**
 * @returns the dynamic shared memory the tiled kernel uses: `k` input rows
 * of `neurons` floats
 */
constexpr auto tiled_shared_bytes(int k, std::int32_t neurons) -> std::size_t {
  return static_cast<std::size_t>(k) * static_cast<std::size_t>(neurons) *
         sizeof(float);
}

/**
 * Checks that the tiled kernel's tile of `k` rows of `neurons` floats fits in
 * the current device's shared memory, so a run fails before doing any work.
 *
 * @throws `std::invalid_argument` naming the needed and available memory
 */
auto check_tiled_fits(int k, std::int32_t neurons) -> void;

/**
 * `launch_ell_relu` with the tiled kernel (`cuda.kernel=tiled`): each block
 * owns `k` rows, copies their input rows into shared memory once, and its
 * threads loop over all neurons, so the activation gathers hit shared memory.
 * Output is bitwise identical to `launch_ell_relu`.
 *
 * @throws `std::invalid_argument` if `k` is not in `kImagesPerThread` or the
 * tile doesn't fit (see `check_tiled_fits`), or if the launch fails
 */
auto launch_ell_relu_tiled(int k, RowSummary summary, float ymax, float bias,
                           EllView layer, ActivationsView yin,
                           ::cuda::std::span<const std::int32_t> in_rows,
                           ActivationsRef yout,
                           ::cuda::std::span<std::uint64_t> hashes,
                           ::cuda::std::span<std::int32_t> active) -> void;

/**
 * Determines which images are still active.
 *
 * @param `y`       the desired activations matrix
 * @param `active`  the output buffer for whether images are active
 */
__global__ auto active_images_kernel(ActivationsView y,
                                     ::cuda::std::span<std::int32_t> active)
    -> void;

/**
 * Compares each row with its dedup candidate bit for bit. `equal[r]` is 1 if
 * `candidates[r] == r` or the two rows are identical.
 *
 * @param `y`           the activations
 * @param `candidates`  per row, the row it may equal, or -1
 * @param `equal`       per row, the result
 */
__global__ auto
rows_equal_kernel(ActivationsView y,
                  ::cuda::std::span<const std::int32_t> candidates,
                  ::cuda::std::span<std::int32_t> equal) -> void;

// Element-wise helpers for `cuda.compact_on=gpu`, one thread per element.

/**
 * `out[i] = i` for i < n.
 */
__global__ auto iota_kernel(std::int32_t n, ::cuda::std::span<std::int32_t> out)
    -> void;

/**
 * `start[i] = i` where a run of equal sorted hashes begins, else 0.
 */
__global__ auto run_starts_kernel(std::int32_t n,
                                  ::cuda::std::span<const std::uint64_t> hashes,
                                  ::cuda::std::span<std::int32_t> start)
    -> void;

/**
 * `candidates[rows[i]] = rows[run_start[i]]` for active rows, -1 otherwise.
 */
__global__ auto
scatter_candidates_kernel(std::int32_t n,
                          ::cuda::std::span<const std::int32_t> rows,
                          ::cuda::std::span<const std::int32_t> run_start,
                          ::cuda::std::span<const std::int32_t> active,
                          ::cuda::std::span<std::int32_t> candidates) -> void;

/**
 * `heads[r] = 1` if row r is active and not merged into its candidate.
 */
__global__ auto
dedup_heads_kernel(std::int32_t n, ::cuda::std::span<const std::int32_t> active,
                   ::cuda::std::span<const std::int32_t> candidates,
                   ::cuda::std::span<const std::int32_t> equal,
                   ::cuda::std::span<std::int32_t> heads) -> void;

/**
 * Head r becomes row `position[r] - 1` (`position` is the inclusive prefix sum
 * of `heads`). Other rows take their candidate's new row, or -1.
 */
__global__ auto
reduction_kernel(std::int32_t n, ::cuda::std::span<const std::int32_t> heads,
                 ::cuda::std::span<const std::int32_t> position,
                 ::cuda::std::span<const std::int32_t> candidates,
                 ::cuda::std::span<std::int32_t> keep,
                 ::cuda::std::span<std::int32_t> remap) -> void;

/**
 * Maps each image's row through `remap`.
 */
__global__ auto
compose_rows_kernel(std::int32_t n,
                    ::cuda::std::span<std::int32_t> row_of_image,
                    ::cuda::std::span<const std::int32_t> remap) -> void;

} // namespace sdnn::cuda
