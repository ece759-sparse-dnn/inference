/**
 * Active row detection and compaction of on-device activations
 */

#pragma once

#include "check.cuh"
#include "device_activations.cuh"
#include "device_buffer.cuh"
#include "device_views.cuh"
#include "kernels.cuh"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace sdnn::cuda {

/**
 * @returns the sorted indices of the rows of `y` with any nonzero value
 * @throws if a launch or copy fails
 */
inline auto active_rows(ActivationsView y) -> std::vector<std::int32_t> {
  DeviceBuffer<std::int32_t> flags(y.rows);
  active_images_kernel<<<y.rows, kBlockSize>>>(y, flags.span());
  check(cudaGetLastError());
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

/**
 * Packs the active rows of a `DeviceActivations` to the front, any number of
 * times, and remembers which original image each packed row came from.
 */
class RowCompactor {
public:
  /**
   * Moves the active rows of `acts`' input to the front of its rows and
   * shrinks it to them. Does nothing if every row is active.
   *
   * @returns false if no row is active (inference can stop), true otherwise
   * @throws if a launch, allocation or copy fails
   */
  auto compact(DeviceActivations &acts) -> bool {
    // Snapshot before set_rows() so the source keeps its full row count.
    const auto src = acts.in();
    auto active = active_rows(src);
    if (active.empty()) {
      return false;
    }
    if (active.size() == static_cast<std::size_t>(acts.rows())) {
      return true;
    }

    // Replacing the buffer frees the previous one; cudaFree synchronizes, so
    // an earlier gather still reading it has finished.
    ids_ = DeviceBuffer<std::int32_t>(active.size());
    ids_.upload(active);
    acts.set_rows(static_cast<std::int32_t>(active.size()));
    // Pack into the unused output buffer so unread source rows cannot be
    // overwritten.
    gather_rows_kernel<<<acts.rows(), kBlockSize>>>(src, ids_.span(),
                                                    acts.out());
    check(cudaGetLastError());
    acts.swap();

    // `active` indexes the rows as they were before this compaction; map it
    // through earlier compactions so it indexes the original images.
    if (!original_.empty()) {
      for (auto &id : active) {
        id = original_[id];
      }
    }
    original_ = std::move(active);
    return true;
  }

  /**
   * @param `rows`  sorted indices into the current (compacted) rows
   * @returns the original image index of each row, still sorted
   */
  auto to_original(std::vector<std::int32_t> rows) const
      -> std::vector<std::int32_t> {
    if (!original_.empty()) {
      for (auto &id : rows) {
        id = original_[id];
      }
    }
    return rows;
  }

private:
  /// The original image of each current row; empty until a compaction
  /// removes a row, meaning every row is its own original
  std::vector<std::int32_t> original_;
  /// The row indices the last gather read, kept alive until it finishes
  DeviceBuffer<std::int32_t> ids_{0};
};

} // namespace sdnn::cuda
