/**
 * Active row detection, compaction and deduplication of on-device
 * activations
 */

#pragma once

#include "check.cuh"
#include "device_activations.cuh"
#include "device_buffer.cuh"
#include "device_views.cuh"
#include "kernels.cuh"

#include <sdnn/config.hpp>
#include <sdnn/row_groups.hpp>

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace sdnn::cuda {

namespace detail {

/// Max operator for CUB scans. Must not be a private nested type, since
/// nvcc's launch stubs name it outside the class.
struct MaxOp {
  __host__ __device__ auto operator()(std::int32_t a, std::int32_t b) const
      -> std::int32_t {
    return a > b ? a : b;
  }
};

/// The summed element sizes of the `DeviceBuffer` types `Buffers`. Defined
/// outside `RowCompactor`: a constexpr call inside the class body can't use a
/// member function defined later in it.
template <typename... Buffers>
constexpr auto element_bytes() -> std::size_t {
  return (sizeof(typename Buffers::value_type) + ...);
}

} // namespace detail

/**
 * Shrinks the rows of a `DeviceActivations` during inference. `compact` drops
 * all-zero rows; `dedup` also merges bitwise-identical rows. Each image keeps
 * the row holding its activations, so steps compose.
 *
 * Steps use the summary (flags, hashes) recorded by the previous layer and do
 * not move rows: the next layer reads the kept rows through
 * `take_input_rows` and writes them packed.
 *
 * With `Where::gpu`, rows are grouped on the device and each step copies back
 * only the new row count.
 *
 * Allocates once for up to `capacity` images; `reset` starts each batch.
 */
class RowCompactor {
public:
  /**
   * Allocates for up to `capacity` images and starts a pass over all of them.
   *
   * @param `capacity`  the most rows a pass starts with (the batch size)
   * @param `where`     where the kept rows are chosen
   * @throws if allocation fails
   */
  explicit RowCompactor(std::int32_t capacity, Where where = Where::host)
      : on_gpu_{where == Where::gpu},
        capacity_{static_cast<std::size_t>(capacity)}, active_{capacity_},
        hashes_{capacity_}, candidates_{capacity_}, equal_{capacity_},
        keep_{capacity_}, gpu_rows_{on_gpu_ ? capacity_ : 0},
        sorted_hashes_{gpu_rows_}, iota_{gpu_rows_}, sorted_rows_{gpu_rows_},
        run_start_{gpu_rows_}, run_first_{gpu_rows_}, heads_{gpu_rows_},
        position_{gpu_rows_}, remap_{gpu_rows_},
        device_row_of_image_{gpu_rows_} {
    if (!on_gpu_) {
      row_of_image_.reserve(capacity_);
    } else if (capacity > 0) {
      // The sort's values: row numbers, the same for every pass.
      iota_kernel<<<blocks_for(capacity), kBlockSize>>>(capacity, iota_.span());
      check(cudaGetLastError());
      reserve_temp(capacity);
    }
    reset(capacity);
  }

  /**
   * Device bytes per image of capacity, for sizing batches: the per-row
   * buffers allocated for `where`, plus the alternate key and value buffers
   * CUB's radix sort keeps in its temporary storage on the GPU path. The
   * rest of that storage is a few KB, left to the batch planner's slack.
   */
  static constexpr auto bytes_per_row(Where where) -> std::size_t {
    // Every buffer of `capacity_` or `gpu_rows_` elements must be listed.
    const auto both =
        detail::element_bytes<decltype(active_), decltype(hashes_),
                              decltype(candidates_), decltype(equal_),
                              decltype(keep_)>();
    const auto gpu =
        detail::element_bytes<decltype(sorted_hashes_), decltype(iota_),
                              decltype(sorted_rows_), decltype(run_start_),
                              decltype(run_first_), decltype(heads_),
                              decltype(position_), decltype(remap_),
                              decltype(device_row_of_image_)>() +
        sizeof(decltype(hashes_)::value_type) +
        sizeof(decltype(iota_)::value_type);
    return where == Where::gpu ? both + gpu : both;
  }

  /**
   * Starts a pass over `images` rows, each its own image, forgetting every
   * earlier compaction and dedup. Allocates nothing.
   *
   * @throws `std::out_of_range` if `images` is negative or exceeds the
   * capacity; throws if a launch fails
   */
  auto reset(std::int32_t images) -> void {
    if (images < 0 || static_cast<std::size_t>(images) > capacity_) {
      throw std::out_of_range("more images than the compactor holds");
    }
    images_ = images;
    kept_ = 0;
    pending_ = false;
    if (!on_gpu_) {
      row_of_image_.resize(static_cast<std::size_t>(images));
      std::iota(row_of_image_.begin(), row_of_image_.end(), 0);
    } else if (images > 0) {
      iota_kernel<<<blocks_for(images), kBlockSize>>>(
          images, device_row_of_image_.span());
      check(cudaGetLastError());
    }
  }

  /**
   * Clears the summary buffers for a layer that records `summary` for its
   * `rows` output rows.
   */
  auto begin_summary(std::int32_t rows, RowSummary summary) -> void {
    if (summary == RowSummary::none) {
      return;
    }
    check(cudaMemsetAsync(active_.data(), 0, sizeof(std::int32_t) * rows));
    if (summary == RowSummary::hash) {
      check(cudaMemsetAsync(hashes_.data(), 0, sizeof(std::uint64_t) * rows));
    }
  }

  auto hashes() -> ::cuda::std::span<std::uint64_t> { return hashes_.span(); }

  auto active() -> ::cuda::std::span<std::int32_t> { return active_.span(); }

  /// Records the nonzero flags of `y` when no layer did (zero layers).
  auto summarize_active(ActivationsView y) -> void {
    active_images_kernel<<<y.rows, kBlockSize>>>(y, active_.span());
    check(cudaGetLastError());
  }

  /**
   * @returns the input row of each of the next layer's output rows, or an
   * empty span if rows are in place. Cleared once taken.
   */
  auto take_input_rows() -> ::cuda::std::span<const std::int32_t> {
    if (!pending_) {
      return {};
    }
    pending_ = false;
    return keep_.span().first(static_cast<std::size_t>(kept_));
  }

  /**
   * Drops the all-zero rows of `acts`' input. Needs a `RowSummary::active`
   * summary.
   *
   * @returns false if no row is active
   */
  auto compact(DeviceActivations &acts) -> bool {
    if (on_gpu_) {
      return reduce_on_gpu(acts, false);
    }
    return reduce(acts, rows::compaction(download_active(acts.rows())));
  }

  /**
   * Drops all-zero rows and merges bitwise-identical rows. Rows with equal
   * hashes are compared bit for bit before merging. Needs a
   * `RowSummary::hash` summary.
   *
   * @returns false if no row is active
   */
  auto dedup(DeviceActivations &acts) -> bool {
    if (on_gpu_) {
      return reduce_on_gpu(acts, true);
    }
    const auto y = acts.in();
    std::vector<std::uint64_t> hashes(y.rows);
    hashes_.download_prefix(hashes);
    const auto candidates =
        rows::dedup_candidates(hashes, download_active(y.rows));
    return reduce(acts, rows::dedup(candidates, verify(y, candidates)));
  }

  /**
   * @param `rows`  the current row count, with a `RowSummary::active` summary
   * @returns the original images, ascending, whose row is active
   */
  auto active_images(std::int32_t rows) -> std::vector<std::int32_t> {
    return rows::active_images(host_row_of_image(), download_active(rows));
  }

  /**
   * @param `rows`  the current row count, with a `RowSummary::active` summary
   * @returns the sorted indices of the active rows
   */
  auto flagged_rows(std::int32_t rows) -> std::vector<std::int32_t> {
    return rows::compaction(download_active(rows)).keep;
  }

  /**
   * @param `rows`  sorted indices into the current rows
   * @returns the original image of each row, still sorted
   * @throws `std::logic_error` if a dedup merged images into one row; use
   * `active_images` then
   */
  auto to_original(std::vector<std::int32_t> rows)
      -> std::vector<std::int32_t> {
    std::vector<std::int32_t> image_of_row(capacity_, -1);
    const auto row_of_image = host_row_of_image();
    for (std::size_t image = 0; image < row_of_image.size(); ++image) {
      const auto row = row_of_image[image];
      if (row < 0) {
        continue;
      }
      if (image_of_row[row] >= 0) {
        throw std::logic_error("to_original: rows were merged by dedup");
      }
      image_of_row[row] = static_cast<std::int32_t>(image);
    }
    for (auto &id : rows) {
      if (id < 0 || static_cast<std::size_t>(id) >= capacity_ ||
          image_of_row[id] < 0) {
        throw std::logic_error("to_original: row holds no image");
      }
      id = image_of_row[id];
    }
    return rows;
  }

private:
  auto host_row_of_image() const -> std::vector<std::int32_t> {
    if (!on_gpu_) {
      return row_of_image_;
    }
    std::vector<std::int32_t> row_of_image(static_cast<std::size_t>(images_));
    device_row_of_image_.download_prefix(row_of_image);
    return row_of_image;
  }

  auto download_active(std::int32_t rows) -> std::vector<std::int32_t> {
    std::vector<std::int32_t> active(rows);
    active_.download_prefix(active);
    return active;
  }

  /// Per row, whether it is bitwise equal to its dedup candidate
  auto verify(ActivationsView y, const std::vector<std::int32_t> &candidates)
      -> std::vector<std::int32_t> {
    std::vector<std::int32_t> equal(y.rows, 0);
    bool any = false;
    for (std::int32_t r = 0; r < y.rows; ++r) {
      equal[r] = candidates[r] == r;
      any = any || (candidates[r] >= 0 && candidates[r] != r);
    }
    if (any) {
      candidates_.upload_prefix(candidates);
      rows_equal_kernel<<<y.rows, kBlockSize>>>(y, candidates_.span(),
                                                equal_.span());
      check(cudaGetLastError());
      equal_.download_prefix(equal);
    }
    return equal;
  }

  /// Applies a reduction built on the host.
  auto reduce(DeviceActivations &acts, const rows::Reduction &reduction)
      -> bool {
    if (reduction.keep.empty()) {
      return false;
    }
    if (reduction.is_identity()) {
      return true;
    }
    keep_.upload_prefix(reduction.keep);
    shrink(acts, static_cast<std::int32_t>(reduction.keep.size()));
    rows::apply(reduction, row_of_image_);
    return true;
  }

  auto shrink(DeviceActivations &acts, std::int32_t kept) -> void {
    acts.set_rows(kept);
    kept_ = kept;
    pending_ = true;
  }

  /// Builds and applies a reduction on the device.
  auto reduce_on_gpu(DeviceActivations &acts, bool dedup) -> bool {
    const auto y = acts.in();
    const auto n = y.rows;
    const auto grid = blocks_for(n);
    ::cuda::std::span<const std::int32_t> heads = active_.span();
    ::cuda::std::span<const std::int32_t> candidates{};

    if (dedup) {
      // A stable sort keeps equal hashes in row order, so each run starts
      // at its lowest row, which becomes the candidate for the whole run.
      cub_call([&](void *temp, std::size_t &bytes) {
        return cub::DeviceRadixSort::SortPairs(
            temp, bytes, hashes_.data(), sorted_hashes_.data(), iota_.data(),
            sorted_rows_.data(), n);
      });
      run_starts_kernel<<<grid, kBlockSize>>>(n, sorted_hashes_.span(),
                                              run_start_.span());
      check(cudaGetLastError());
      cub_call([&](void *temp, std::size_t &bytes) {
        return cub::DeviceScan::InclusiveScan(temp, bytes, run_start_.data(),
                                              run_first_.data(),
                                              detail::MaxOp{}, n);
      });
      scatter_candidates_kernel<<<grid, kBlockSize>>>(
          n, sorted_rows_.span(), run_first_.span(), active_.span(),
          candidates_.span());
      check(cudaGetLastError());
      rows_equal_kernel<<<n, kBlockSize>>>(y, candidates_.span(),
                                           equal_.span());
      check(cudaGetLastError());
      dedup_heads_kernel<<<grid, kBlockSize>>>(
          n, active_.span(), candidates_.span(), equal_.span(), heads_.span());
      check(cudaGetLastError());
      heads = heads_.span();
      candidates = candidates_.span();
    }

    cub_call([&](void *temp, std::size_t &bytes) {
      return cub::DeviceScan::InclusiveSum(temp, bytes, heads.data(),
                                           position_.data(), n);
    });
    std::int32_t kept = 0;
    check(cudaMemcpy(&kept, position_.data() + (n - 1), sizeof(kept),
                     cudaMemcpyDeviceToHost));
    if (kept == 0) {
      return false;
    }
    if (kept == n) {
      return true;
    }
    reduction_kernel<<<grid, kBlockSize>>>(
        n, heads, position_.span(), candidates, keep_.span(), remap_.span());
    check(cudaGetLastError());
    compose_rows_kernel<<<blocks_for(images_), kBlockSize>>>(
        images_, device_row_of_image_.span(), remap_.span());
    check(cudaGetLastError());
    shrink(acts, kept);
    return true;
  }

  /// Runs a CUB device algorithm with the shared temporary storage.
  template <typename Call> auto cub_call(Call call) -> void {
    std::size_t bytes = 0;
    check(call(nullptr, bytes));
    if (bytes > temp_.size()) {
      temp_ = DeviceBuffer<unsigned char>(bytes);
    }
    check(call(temp_.data(), bytes));
  }

  auto reserve_temp(std::int32_t n) -> void {
    std::size_t need = 0;
    std::size_t bytes = 0;
    check(cub::DeviceRadixSort::SortPairs(nullptr, bytes, hashes_.data(),
                                          sorted_hashes_.data(), iota_.data(),
                                          sorted_rows_.data(), n));
    need = std::max(need, bytes);
    check(cub::DeviceScan::InclusiveScan(nullptr, bytes, run_start_.data(),
                                         run_first_.data(), detail::MaxOp{},
                                         n));
    need = std::max(need, bytes);
    check(cub::DeviceScan::InclusiveSum(nullptr, bytes, heads_.data(),
                                        position_.data(), n));
    need = std::max(need, bytes);
    temp_ = DeviceBuffer<unsigned char>(need);
  }

  bool on_gpu_;
  std::size_t capacity_;  /**< The most images a pass can start with */
  std::int32_t images_ = 0; /**< The images in the current pass */

  // Device buffers sized `capacity_` (or `gpu_rows_`): list each one in
  // `bytes_per_row`, or auto batching overcommits memory.
  std::vector<std::int32_t> row_of_image_; /**< Host path: image to row */
  DeviceBuffer<std::int32_t> active_;      /**< Nonzero flag per row */
  DeviceBuffer<std::uint64_t> hashes_;     /**< Hash per row */
  DeviceBuffer<std::int32_t> candidates_;
  DeviceBuffer<std::int32_t> equal_;
  DeviceBuffer<std::int32_t> keep_; /**< Rows kept by the last step */
  std::int32_t kept_ = 0;
  bool pending_ = false; /**< Whether the next layer reads through `keep_` */

  // GPU path only
  std::size_t gpu_rows_;
  DeviceBuffer<std::uint64_t> sorted_hashes_;
  DeviceBuffer<std::int32_t> iota_;
  DeviceBuffer<std::int32_t> sorted_rows_;
  DeviceBuffer<std::int32_t> run_start_;
  DeviceBuffer<std::int32_t> run_first_;
  DeviceBuffer<std::int32_t> heads_;
  DeviceBuffer<std::int32_t> position_;
  DeviceBuffer<std::int32_t> remap_;
  DeviceBuffer<std::int32_t> device_row_of_image_; /**< Image to row */
  DeviceBuffer<unsigned char> temp_{0};
};

} // namespace sdnn::cuda
