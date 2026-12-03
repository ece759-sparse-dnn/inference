/**
 * Host-side row bookkeeping for compaction and deduplication
 */

#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace sdnn::rows {

/**
 * Old rows `keep[i]` become new rows `i`; `remap[old]` is the new row of
 * `old`, or -1 if it was dropped.
 */
struct Reduction {
  std::vector<std::int32_t> keep;
  std::vector<std::int32_t> remap;

  /// @returns whether every row stays where it is
  auto is_identity() const -> bool;
};

/**
 * Drops rows whose `active` flag is 0.
 */
auto compaction(std::span<const std::int32_t> active) -> Reduction;

/**
 * @returns for each active row, the first active row with the same hash, and
 * -1 for inactive rows
 * @throws `std::invalid_argument` if the spans differ in size
 */
auto dedup_candidates(std::span<const std::uint64_t> hashes,
                      std::span<const std::int32_t> active)
    -> std::vector<std::int32_t>;

/**
 * Merges each row into its candidate where `equal[r]` confirms they are
 * identical; other active rows are kept, inactive rows are dropped.
 *
 * @throws `std::invalid_argument` if the spans differ in size or a candidate
 * is not its own candidate
 */
auto dedup(std::span<const std::int32_t> candidates,
           std::span<const std::int32_t> equal) -> Reduction;

/**
 * Maps each image's row through `reduction`.
 */
auto apply(const Reduction &reduction, std::span<std::int32_t> row_of_image)
    -> void;

/**
 * @returns the images, ascending, whose row is active
 */
auto active_images(std::span<const std::int32_t> row_of_image,
                   std::span<const std::int32_t> row_active)
    -> std::vector<std::int32_t>;

} // namespace sdnn::rows
