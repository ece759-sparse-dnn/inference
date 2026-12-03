#include "sdnn/row_groups.hpp"

#include <cstddef>
#include <stdexcept>
#include <unordered_map>

namespace sdnn::rows {

auto Reduction::is_identity() const -> bool {
  if (keep.size() != remap.size()) {
    return false;
  }
  for (std::size_t i = 0; i < keep.size(); ++i) {
    if (keep[i] != static_cast<std::int32_t>(i)) {
      return false;
    }
  }
  return true;
}

auto compaction(std::span<const std::int32_t> active) -> Reduction {
  Reduction r;
  r.remap.assign(active.size(), -1);
  for (std::size_t row = 0; row < active.size(); ++row) {
    if (active[row]) {
      r.remap[row] = static_cast<std::int32_t>(r.keep.size());
      r.keep.push_back(static_cast<std::int32_t>(row));
    }
  }
  return r;
}

auto dedup_candidates(std::span<const std::uint64_t> hashes,
                      std::span<const std::int32_t> active)
    -> std::vector<std::int32_t> {
  if (hashes.size() != active.size()) {
    throw std::invalid_argument("hashes and active flags differ in size");
  }
  std::vector<std::int32_t> candidates(hashes.size(), -1);
  std::unordered_map<std::uint64_t, std::int32_t> first;
  first.reserve(hashes.size());
  for (std::size_t row = 0; row < hashes.size(); ++row) {
    if (active[row]) {
      const auto [it, inserted] =
          first.try_emplace(hashes[row], static_cast<std::int32_t>(row));
      candidates[row] = it->second;
    }
  }
  return candidates;
}

auto dedup(std::span<const std::int32_t> candidates,
           std::span<const std::int32_t> equal) -> Reduction {
  if (candidates.size() != equal.size()) {
    throw std::invalid_argument("candidates and equal flags differ in size");
  }
  const auto n = static_cast<std::int32_t>(candidates.size());
  Reduction r;
  r.remap.assign(candidates.size(), -1);
  for (std::int32_t row = 0; row < n; ++row) {
    const auto c = candidates[row];
    if (c < 0) {
      continue;
    }
    if (c == row || !equal[row]) {
      r.remap[row] = static_cast<std::int32_t>(r.keep.size());
      r.keep.push_back(row);
      continue;
    }
    // A candidate is the first row with its hash, so it precedes `row` and
    // was assigned its own new row above.
    if (c > row || candidates[c] != c) {
      throw std::invalid_argument("candidate is not a group's first row");
    }
    r.remap[row] = r.remap[c];
  }
  return r;
}

auto apply(const Reduction &reduction, std::span<std::int32_t> row_of_image)
    -> void {
  for (auto &row : row_of_image) {
    if (row >= 0) {
      row = reduction.remap.at(static_cast<std::size_t>(row));
    }
  }
}

auto active_images(std::span<const std::int32_t> row_of_image,
                   std::span<const std::int32_t> row_active)
    -> std::vector<std::int32_t> {
  std::vector<std::int32_t> images;
  for (std::size_t image = 0; image < row_of_image.size(); ++image) {
    const auto row = row_of_image[image];
    if (row >= 0 && row_active[static_cast<std::size_t>(row)]) {
      images.push_back(static_cast<std::int32_t>(image));
    }
  }
  return images;
}

} // namespace sdnn::rows
