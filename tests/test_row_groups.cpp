#include <gtest/gtest.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "sdnn/row_groups.hpp"

namespace {

using Ints = std::vector<std::int32_t>;
using Hashes = std::vector<std::uint64_t>;

} // namespace

TEST(RowGroups, CompactionKeepsActiveRowsInOrder) {
  const auto r = sdnn::rows::compaction(Ints{0, 1, 1, 0, 1});
  EXPECT_EQ(r.keep, (Ints{1, 2, 4}));
  EXPECT_EQ(r.remap, (Ints{-1, 0, 1, -1, 2}));
  EXPECT_FALSE(r.is_identity());
  EXPECT_TRUE(sdnn::rows::compaction(Ints{1, 1, 1}).is_identity());
}

TEST(RowGroups, CandidatesAreFirstActiveRowWithTheSameHash) {
  // Row 0 is inactive, so row 2 (not row 0) heads the hash-7 group.
  const Hashes hashes{7, 9, 7, 9, 7, 5};
  const Ints active{0, 1, 1, 1, 1, 1};
  EXPECT_EQ(sdnn::rows::dedup_candidates(hashes, active),
            (Ints{-1, 1, 2, 1, 2, 5}));
}

TEST(RowGroups, DedupMergesVerifiedRows) {
  const Ints candidates{-1, 1, 2, 1, 2, 5};
  const Ints equal{0, 1, 1, 1, 1, 1};
  const auto r = sdnn::rows::dedup(candidates, equal);
  EXPECT_EQ(r.keep, (Ints{1, 2, 5}));
  EXPECT_EQ(r.remap, (Ints{-1, 0, 1, 0, 1, 2}));
}

TEST(RowGroups, HashCollisionKeepsRowsApart) {
  // Rows 0-2 share a hash, but row 1 differs from row 0.
  const Ints candidates{0, 0, 0};
  const Ints equal{1, 0, 1};
  const auto r = sdnn::rows::dedup(candidates, equal);
  EXPECT_EQ(r.keep, (Ints{0, 1}));
  EXPECT_EQ(r.remap, (Ints{0, 1, 0}));
}

TEST(RowGroups, AllDistinctIsIdentity) {
  const auto candidates =
      sdnn::rows::dedup_candidates(Hashes{3, 1, 2}, Ints{1, 1, 1});
  const auto r = sdnn::rows::dedup(candidates, Ints{1, 1, 1});
  EXPECT_TRUE(r.is_identity());
}

TEST(RowGroups, DedupRejectsBadCandidates) {
  EXPECT_THROW(sdnn::rows::dedup(Ints{1, 1}, Ints{1, 1}),
               std::invalid_argument); // row 0 points forward
  EXPECT_THROW(sdnn::rows::dedup(Ints{-1, 0}, Ints{0, 1}),
               std::invalid_argument); // row 0 is not a group head
  EXPECT_THROW(sdnn::rows::dedup(Ints{0}, Ints{1, 1}), std::invalid_argument);
}

TEST(RowGroups, ReductionsComposeThroughTheImageMap) {
  // Compaction drops rows 0 and 3, then dedup merges old rows 2 and 5.
  Ints row_of_image{0, 1, 2, 3, 4, 5};
  sdnn::rows::apply(sdnn::rows::compaction(Ints{0, 1, 1, 0, 1, 1}),
                    row_of_image);
  EXPECT_EQ(row_of_image, (Ints{-1, 0, 1, -1, 2, 3}));

  const auto candidates =
      sdnn::rows::dedup_candidates(Hashes{10, 20, 30, 20}, Ints{1, 1, 1, 1});
  sdnn::rows::apply(sdnn::rows::dedup(candidates, Ints{1, 1, 1, 1}),
                    row_of_image);
  EXPECT_EQ(row_of_image, (Ints{-1, 0, 1, -1, 2, 1}));

  // Row 0 is inactive.
  EXPECT_EQ(sdnn::rows::active_images(row_of_image, Ints{0, 1, 1}),
            (Ints{2, 4, 5}));
}
