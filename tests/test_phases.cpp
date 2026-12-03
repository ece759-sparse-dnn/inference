#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "sdnn/backend.hpp"
#include "sdnn/config.hpp"
#include "sdnn/dataset.hpp"
#include "sdnn/phases.hpp"

namespace {

using Rows = std::vector<std::int32_t>;

// Four neurons in a ring, three identical layers: neuron r feeds neurons r
// and r + 1 with weight 1, so every row and every column has two nonzeros (the
// CUDA backend needs constant nonzeros per column). Image 0 (a single pixel)
// dies at layer 3, image 1 (blank) is never active, image 2 (all pixels)
// grows to ymax. Active rows: {0, 2} after 2 layers, {2} after 3.
sdnn::Dataset ring_dataset() {
  sdnn::Dataset d;
  d.bias = -0.5f;
  d.ymax = 32.0f;
  d.images = {3, 4, {0, 1, 1, 5}, {0, 0, 1, 2, 3}, {1, 1, 1, 1, 1}};
  auto &w = d.layers;
  w.neurons = 4;
  w.num_layers = 3;
  w.nnz_per_layer = 8;
  for (int l = 0; l < w.num_layers; ++l) {
    w.indptr.insert(w.indptr.end(), {0, 2, 4, 6, 8});
    w.indices.insert(w.indices.end(), {0, 1, 1, 2, 2, 3, 0, 3});
    w.values.insert(w.values.end(), 8, 1.0f);
  }
  return d;
}

std::vector<std::string> names(const sdnn::PhaseTimes &times) {
  std::vector<std::string> out;
  for (const auto &phase : times.phases) {
    out.push_back(phase.name);
  }
  return out;
}

} // namespace

TEST(Phases, RecordWithoutTimesIsANoOp) {
  const sdnn::InferOptions options;
  EXPECT_EQ(options.phases, nullptr);
  sdnn::record_phase(options, "upload", 1.0); // must not crash
}

TEST(Phases, RecordAppendsInOrderThroughConstOptions) {
  sdnn::PhaseTimes times;
  sdnn::InferOptions options;
  options.phases = &times;
  const sdnn::InferOptions &as_backend_sees_it = options;

  sdnn::record_phase(as_backend_sees_it, "upload", 1.5);
  sdnn::record_phase(as_backend_sees_it, "layers", 20.0);

  ASSERT_EQ(times.phases.size(), 2u);
  EXPECT_EQ(times.phases[0].name, "upload");
  EXPECT_DOUBLE_EQ(times.phases[0].ms, 1.5);
  EXPECT_EQ(times.phases[1].name, "layers");
  EXPECT_DOUBLE_EQ(times.phases[1].ms, 20.0);
}

TEST(Phases, CpuBackendsIgnoreTimes) {
  const auto d = ring_dataset();
  sdnn::PhaseTimes times;
  sdnn::InferOptions options;
  options.phases = &times;
  EXPECT_EQ(sdnn::infer_serial(d, 2, options), (Rows{0, 2}));
  EXPECT_EQ(sdnn::infer_serial(d, 3, options), (Rows{2}));
  EXPECT_EQ(sdnn::infer_openmp(d, 3, options), (Rows{2}));
  EXPECT_TRUE(times.phases.empty());
}

#ifdef CUDA_ENABLED
TEST(Phases, CudaRecordsEachPhaseWithoutChangingTheResult) {
  const auto d = ring_dataset();
  for (const int compact_after : {0, 1, 2}) {
    SCOPED_TRACE("compact_after = " + std::to_string(compact_after));
    sdnn::InferOptions plain;
    plain.cuda.compact_after = compact_after;
    sdnn::PhaseTimes times;
    sdnn::InferOptions timed = plain;
    timed.phases = &times;

    EXPECT_EQ(sdnn::infer_cuda(d, 3, plain), (Rows{2}));
    EXPECT_EQ(sdnn::infer_cuda(d, 3, timed), (Rows{2}));

    std::vector<std::string> expected{"init", "convert", "upload", "layers"};
    if (compact_after > 0) {
      expected.push_back("compact");
    }
    expected.push_back("result");
    EXPECT_EQ(names(times), expected);
    for (const auto &phase : times.phases) {
      EXPECT_GE(phase.ms, 0.0) << phase.name;
    }
  }
}

TEST(Phases, CudaRecordsDedupWithoutChangingTheResult) {
  const auto d = ring_dataset();
  // (compact_after, dedup_every); a compaction at a dedup layer is skipped.
  for (const auto [compact_after, dedup_every] :
       {std::pair{0, 1}, std::pair{1, 2}, std::pair{2, 2}}) {
    for (const auto where : {sdnn::Where::host, sdnn::Where::gpu}) {
      SCOPED_TRACE("compact_after = " + std::to_string(compact_after) +
                   ", dedup_every = " + std::to_string(dedup_every) +
                   (where == sdnn::Where::gpu ? ", gpu" : ", host"));
      sdnn::PhaseTimes times;
      sdnn::InferOptions options;
      options.cuda.compact_after = compact_after;
      options.cuda.compact_on = where;
      options.cuda.dedup_every = dedup_every;
      options.phases = &times;

      EXPECT_EQ(sdnn::infer_cuda(d, 3, options), (Rows{2}));

      std::vector<std::string> expected{"init", "convert", "upload", "layers"};
      if (compact_after == 1) {
        expected.push_back("compact");
      }
      expected.push_back("dedup");
      expected.push_back("result");
      EXPECT_EQ(names(times), expected);
    }
  }
}
#endif
